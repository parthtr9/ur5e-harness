"""DH Robotics PGEA gripper over its USB adapter (Modbus RTU, 115200 8N1, unit 1).

Position is in per mille of the stroke: 1000 is fully open, 0 fully closed.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass

from .arm import ArmError

INIT, FORCE, POSITION, SPEED = 0x0100, 0x0101, 0x0103, 0x0104
STATUS = 0x0200                       # init state, grip state, position, -, -, fault
MOVING, REACHED, HOLDING, DROPPED = 0, 1, 2, 3
THERE = 40                            # per mille, 1 mm: near enough to where they were sent
GRIP = {MOVING: "moving", REACHED: "at position, nothing held", HOLDING: "holding", DROPPED: "dropped"}


class GripperError(ArmError):
    pass


@dataclass(frozen=True)
class GripperState:
    initialized: bool
    grip: int
    position: int
    fault: int

    @property
    def holding(self) -> bool:
        return self.grip == HOLDING

    def __str__(self) -> str:
        return (f"{'initialized' if self.initialized else 'NOT initialized'}, {GRIP.get(self.grip, self.grip)}, "
                f"position {self.position}/1000, fault {self.fault}")


def crc(b: bytes) -> bytes:
    c = 0xFFFF
    for x in b:
        c ^= x
        for _ in range(8):
            c = (c >> 1) ^ (0xA001 if c & 1 else 0)
    return b + struct.pack("<H", c)


def find_port(adapter: str) -> str:
    from serial.tools.list_ports import comports
    ports = [p.device for p in comports() if p.serial_number == adapter]
    if len(ports) != 1:
        raise GripperError(f"gripper adapter {adapter} not found on USB (is the hub plugged in?)")
    return ports[0]


class Gripper:
    def __init__(self, adapter: str, port=None):
        if port is None:
            import serial
            try:
                port = serial.Serial(find_port(adapter), 115200, timeout=0.25, write_timeout=0.25)
            except serial.SerialException as e:
                raise GripperError(f"can't open the gripper port: {e}") from None
        self._p = port

    def close(self) -> None:
        self._p.close()

    def __enter__(self) -> "Gripper":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ask(self, request: bytes, size: int) -> bytes:
        """Every request here is safe to repeat: reads, and writes of an absolute value."""
        head = request[:2]
        for wait in (0.03, 0.08, 0.2, 0.5, 1.0):       # the USB link can drop out for a moment while the arm moves
            time.sleep(wait)
            self._p.reset_input_buffer()
            self._p.write(crc(request))
            r = self._p.read(size)
            if len(r) == size and r[:2] == head and crc(r[:-2]) == r:
                return r
        raise GripperError("the gripper doesn't answer (24 V on? USB adapter?)")

    def _write(self, register: int, value: int) -> None:
        request = struct.pack(">BBHH", 1, 6, register, value)
        if self._ask(request, 8)[:-2] != request:
            raise GripperError(f"the gripper did not accept register {register:#06x} = {value}")

    def state(self) -> GripperState:
        r = self._ask(struct.pack(">BBHH", 1, 3, STATUS, 6), 17)
        init, grip, pos, _, _, fault = struct.unpack(">6H", r[3:-2])
        return GripperState(init == 1, grip, pos, fault)

    def move(self, position: int, force: int = 30, speed: int = 30, timeout: float = 6.0, passed: int | None = None) -> GripperState:
        """Move the jaws and wait. force 20..100 %, speed 1..100 %. Returns the final state; at once if the jaws are there already.
        passed: when opening, return as soon as they are wider than that; they go on opening by themselves."""
        if not (0 <= position <= 1000 and 20 <= force <= 100 and 1 <= speed <= 100):
            raise GripperError(f"bad gripper command: position {position}, force {force}, speed {speed}")
        s = self.state()
        if not s.initialized or s.fault:
            raise GripperError(f"gripper not ready: {s}. After a power-up run: ur gripper ARM init")
        if s.grip in (REACHED, HOLDING) and abs(s.position - position) <= THERE:           # closed on nothing it reads holding, 29 to 37
            return s
        first, t0 = s.position, time.monotonic()
        self._write(FORCE, force)
        self._write(SPEED, speed)
        self._write(POSITION, position)
        deadline = time.monotonic() + timeout
        before = None
        while True:
            s = self.state()
            if s.fault:
                raise GripperError(f"gripper fault: {s}")
            if passed is not None and s.position >= passed:
                return s
            # The same answer twice: settled. Right after the command it may still be the answer from before: 0.3 s, unless the jaws have moved.
            fresh = abs(s.position - first) > THERE or time.monotonic() - t0 > 0.3
            if fresh and s.grip in (REACHED, HOLDING, DROPPED) and s == before:
                return s
            before = s
            time.sleep(0.02)
            if time.monotonic() > deadline:
                raise GripperError(f"gripper still moving after {timeout:.0f} s: {s}")

    def initialize(self, timeout: float = 15.0) -> GripperState:
        """Needed after every power-up: the jaws run through their stroke once."""
        self._write(INIT, 1)
        deadline = time.monotonic() + timeout
        time.sleep(0.5)
        while not (s := self.state()).initialized:
            if s.fault or time.monotonic() > deadline:
                raise GripperError(f"gripper did not initialize: {s}")
            time.sleep(0.1)
        return s

    def open(self, passed: int | None = None, **kw) -> GripperState:
        """passed: don't wait for more than that (the jaws still open all the way)."""
        s = self.move(1000, passed=passed, **kw)
        if passed is not None and s.position >= passed:
            return s
        if s.position < 950:
            raise GripperError(f"the jaws did not open fully: {s}")
        return s

    def begin(self, position: int, force: int = 30, speed: int = 100) -> None:
        """Start the jaws moving and return at once. Call move() or open() before relying on where they are."""
        self._write(FORCE, force)
        self._write(SPEED, speed)
        self._write(POSITION, position)

    def grasp(self, **kw) -> GripperState:
        return self.move(0, **kw)
