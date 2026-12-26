"""Waiting for Enter without blocking, on Linux and Windows."""

from __future__ import annotations

import sys
import time


def enter_pressed(timeout: float) -> bool:
    """True if Enter was pressed (or piped input ended) within timeout seconds."""
    timeout = max(0.0, timeout)
    if sys.platform != "win32":
        import select
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if ready:
            sys.stdin.readline()
        return bool(ready)
    if not sys.stdin.isatty():          # Windows can't poll a pipe
        sys.stdin.readline()
        return True
    import msvcrt
    deadline = time.monotonic() + timeout
    while True:
        while msvcrt.kbhit():
            c = msvcrt.getwch()
            if c == "\x03":
                raise KeyboardInterrupt
            if c in "\r\n":
                return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(0.01, left))
