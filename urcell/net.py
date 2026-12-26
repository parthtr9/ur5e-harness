"""The laptop side of the robot network: interface state and a NetworkManager profile."""

from __future__ import annotations

import ipaddress
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .config import Network


WINDOWS = sys.platform == "win32"


class NetError(RuntimeError):
    pass


def iface_exists(iface: str) -> bool:
    if WINDOWS:
        return iface in all_interfaces()
    return Path(f"/sys/class/net/{iface}").exists()


def iface_carrier(iface: str) -> bool:
    if WINDOWS:
        return any(a["Name"] == iface and a["Status"] == "Up" for a in _adapters())
    try:
        return Path(f"/sys/class/net/{iface}/carrier").read_text().strip() == "1"
    except OSError:  # reading carrier of a down interface fails with EINVAL
        return False


def iface_addresses(iface: str) -> list[ipaddress.IPv4Interface]:
    return [i for dev, i in local_ipv4() if dev == iface]


def local_ipv4() -> list[tuple[str, ipaddress.IPv4Interface]]:
    """(device, address/prefix) for every IPv4 address on this machine."""
    if WINDOWS:
        rows = _powershell("Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias,IPAddress,PrefixLength")
        return [(r["InterfaceAlias"], ipaddress.IPv4Interface(f"{r['IPAddress']}/{r['PrefixLength']}")) for r in rows]
    out = _run(["ip", "-4", "-o", "addr", "show"]).stdout
    result = []
    for line in out.splitlines():
        parts = line.split()
        if "inet" in parts:
            result.append((parts[1], ipaddress.IPv4Interface(parts[parts.index("inet") + 1])))
    return result


def route_to(host: str) -> tuple[str | None, str | None]:
    """(device, source address) the kernel would use to reach host."""
    if WINDOWS:
        rows = _powershell(f"Find-NetRoute -RemoteIPAddress {ipaddress.IPv4Address(host)} | "
                           "Where-Object IPAddress | Select-Object InterfaceAlias,IPAddress")
        return (rows[0]["InterfaceAlias"], rows[0]["IPAddress"]) if rows else (None, None)
    r = _run(["ip", "-4", "route", "get", host], check=False)
    parts = r.stdout.split()
    dev = parts[parts.index("dev") + 1] if "dev" in parts else None
    src = parts[parts.index("src") + 1] if "src" in parts else None
    return dev, src


def all_interfaces() -> list[str]:
    if WINDOWS:
        return sorted(a["Name"] for a in _adapters())
    return sorted(p.name for p in Path("/sys/class/net").iterdir())


# --------------------------------------------------------------------------- NetworkManager


def profile_exists(name: str) -> bool:
    r = _run(["nmcli", "-t", "-f", "NAME", "connection", "show"], check=False)
    return name in r.stdout.splitlines()


def up_commands(net: Network, exists: bool) -> list[list[str]]:
    # autoconnect stays off: other robots' wired profiles may share this port,
    # and two auto-connecting profiles on one port fight each other.
    # never-default keeps internet on Wi-Fi.
    settings = [
        "connection.interface-name", net.interface,
        "ipv4.method", "manual", "ipv4.addresses", net.host_ip,
        "ipv4.never-default", "yes", "ipv6.method", "disabled",
        "connection.autoconnect", "no",
    ]
    if exists:
        first = ["nmcli", "connection", "modify", net.profile, *settings]
    else:
        first = ["nmcli", "connection", "add", "type", "ethernet", "con-name", net.profile, *settings]
    return [first, ["nmcli", "connection", "up", net.profile]]


def net_up(net: Network, dry_run: bool = False, arms=()) -> int:
    if WINDOWS:
        return _net_up_windows(arms)
    _need_nmcli()
    cmds = up_commands(net, profile_exists(net.profile))
    for cmd in cmds:
        print("$", " ".join(cmd))
        if dry_run:
            continue
        r = _run(cmd, check=False)
        if r.returncode != 0:
            msg = (r.stderr or r.stdout).strip()
            if cmd[2] == "up" and "carrier" in msg:
                print(f"profile '{net.profile}' is ready, but {net.interface} has no link yet. "
                      "Plug in the robot (or its switch) and run ./ur net up again.")
                return 1
            raise NetError(f"{' '.join(cmd[:3])} failed: {msg}\n"
                           f"If it is a permissions problem, run the command above with sudo.")
    if not dry_run:
        print(f"{net.interface} is {net.host_ip} (profile '{net.profile}'). Next: ./ur check")
    return 0


def net_down(net: Network, dry_run: bool = False) -> int:
    _need_nmcli()
    cmd = ["nmcli", "connection", "down", net.profile]
    print("$", " ".join(cmd))
    if not dry_run:
        r = _run(cmd, check=False)
        if r.returncode != 0:
            raise NetError((r.stderr or r.stdout).strip())
    return 0


def net_status(net: Network) -> int:
    if not iface_exists(net.interface):
        print(f"{net.interface}: no such interface (have: {', '.join(all_interfaces())})")
        return 1
    addrs = iface_addresses(net.interface)
    print(f"{net.interface}: link {'up' if iface_carrier(net.interface) else 'DOWN (no cable / robot off)'}, "
          f"addresses: {', '.join(map(str, addrs)) or 'none'}")
    want = ipaddress.IPv4Interface(net.host_ip)
    print(f"wanted: {want}  -> {'ok' if want in addrs else 'missing (./ur net up)'}")
    if shutil.which("nmcli"):
        print(f"profile '{net.profile}': {'exists' if profile_exists(net.profile) else 'not created yet'}")
    return 0 if want in addrs else 1


def _net_up_windows(arms) -> int:
    """Print the commands instead of running them: they need an administrator shell."""
    print("Run these in an administrator PowerShell. They last until the next reboot:")
    for n, a in enumerate((a for a in arms if a.interface), start=0):
        mine = ipaddress.IPv4Address(a.ip).packed[:3] + bytes([(1, 4)[n] if n < 2 else 10 + n])
        print(f'  netsh interface ipv4 add address name="{a.interface}" '
              f'address={ipaddress.IPv4Address(mine)} mask=255.255.255.0 store=active')
        print(f'  netsh interface ipv4 add route prefix={a.ip}/32 interface="{a.interface}" '
              'nexthop=0.0.0.0 store=active')
    return 0


def _adapters() -> list[dict]:
    return _powershell("Get-NetAdapter | Select-Object Name,@{n='Status';e={[string]$_.Status}}")


def _powershell(command: str) -> list[dict]:
    r = _run(["powershell", "-NoProfile", "-Command", f"ConvertTo-Json -Compress @({command})"], check=False)
    return json.loads(r.stdout) if r.stdout.strip() else []


def _need_nmcli() -> None:
    if not shutil.which("nmcli"):
        raise NetError("nmcli not found; set the address by hand: "
                       "sudo ip addr add <host_ip> dev <interface> && sudo ip link set <interface> up")


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)
