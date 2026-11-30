"""LAN-only HumanCreator bridge used by the Android companion."""
from __future__ import annotations

import argparse
import ipaddress
import secrets
import socket
import sys
import urllib.request
from contextlib import suppress

import uvicorn
from zeroconf import ServiceInfo, Zeroconf

from .config import APP_ROOT, PORT
from .mobile_security import mobile_bridge_security
from .runtime_supervisor import RuntimeSupervisor, get_runtime_supervisor


SERVICE_TYPE = "_humancreator._tcp.local."


def _desktop_backend_is_listening() -> bool:
    """Detect the normal localhost desktop server without touching it."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=0.7) as response:
            return b"HumanCreator" in response.read(512)
    except OSError:
        return False


def _port(preferred: int | None = None) -> int:
    if preferred is not None:
        candidates = (preferred,)
    else:
        candidates = range(PORT, PORT + 100)
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free HumanCreator bridge port in 7863–7962")


def _private_ipv4() -> list[str]:
    addresses: set[str] = set()
    with suppress(OSError):
        for result in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = result[4][0]
            if ipaddress.ip_address(address).is_private and address != "127.0.0.1":
                addresses.add(address)
    return sorted(addresses)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanCreator Android local bridge")
    parser.add_argument("--no-mdns", action="store_true", help="Disable automatic local discovery")
    parser.add_argument("--port", type=int, help="Use one specific port (test/support use only)")
    args = parser.parse_args()
    # Never take over a desktop session: both servers would write the same
    # project/job state, even if they happened to choose different ports.
    previous = RuntimeSupervisor()
    if _desktop_backend_is_listening() or (previous.load() and any(previous._pid_alive(item) for item in previous._processes.values())):
        raise RuntimeError("HumanCreator desktop already owns active runtime work. Close the desktop app before starting the Mobile Bridge.")
    port, name, code = _port(args.port), socket.gethostname(), f"{secrets.randbelow(1_000_000):06d}"
    mobile_bridge_security.configure(name=name, port=port, code=code, secret=secrets.token_urlsafe(32))
    addresses = _private_ipv4()
    zeroconf: Zeroconf | None = None
    service: ServiceInfo | None = None
    if not args.no_mdns:
        try:
            zeroconf = Zeroconf()
            service = ServiceInfo(SERVICE_TYPE, f"HumanCreator-{name}.{SERVICE_TYPE}",
                                  addresses=[socket.inet_aton(value) for value in addresses], port=port,
                                  properties={b"version": b"1", b"name": name.encode("utf-8")})
            zeroconf.register_service(service)
        except Exception as error:
            print(f"mDNS discovery unavailable: {error}", file=sys.stderr, flush=True)
            if zeroconf:
                zeroconf.close()
            zeroconf = None
    print("\nHumanCreator Mobile Bridge: READY", flush=True)
    print(f"PC: {name}\nPort: {port}\nPairing code: {code}", flush=True)
    print("Automatic discovery is enabled." if zeroconf else "Automatic discovery is unavailable; enter an address in the Android app.", flush=True)
    for address in addresses:
        print(f"Manual address: http://{address}:{port}", flush=True)
    print("Allow the Windows Firewall prompt for Private networks only. Press Ctrl+C to stop safely.\n", flush=True)
    supervisor = get_runtime_supervisor()
    supervisor.start()
    bridge_entry = supervisor.track_current_process("mobile-bridge", command=(str(APP_ROOT), __file__, *sys.argv))
    try:
        uvicorn.run("human_creator.server:app", host="0.0.0.0", port=port, log_level="info")
    finally:
        try:
            from .server import diagnostic_manager, quick_pipeline_manager
            quick_pipeline_manager.shutdown_all()
            for item in tuple(diagnostic_manager.jobs.values()):
                if item.status in {"queued", "running", "cancelling"}:
                    diagnostic_manager.cancel(item.id)
        except Exception as error:
            print(f"HumanCreator cleanup warning: {error}", file=sys.stderr)
        supervisor.untrack(bridge_entry)
        supervisor.shutdown(confirm_active=True)
        if zeroconf and service:
            with suppress(Exception):
                zeroconf.unregister_service(service)
            zeroconf.close()


if __name__ == "__main__":
    main()
