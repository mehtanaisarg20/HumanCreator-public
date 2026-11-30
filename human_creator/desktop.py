from __future__ import annotations

import threading
import time
import urllib.request
import sys
import socket

import uvicorn
import webview

from .config import HOST, PORT
from .runtime_supervisor import RuntimeSupervisor, get_runtime_supervisor


def _find_available_port(host: str, preferred: int, attempts: int = 100) -> int:
    """Choose the first free local port without disturbing another program."""
    for port in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No free local port was found from {preferred} to {preferred + attempts - 1}")


def _wait_for_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("HumanCreator server did not start")


def _confirm_close_with_active_work(window: object, supervisor: object) -> bool:
    """Return whether pywebview may close the native window.

    Returning ``False`` from a pywebview ``events.closing`` handler cancels the
    native close event.  Its confirmation dialog is deliberately created only
    when the supervisor reports active application work.
    """
    request = supervisor.request_shutdown()
    if not request.requires_confirmation:
        return True
    labels = ", ".join(str(item.get("label", "active work")) for item in request.active_work)
    message = (
        f"HumanCreator is still working on: {labels}.\n\n"
        "Select OK to confirm and stop this work, or Cancel to keep HumanCreator open."
    )
    return bool(window.create_confirmation_dialog("Confirm then stop", message))


def main() -> None:
    port = _find_available_port(HOST, PORT)
    url = f"http://{HOST}:{port}"
    # A prior crash may have left an owned child behind.  ``stop_saved`` only
    # signals entries whose creation identity and HumanCreator marker still
    # match; it never scans or terminates arbitrary Python/WSL/ComfyUI work.
    RuntimeSupervisor.stop_saved(confirm_active=True)
    supervisor = get_runtime_supervisor()
    supervisor.start()
    desktop_entry = supervisor.track_current_process("desktop", command=(__file__, *sys.argv))
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None
    close_confirmed = False
    try:
        config = uvicorn.Config("human_creator.server:app", host=HOST, port=port, log_level="info")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="humancreator-server", daemon=True)
        thread.start()
        _wait_for_server(url)
        print(f"HumanCreator is running at {url}")
        class DesktopApi:
            def request_close(self) -> dict[str, bool]:
                nonlocal close_confirmed
                close_confirmed = _confirm_close_with_active_work(window, supervisor)
                if not close_confirmed:
                    return {"requested": False}
                window.destroy()
                return {"requested": True}

        window = webview.create_window("HumanCreator", url, width=1500, height=940,
                                       min_size=(1100, 720), js_api=DesktopApi())

        def on_closing(window: object) -> bool:
            nonlocal close_confirmed
            if close_confirmed:
                return True
            close_confirmed = _confirm_close_with_active_work(window, supervisor)
            return close_confirmed

        window.events.closing += on_closing
        webview.start()
    finally:
        # The managers know their own children and can cancel them without a
        # global Python/WSL process scan.
        try:
            from .server import diagnostic_manager, quick_pipeline_manager
            quick_pipeline_manager.shutdown_all()
            for item in tuple(diagnostic_manager.jobs.values()):
                if item.status in {"queued", "running", "cancelling"}:
                    try:
                        diagnostic_manager.cancel(item.id)
                    except (KeyError, ValueError):
                        pass
        except Exception as error:
            print(f"HumanCreator cleanup warning: {error}", file=sys.stderr)
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)
        # The desktop PID is intentionally skipped in-process; externally
        # invoked stop.bat can verify and stop it after this process exits.
        supervisor.untrack(desktop_entry)
        supervisor.shutdown(confirm_active=close_confirmed)
