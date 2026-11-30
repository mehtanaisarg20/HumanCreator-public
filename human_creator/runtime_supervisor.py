"""Owned-process lifecycle management for the HumanCreator desktop runtime.

Only processes registered through :class:`RuntimeSupervisor` are ever signalled.
The persistent manifest is kept below the application root so ``stop.bat`` can
clean up a crashed session without scanning for unrelated Python/WSL processes.

Live Windows children are assigned to a Win32 Job Object where Windows permits
it, so escalation can terminate the exact owned tree. After a crash Job Object
handles are gone; recovery falls back to ``taskkill /T`` only after checking
the recorded creation time and a HumanCreator command-line marker. Missing
evidence means "leave it alone", never "kill a likely Python process".
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import APP_ROOT


RUNTIME_ROOT = APP_ROOT / ".runtime"
STATE_FILE_NAME = "owned-processes.json"
DEFAULT_GRACE_SECONDS = 8.0
DEFAULT_KILL_SECONDS = 3.0
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _JobObjectBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class OwnedProcess:
    """A process or verified WSL process group owned by this application."""

    id: str
    name: str
    pid: int
    platform: str = "windows"
    command: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=_utc_now)
    gpu: str | None = None
    process_group_id: int | None = None
    wsl_distro: str | None = None
    verification_marker: str | None = None
    process_identity: str | None = None
    terminate_on_shutdown: bool = True
    status: str = "running"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OwnedProcess":
        fields = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        fields.setdefault("id", uuid.uuid4().hex)
        fields.setdefault("name", "unnamed")
        fields.setdefault("pid", 0)
        return cls(**fields)

    def public(self, *, alive: bool | None = None) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("verification_marker", None)
        payload.pop("process_identity", None)
        payload["alive"] = alive
        return payload


@dataclass(frozen=True)
class ShutdownRequest:
    """The UI/API contract used before closing while work is registered."""

    requires_confirmation: bool
    active_work: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ShutdownResult:
    confirmed: bool
    stopped: tuple[str, ...]
    escalated: tuple[str, ...]
    skipped: tuple[str, ...]


class RuntimeSupervisor:
    """Track and stop only HumanCreator-owned local and WSL processes.

    ``track_process`` accepts a ``Popen`` instance created by another manager.
    ``spawn`` is available to new managers and starts a separate process group.
    WSL groups require a marker that is verified from ``/proc/<pid>`` before a
    group signal is sent.
    """

    def __init__(self, app_root: Path = APP_ROOT, *, runtime_root: Path | None = None) -> None:
        self.app_root = Path(app_root)
        configured_root = Path(os.environ.get("HUMANCREATOR_RUNTIME_ROOT", self.app_root / ".runtime"))
        # State must remain within this application on G:. An environment value
        # outside the app root is ignored rather than allowing C: or a shared
        # runtime directory to become a process-control source.
        try:
            resolved_app = self.app_root.resolve()
            resolved_configured = configured_root.resolve()
            configured_root = resolved_configured if resolved_configured == resolved_app or resolved_app in resolved_configured.parents else self.app_root / ".runtime"
        except OSError:
            configured_root = self.app_root / ".runtime"
        selected_root = Path(runtime_root) if runtime_root else configured_root
        try:
            resolved_selected = selected_root.resolve()
            resolved_app = self.app_root.resolve()
        except OSError as error:
            raise ValueError("runtime state path could not be resolved") from error
        if resolved_selected != resolved_app and resolved_app not in resolved_selected.parents:
            raise ValueError("runtime state must remain inside the HumanCreator app root")
        self.runtime_root = resolved_selected
        self.state_path = self.runtime_root / STATE_FILE_NAME
        self.session_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._processes: dict[str, OwnedProcess] = {}
        self._handles: dict[str, subprocess.Popen[Any]] = {}
        self._jobs: dict[str, int] = {}
        self._active_work: dict[str, dict[str, Any]] = {}
        self._started = False

    # Persistent state -------------------------------------------------
    def start(self) -> None:
        """Create the application-rooted state directory and start a fresh session."""
        with self._lock:
            self.runtime_root.mkdir(parents=True, exist_ok=True)
            self._processes = {}
            self._handles = {}
            self._jobs = {}
            self._active_work = {}
            self._started = True
            self._persist()

    def load(self) -> bool:
        """Load a previously persisted owned-process manifest, if present."""
        with self._lock:
            if not self.state_path.is_file():
                return False
            try:
                payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            self.session_id = str(payload.get("session_id", self.session_id))
            self._processes = {
                entry.id: entry for item in payload.get("processes", [])
                if (entry := OwnedProcess.from_dict(item)).pid > 0
            }
            self._active_work = {
                str(item["id"]): dict(item) for item in payload.get("active_work", []) if item.get("id")
            }
            self._started = True
            return True

    def _persist(self) -> None:
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "session_id": self.session_id,
            "updated_at": _utc_now(),
            "processes": [asdict(item) for item in self._processes.values()],
            "active_work": list(self._active_work.values()),
        }
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.state_path)

    def _ensure_started(self) -> None:
        if not self._started:
            self.start()

    def _clear_if_empty(self) -> None:
        if self._processes or self._active_work:
            self._persist()
            return
        try:
            self.state_path.unlink(missing_ok=True)
        except OSError:
            pass

    # Registration -----------------------------------------------------
    def track_current_process(self, name: str = "desktop", *, command: Sequence[str] = (), gpu: str | None = None) -> OwnedProcess:
        """Persist the desktop PID for ``stop.bat`` without killing it locally."""
        return self.register_pid(name, os.getpid(), command=command or tuple(sys.argv), gpu=gpu)

    def register_pid(self, name: str, pid: int, *, command: Sequence[str] = (), gpu: str | None = None,
                     terminate_on_shutdown: bool = True, verification_marker: str | None = None) -> OwnedProcess:
        """Register a PID only when it carries the HumanCreator root marker.

        A PID alone is not ownership evidence because Windows reuses PIDs.
        Requiring the absolute application-root marker prevents the persisted
        state file from acting as a generic process kill-list.
        """
        self._ensure_started()
        if int(pid) <= 0:
            raise ValueError("pid must be positive")
        marker = self._owned_marker(command, verification_marker)
        if terminate_on_shutdown and not marker:
            raise ValueError("terminable processes must include the HumanCreator app-root marker")
        entry = OwnedProcess(uuid.uuid4().hex, name, int(pid), command=list(command), gpu=gpu,
                             verification_marker=marker, process_identity=self._process_identity(int(pid)),
                             terminate_on_shutdown=terminate_on_shutdown)
        with self._lock:
            self._processes[entry.id] = entry
            self._persist()
        return entry

    def track_process(self, process: subprocess.Popen[Any], name: str, *, command: Sequence[str] = (),
                      gpu: str | None = None) -> OwnedProcess:
        """Register an already-created child process for bounded tree cleanup."""
        process_command = command or (process.args if isinstance(process.args, (list, tuple)) else (str(process.args),))
        entry = self.register_pid(name, process.pid, command=process_command, gpu=gpu)
        with self._lock:
            self._handles[entry.id] = process
            self._assign_windows_job(entry, process)
        return entry

    def spawn(self, name: str, command: Sequence[str], *, cwd: str | Path | None = None,
              env: Mapping[str, str] | None = None, gpu: str | None = None, **popen_kwargs: Any) -> OwnedProcess:
        """Start and track an owned child in its own process group/session."""
        if not self._owned_marker(command, None):
            raise ValueError("spawn commands must include the HumanCreator app-root marker")
        options = dict(popen_kwargs)
        if os.name == "nt":
            options["creationflags"] = options.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options.setdefault("start_new_session", True)
        process = subprocess.Popen(list(command), cwd=str(cwd) if cwd else None,
                                   env=dict(env) if env else None, **options)
        return self.track_process(process, name, command=command, gpu=gpu)

    def track_wsl_process(self, name: str, pid: int, *, distro: str, verification_marker: str,
                          process_group_id: int | None = None, wrapper_process: subprocess.Popen[Any] | None = None,
                          command: Sequence[str] = (), gpu: str | None = "cuda") -> OwnedProcess:
        """Register an owned WSL session/group after requiring a verification marker."""
        if int(pid) <= 0 or (process_group_id is not None and int(process_group_id) <= 0):
            raise ValueError("WSL pid and process group must be positive")
        if not verification_marker:
            raise ValueError("WSL process groups require a verification marker")
        self._ensure_started()
        entry = OwnedProcess(uuid.uuid4().hex, name, int(pid), platform="wsl", command=list(command), gpu=gpu,
                             process_group_id=int(process_group_id or pid), wsl_distro=distro,
                             verification_marker=verification_marker)
        with self._lock:
            self._processes[entry.id] = entry
            if wrapper_process is not None:
                self._handles[entry.id] = wrapper_process
                self._assign_windows_job(entry, wrapper_process)
            self._persist()
        return entry

    def untrack(self, entry: OwnedProcess | str) -> None:
        entry_id = entry.id if isinstance(entry, OwnedProcess) else entry
        with self._lock:
            self._processes.pop(entry_id, None)
            handle = self._handles.pop(entry_id, None)
            # A KILL_ON_JOB_CLOSE job cannot be detached. Retain the handle for
            # a live child so an app crash still cleans its tree; close it only
            # once the child has exited. The final supervisor cleanup closes
            # any remaining retained handles.
            if handle is None or handle.poll() is not None:
                self._close_windows_job(entry_id)
            self._clear_if_empty()

    # Active-work confirmation contract ------------------------------
    def begin_work(self, label: str, *, gpu: str | None = None) -> str:
        self._ensure_started()
        work_id = uuid.uuid4().hex
        with self._lock:
            self._active_work[work_id] = {"id": work_id, "label": label, "gpu": gpu, "started_at": _utc_now()}
            self._persist()
        return work_id

    def finish_work(self, work_id: str) -> None:
        with self._lock:
            self._active_work.pop(work_id, None)
            self._clear_if_empty()

    def request_shutdown(self) -> ShutdownRequest:
        with self._lock:
            work = tuple(dict(item) for item in self._active_work.values())
        return ShutdownRequest(requires_confirmation=bool(work), active_work=work)

    # Status/GPU attribution ------------------------------------------
    def _owned_marker(self, command: Sequence[str], explicit: str | None) -> str | None:
        """Return the canonical app-root marker only when the command carries it."""
        marker = str(self.app_root.resolve())
        normalized = marker.replace("/", "\\").casefold()
        values = [str(value).replace("/", "\\").casefold() for value in command]
        if normalized in " ".join(values):
            return marker
        if explicit and str(explicit).replace("/", "\\").casefold() == normalized:
            return marker
        return None

    @staticmethod
    def _windows_process_identity(pid: int) -> str | None:
        """Return Windows creation time; it changes whenever a PID is recycled."""
        if os.name != "nt":
            return None
        try:
            from ctypes import wintypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            try:
                created = wintypes.FILETIME()
                ignored = wintypes.FILETIME()
                if not ctypes.windll.kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(ignored), ctypes.byref(ignored), ctypes.byref(ignored)):
                    return None
                return str((int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime))
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except (AttributeError, OSError):
            return None

    def _process_identity(self, pid: int) -> str | None:
        return self._windows_process_identity(pid) if os.name == "nt" else None

    def _windows_command_line(self, pid: int) -> str | None:
        # PID is validated as an integer, never executable user text.
        command = f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}'; if ($null -ne $p) {{[Console]::Write($p.CommandLine)}}"
        result = self._run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], timeout=4)
        return result.stdout if result.returncode == 0 else None

    def _verify_windows_owned(self, entry: OwnedProcess) -> bool:
        if not entry.process_identity or not entry.verification_marker:
            return False
        if self._windows_process_identity(entry.pid) != entry.process_identity:
            return False
        command_line = self._windows_command_line(entry.pid)
        return bool(command_line and entry.verification_marker.casefold() in command_line.replace("/", "\\").casefold())

    def _verify_posix_owned(self, entry: OwnedProcess) -> bool:
        if not entry.verification_marker:
            return False
        try:
            command_line = Path(f"/proc/{entry.pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return False
        return entry.verification_marker in command_line

    def _verify_local_owned(self, entry: OwnedProcess) -> bool:
        return self._verify_windows_owned(entry) if os.name == "nt" else self._verify_posix_owned(entry)

    def _can_signal(self, entry: OwnedProcess) -> bool:
        """Check ownership before signalling a persisted or WSL process group."""
        if entry.platform == "wsl":
            return self._verify_wsl_owned(entry)
        # An in-memory Popen was created/registered by this supervisor. The
        # persisted recovery path has no handle and must re-verify instead.
        return entry.id in self._handles or self._verify_local_owned(entry)

    def _pid_alive(self, entry: OwnedProcess) -> bool:
        handle = self._handles.get(entry.id)
        if handle is not None:
            return handle.poll() is None
        if entry.platform == "wsl":
            if not self._verify_wsl_owned(entry):
                return False
            return self._wsl_call(entry, ["kill", "-0", str(entry.pid)]).returncode == 0
        if os.name == "nt":
            if not self._verify_windows_owned(entry):
                return False
            result = self._run(["tasklist", "/FI", f"PID eq {entry.pid}", "/NH"], timeout=3)
            return result.returncode == 0 and str(entry.pid) in result.stdout
        try:
            if not self._verify_posix_owned(entry):
                return False
            os.kill(entry.pid, 0)
            return True
        except OSError:
            return False

    def process_status(self, entry: OwnedProcess | str) -> dict[str, Any]:
        item = self._processes[entry if isinstance(entry, str) else entry.id]
        return item.public(alive=self._pid_alive(item))

    def owned_process_status(self) -> list[dict[str, Any]]:
        return [self.process_status(item) for item in tuple(self._processes.values())]

    def gpu_attribution(self) -> dict[str, list[dict[str, Any]]]:
        attribution: dict[str, list[dict[str, Any]]] = {}
        for item in self.owned_process_status():
            key = item.get("gpu") or "unassigned"
            attribution.setdefault(key, []).append(item)
        return attribution

    def status(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "processes": self.owned_process_status(),
                "gpu_attribution": self.gpu_attribution(), "active_work": list(self._active_work.values())}

    # Shutdown ---------------------------------------------------------
    @staticmethod
    def _run(command: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(list(command), capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return subprocess.CompletedProcess(list(command), 1, "", "")

    def _wait_for_exit(self, entry: OwnedProcess, seconds: float) -> bool:
        deadline = time.monotonic() + max(seconds, 0)
        while time.monotonic() < deadline:
            # Once a WSL group leader disappears, its marker can no longer be
            # checked. Do not assume the rest of that group exited or signal an
            # unverifiable recycled PGID; report it as needing manual review.
            if entry.platform == "wsl" and not self._verify_wsl_owned(entry):
                return False
            if not self._pid_alive(entry):
                return True
            time.sleep(0.1)
        if entry.platform == "wsl" and not self._verify_wsl_owned(entry):
            return False
        return not self._pid_alive(entry)

    def _wsl_call(self, entry: OwnedProcess, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return self._run(["wsl.exe", "-d", str(entry.wsl_distro), "--", *command], timeout=5)

    def _verify_wsl_owned(self, entry: OwnedProcess) -> bool:
        if not entry.wsl_distro or not entry.verification_marker:
            return False
        check = self._wsl_call(entry, ["sh", "-c", f"tr '\\0' ' ' < /proc/{entry.pid}/cmdline"])
        return check.returncode == 0 and entry.verification_marker in check.stdout

    def _graceful_stop(self, entry: OwnedProcess) -> bool:
        if entry.platform == "wsl":
            if not self._verify_wsl_owned(entry):
                return False
            group = entry.process_group_id or entry.pid
            self._wsl_call(entry, ["kill", "-TERM", f"-{group}"])
            return True
        handle = self._handles.get(entry.id)
        if handle is not None and os.name != "nt":
            try:
                os.killpg(os.getpgid(handle.pid), signal.SIGTERM)
                return True
            except OSError:
                return False
        if os.name == "nt":
            if handle is not None:
                try:
                    handle.send_signal(signal.CTRL_BREAK_EVENT)
                    return True
                except (AttributeError, OSError):
                    pass
            return self._run(["taskkill", "/PID", str(entry.pid), "/T"], timeout=5).returncode == 0
        try:
            os.kill(entry.pid, signal.SIGTERM)
            return True
        except OSError:
            return False

    def _force_stop(self, entry: OwnedProcess) -> None:
        if entry.platform == "wsl":
            if self._verify_wsl_owned(entry):
                group = entry.process_group_id or entry.pid
                self._wsl_call(entry, ["kill", "-KILL", f"-{group}"])
            return
        if os.name == "nt":
            job = self._jobs.get(entry.id)
            if job and self._terminate_windows_job(job):
                return
            self._run(["taskkill", "/PID", str(entry.pid), "/T", "/F"], timeout=5)
            return
        handle = self._handles.get(entry.id)
        try:
            if handle is not None:
                os.killpg(os.getpgid(handle.pid), signal.SIGKILL)
            else:
                os.kill(entry.pid, signal.SIGKILL)
        except OSError:
            pass

    def shutdown(self, *, confirm_active: bool = False, grace_seconds: float = DEFAULT_GRACE_SECONDS,
                 kill_seconds: float = DEFAULT_KILL_SECONDS) -> ShutdownResult:
        request = self.request_shutdown()
        if request.requires_confirmation and not confirm_active:
            return ShutdownResult(False, (), (), tuple(item["label"] for item in request.active_work))
        stopped: list[str] = []
        escalated: list[str] = []
        skipped: list[str] = []
        skipped_ids: set[str] = set()
        for entry in tuple(self._processes.values()):
            if not entry.terminate_on_shutdown or entry.pid == os.getpid():
                skipped.append(entry.name)
                skipped_ids.add(entry.id)
                continue
            if not self._can_signal(entry):
                skipped.append(entry.name)
                skipped_ids.add(entry.id)
                continue
            if not self._pid_alive(entry):
                stopped.append(entry.name)
                continue
            graceful_sent = self._graceful_stop(entry)
            if graceful_sent and self._wait_for_exit(entry, grace_seconds):
                stopped.append(entry.name)
                continue
            # A verified Windows GUI tree commonly refuses non-forced
            # taskkill while WebView children are alive. Failure of the
            # graceful signal is not a reason to leave the owned tree behind.
            self._force_stop(entry)
            if self._wait_for_exit(entry, kill_seconds):
                escalated.append(entry.name)
            else:
                skipped.append(entry.name)
                skipped_ids.add(entry.id)
        with self._lock:
            for entry_id in tuple(self._processes):
                if entry_id not in skipped_ids:
                    self._close_windows_job(entry_id)
                    self._processes.pop(entry_id, None)
                    self._handles.pop(entry_id, None)
            if not skipped_ids:
                self._active_work.clear()
            self._clear_if_empty()
            if skipped_ids:
                self._persist()
        return ShutdownResult(True, tuple(stopped), tuple(escalated), tuple(skipped))

    @classmethod
    def stop_saved(cls, *, confirm_active: bool = False) -> ShutdownResult | ShutdownRequest:
        supervisor = cls()
        if not supervisor.load():
            return ShutdownResult(True, (), (), ())
        request = supervisor.request_shutdown()
        if request.requires_confirmation and not confirm_active:
            return request
        return supervisor.shutdown(confirm_active=True)

    # Windows Job Objects --------------------------------------------
    # This narrow ctypes wrapper avoids pywin32 and any new cache/install.
    # KILL_ON_JOB_CLOSE makes process-tree cleanup automatic if the desktop
    # itself crashes. Windows can reject assignment when the parent job
    # disallows breakaway; verified taskkill remains the fallback in that case.
    @staticmethod
    def _windows_api() -> Any:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.TerminateJobObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.TerminateJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        return kernel32

    @staticmethod
    def _set_windows_kill_on_close(job: int, api: Any) -> bool:
        limits = _JobObjectExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        return bool(api.SetInformationJobObject(
            ctypes.c_void_p(job),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ))

    def _assign_windows_job(self, entry: OwnedProcess, process: subprocess.Popen[Any]) -> None:
        if os.name != "nt" or entry.id in self._jobs:
            return
        try:
            api = self._windows_api()
            job = api.CreateJobObjectW(None, None)
            if not job:
                return
            job_id = int(job)
            if not self._set_windows_kill_on_close(job_id, api):
                api.CloseHandle(ctypes.c_void_p(job_id))
                return
            if not api.AssignProcessToJobObject(ctypes.c_void_p(job_id), ctypes.c_void_p(int(process._handle))):
                api.CloseHandle(ctypes.c_void_p(job_id))
                return
            self._jobs[entry.id] = job_id
        except (AttributeError, OSError, TypeError):
            return

    def _terminate_windows_job(self, job: int) -> bool:
        try:
            return bool(self._windows_api().TerminateJobObject(ctypes.c_void_p(job), 1))
        except (AttributeError, OSError, TypeError):
            return False

    def _close_windows_job(self, entry_id: str) -> None:
        job = self._jobs.pop(entry_id, None)
        if job:
            try:
                self._windows_api().CloseHandle(ctypes.c_void_p(job))
            except (AttributeError, OSError, TypeError):
                pass


_default_supervisor: RuntimeSupervisor | None = None
_default_lock = threading.Lock()


def get_runtime_supervisor() -> RuntimeSupervisor:
    """Return the desktop supervisor for optional server-side integration."""
    global _default_supervisor
    with _default_lock:
        if _default_supervisor is None:
            _default_supervisor = RuntimeSupervisor()
        return _default_supervisor


def status() -> dict[str, Any]:
    """Callable status interface; it never performs a global process scan."""
    return get_runtime_supervisor().status()


def shutdown_all(*, confirm_active: bool = False) -> ShutdownResult:
    """Callable shutdown interface for a future server lifecycle hook."""
    return get_runtime_supervisor().shutdown(confirm_active=confirm_active)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stop only HumanCreator-owned runtime processes.")
    parser.add_argument("--stop", action="store_true", help="stop the persisted owned process set")
    parser.add_argument("--status", action="store_true", help="print persisted owned-process status")
    parser.add_argument("--confirm-active", action="store_true", help="permit shutdown while registered work is active")
    args = parser.parse_args(argv)
    if args.status:
        supervisor = RuntimeSupervisor()
        if supervisor.load():
            print(json.dumps(supervisor.status(), indent=2))
        else:
            print(json.dumps({"processes": [], "active_work": []}, indent=2))
        return 0
    if not args.stop:
        parser.error("--stop or --status is required")
    result = RuntimeSupervisor.stop_saved(confirm_active=args.confirm_active)
    if isinstance(result, ShutdownRequest):
        print("Active HumanCreator work requires confirmation:")
        for item in result.active_work:
            print(f" - {item['label']}")
        return 3
    print("Stopped: " + (", ".join((*result.stopped, *result.escalated)) or "none"))
    if result.skipped:
        print("Not stopped: " + ", ".join(result.skipped))
    return 0 if not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(_main())
