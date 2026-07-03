"""Launch + monitor background jobs (training / eval reruns) from the dashboard.

Streamlit reruns the whole script on every interaction, so a job can't live in a
Python ``Popen`` held in memory.  Instead each job is launched **detached** in its
own process group, with stdout+stderr streamed to a logfile and a small JSON
sidecar recording its metadata.  Completion is detected with a returncode sentinel
file (``<job>.rc``) written by a tiny shell wrapper, so status survives both
dashboard reruns and a full Streamlit restart.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .paths import OUTPUTS_DIR, ROOT

JOBS_DIR = OUTPUTS_DIR / ".dashboard_jobs"
# derived run configs the dashboard writes go in a SUBDIR, so the job-meta glob
# (JOBS_DIR/*.json, non-recursive) never mistakes a model config for a job.
CFG_DIR = JOBS_DIR / "cfgs"


def _ensure() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)


def new_cfg_path(stem: str) -> Path:
    """Path under CFG_DIR for a dashboard-written run config (kept OUT of the
    job-meta glob).  Caller writes the JSON; returns the path to pass as --config."""
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    return CFG_DIR / f"{stem}.json"


def _is_job_meta(meta) -> bool:
    """True iff a parsed *.json is a job sidecar (vs a stray/legacy config file)."""
    return isinstance(meta, dict) and {"pid", "cmd", "label"} <= meta.keys()


def _meta_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.log"


def _rc_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.rc"


def launch(cmd: list[str], label: str, cwd: str | Path = ROOT) -> str:
    """Launch ``cmd`` detached; return a job_id. stdout+stderr -> <job>.log."""
    _ensure()
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid() % 10000:04d}"
    logf, rcf = log_path(job_id), _rc_path(job_id)
    # wrapper writes the real command's exit code to <job>.rc on completion.
    inner = shlex.join([str(c) for c in cmd])
    wrapped = f"{inner}; echo $? > {shlex.quote(str(rcf))}"
    with open(logf, "w") as out:
        out.write(f"$ {inner}\n\n")
        out.flush()
        proc = subprocess.Popen(
            ["bash", "-c", wrapped], cwd=str(cwd),
            stdout=out, stderr=subprocess.STDOUT,
            start_new_session=True)  # own process group -> killable as a unit
    meta = dict(job_id=job_id, label=label, cmd=cmd, cwd=str(cwd), pid=proc.pid,
                started=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                log=str(logf))
    _meta_path(job_id).write_text(json.dumps(meta, indent=2))
    return job_id


def _pid_alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False          # no such process
    except PermissionError:
        return True           # exists, just not ours to signal
    except Exception:
        return False
    return True


def status(job_id: str) -> dict:
    """Refresh + return job metadata: status in {running, done, failed, stopped}."""
    meta = json.loads(_meta_path(job_id).read_text())
    meta["job_id"] = job_id          # authoritative from the filename stem
    rcf = _rc_path(job_id)
    if rcf.exists():
        try:
            rc = int(rcf.read_text().strip() or "0")
        except ValueError:
            rc = -1
        meta["returncode"] = rc
        meta["status"] = "done" if rc == 0 else "failed"
    elif _pid_alive(meta.get("pid", 0)):
        meta["status"] = "running"
        meta["returncode"] = None
    else:
        meta["status"] = "stopped"   # died/killed without writing a returncode
        meta["returncode"] = None
    return meta


def list_jobs() -> list[dict]:
    """All jobs, newest first, with refreshed status."""
    _ensure()
    out = []
    for mp in JOBS_DIR.glob("*.json"):
        try:
            if not _is_job_meta(json.loads(mp.read_text())):
                continue                 # skip stray configs / non-job JSON
            out.append(status(mp.stem))
        except Exception:
            continue
    return sorted(out, key=lambda m: m.get("job_id", ""), reverse=True)


def tail_log(job_id: str, n: int = 200) -> str:
    p = log_path(job_id)
    if not p.exists():
        return "(no log yet)"
    lines = p.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])


def kill_job(job_id: str) -> None:
    meta = json.loads(_meta_path(job_id).read_text())
    pid = meta.get("pid")
    if not pid:
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.3)
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def clear_finished() -> int:
    """Delete metadata/log/rc for all non-running jobs. Returns count removed."""
    removed = 0
    for m in list_jobs():
        if m["status"] != "running":
            for p in (_meta_path(m["job_id"]), log_path(m["job_id"]),
                      _rc_path(m["job_id"])):
                p.unlink(missing_ok=True)
            removed += 1
    return removed
