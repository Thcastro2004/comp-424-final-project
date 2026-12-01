"""Start, stop and list the training jobs. Each job runs in the background as its own process
and writes its output to training/results/logs/<job>.log.

  env/bin/python training/pipeline.py start            every job, cores shared out automatically
  env/bin/python training/pipeline.py start spsa       one job (with its share of the cores)
  env/bin/python training/pipeline.py stop             stop every job (each finishes cleanly)
  env/bin/python training/pipeline.py status

The dashboard (training/server.py) uses the same functions for its Start and Stop buttons.
"""
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db
import gg

JOBS = ("arena", "spsa", "evolve", "gradient", "realtime", "nn-spsa", "nn-grad")
# Out of 30 cores. evolve is paused (Nov 27): its 8 cores went to SPSA and the two network jobs.
SHARE = {"arena": 5, "spsa": 10, "evolve": 0, "gradient": 3, "realtime": 4, "nn-spsa": 4, "nn-grad": 4}
# The testing arena (testing.py): started by hand from its page, never by "start all". It uses
# nearly every core, so stop the training jobs first.
TEST_JOBS = ("test-fast", "test-real")
MANUAL_JOBS = TEST_JOBS + ("opening-research",)
TEST_WORKERS = 30
PYTHON = os.path.join(gg.ROOT, "env", "bin", "python")


def workers_for(job):
    """Return the job's share of the cores, leaving two for the system and the dashboard."""
    usable = max(len(JOBS), (os.cpu_count() or 4) - 2)
    return max(1, round(SHARE[job] * usable / sum(SHARE.values())))


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                                   # a finished child that was not reaped
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


def status(names=JOBS):
    """Return {job: dict(running, pid, info, heartbeat, args)}."""
    con = db.connect()
    rows = {r["name"]: dict(r) for r in con.execute("SELECT * FROM jobs")}
    con.close()
    out = {}
    for job in names:
        row = rows.get(job, {})
        out[job] = dict(running=alive(row.get("pid")) and row.get("status") == "running", pid=row.get("pid"),
                        status=row.get("status", "never run"), info=row.get("info", ""),
                        heartbeat=row.get("heartbeat"), started=row.get("started"),
                        args=json.loads(row["args"]) if row.get("args") else {})
    return out


def start(job, extra=()):
    """Start one job in the background unless it is running. Returns a message."""
    if job not in JOBS + MANUAL_JOBS:
        return f"unknown job {job}"
    if status((job,))[job]["running"]:
        return f"{job} is already running"
    os.makedirs(db.LOGS, exist_ok=True)
    log = open(os.path.join(db.LOGS, f"{job}.log"), "a")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start {job}\n")
    log.flush()
    if job == "opening-research":
        command = [PYTHON, "-u", os.path.join(gg.ROOT, "training", "openings.py"), *extra]
    else:
        workers = TEST_WORKERS if job in TEST_JOBS else workers_for(job)
        command = [PYTHON, "-u", os.path.join(gg.ROOT, "training", "jobs.py"), job,
                   "--workers", str(workers), *extra]
    with log:
        process = subprocess.Popen(command, cwd=gg.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True, env=os.environ.copy())
    return f"{job} started (pid {process.pid})"


def stop(job):
    """Ask one job to stop: it finishes the game pairs it is playing, then exits."""
    if job not in JOBS + MANUAL_JOBS:
        return f"unknown job {job}"
    current = status((job,))[job]
    if not current["running"]:
        return f"{job} is not running"
    os.kill(current["pid"], signal.SIGTERM)
    return f"{job} asked to stop (pid {current['pid']})"


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    names = sys.argv[2:] or list(JOBS + MANUAL_JOBS)
    if action == "start":
        names = sys.argv[2:] or [job for job in JOBS if SHARE[job]]      # a paused job (share 0) only by name
        for job in names:
            print(start(job))
    elif action == "stop":
        for job in names:
            print(stop(job))
    else:
        for job, s in status(names).items():
            seen = f"{time.time() - s['heartbeat']:.0f}s ago" if s["heartbeat"] else "-"
            print(f"{job:9s} {'RUNNING' if s['running'] else s['status']:10s} heartbeat {seen:>9s}  {s['info']}")


if __name__ == "__main__":
    main()
