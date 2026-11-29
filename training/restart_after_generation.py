"""Wait until the evolution finishes its current generation, then restart the evolution and the
real-time job so they use the current agent code (stopping the evolution mid-generation would
throw away its games).

  setsid nohup env/bin/python training/restart_after_generation.py > training/results/logs/restart.log 2>&1 &
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db
import pipeline

JOBS = ("evolve", "realtime")

con = db.connect()
before = db.last_progress(con, "evolve")[0]
print(f"waiting for the evolution to finish generation {0 if before is None else before + 1}", flush=True)
while db.last_progress(con, "evolve")[0] == before:
    time.sleep(30)
for job in JOBS:
    print(pipeline.stop(job), flush=True)
while any(pipeline.status()[job]["running"] for job in JOBS):
    time.sleep(5)
for job in JOBS:
    print(pipeline.start(job), flush=True)
db.log(con, "pipeline", "evolve and realtime restarted on the current agent code after a finished generation")
