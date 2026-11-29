# Shortcuts for the training ground. Run `make` (or `make help`) to list them.
# Every target uses the project's Python in env/ and runs from the repository root.

PY     := env/bin/python
JOB    ?= realtime
ARGS   ?=
# Real-clock test: the best agent of each method (spsa, evolution, gradient, nn-spsa, nn-grad) and v1,
# 10 games per pairing (about 150 games, 2.5 h a round), no oracle, 30 min pause.
RT_OPTS ?= --per-method --top 1 --min-games 50 --pairs 5 --oracle-seconds 0 --every 30

.DEFAULT_GOAL := help
.PHONY: help server start train stop status start-job stop-job restart-job realtime logs match export validate bench speed

help:
	@echo "Training ground"
	@echo "  make server              dashboard in this terminal (Ctrl+C stops only the dashboard)"
	@echo "  make start               every job + the dashboard in the background (run_all.sh)"
	@echo "  make train               every job that is not running yet (no dashboard)"
	@echo "  make stop                stop every job and the background dashboard"
	@echo "  make status              what is running"
	@echo "  make start-job JOB=spsa  start one job ($(JOB) by default); stop-job, restart-job the same way"
	@echo "  make realtime            restart only the real-clock test with RT_OPTS"
	@echo "  make logs JOB=gradient   follow one job's log"
	@echo "One-off tools (extra options go in ARGS=\"...\")"
	@echo "  make match ARGS=\"--b training/versions/v1.py --pairs 100\""
	@echo "  make export AGENT=grad-0006     writes training/results/export/student_agent.py"
	@echo "  make validate                   official validator on agents/student_agent.py"
	@echo "  make bench ARGS=\"--depth 5\"     make speed ARGS=\"A.py B.py --depth 4\""

server:
	$(PY) -u training/server.py $(ARGS)

start:
	training/run_all.sh start

train:
	$(PY) training/pipeline.py start

stop:
	training/run_all.sh stop

status:
	$(PY) training/pipeline.py status

start-job:
	$(PY) -c "import sys; sys.path.insert(0, 'training'); import pipeline; print(pipeline.start('$(JOB)', '$(ARGS)'.split()))"

stop-job:
	$(PY) training/pipeline.py stop $(JOB)

# Asks the job to stop, waits until it has finished its current game pairs, then starts it again.
restart-job:
	-@$(PY) training/pipeline.py stop $(JOB)
	@until ! $(PY) training/pipeline.py status | grep -q "^$(JOB) .*RUNNING"; do echo "waiting for $(JOB) to stop..."; sleep 5; done
	@$(MAKE) --no-print-directory start-job JOB=$(JOB) ARGS="$(ARGS)"

realtime:
	@$(MAKE) --no-print-directory restart-job JOB=realtime ARGS="$(RT_OPTS)"

logs:
	tail -n 30 -f training/results/logs/$(JOB).log

match:
	$(PY) training/match.py $(ARGS)

export:
	@test -n "$(AGENT)" || { echo "usage: make export AGENT=<agent-id>"; exit 1; }
	$(PY) training/export.py $(AGENT) $(ARGS)

validate:
	$(PY) validate_submission.py agents/student_agent.py $(ARGS)

bench:
	$(PY) training/bench.py $(ARGS)

speed:
	$(PY) training/speed.py $(ARGS)
