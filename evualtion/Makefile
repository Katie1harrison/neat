SHELL := /bin/bash
PYTHON ?= python3
RUNNER := evaluation.py
JOBS   ?= $(shell nproc 2>/dev/null || echo 4)

.PHONY: all sweep list clean

all: sweep

sweep:
	@find . -type f -name codes.py -print0 \
	 | xargs -0 -P$(JOBS) -I% \
	   bash -lc 'echo "==> %"; exec $(PYTHON) -u $(RUNNER) --codes "%" --all'

list:
	@find . -type f -name codes.py -print0 \
	 | xargs -0 -P1 -I% \
	   bash -lc 'echo "==> %"; $(PYTHON) -u $(RUNNER) --codes "%" --list; echo'

clean:
	@find . -type f -name "*_result.json" -delete
