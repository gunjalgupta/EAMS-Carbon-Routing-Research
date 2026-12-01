CONFIG ?= configs/demo.yaml
PY ?= python

.PHONY: install test demo data main ablation pareto sensitivity scalability all

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

demo:
	$(PY) -m eams.cli main --config configs/demo.yaml

data:
	$(PY) scripts/prepare_electricitymaps.py --config configs/real.yaml

main ablation pareto sensitivity:
	$(PY) -m eams.cli $@ --config $(CONFIG)

scalability:
	$(PY) -m eams.cli scalability

all:
	$(PY) -m eams.cli all --config $(CONFIG)
