CFG ?= configs/experiment.yaml
DATA ?= data
DS ?= bot_iot

.PHONY: install test smoke offline ablation robustness analyze figures all

install:
	pip install -e ".[dev,stats]"
test:
	pytest -q
smoke:
	ecodefender smoke
offline:            ## RQ1 + RQ2 fidelity (3 datasets x 10 seeds x 8 detectors)
	ecodefender offline --config $(CFG) --data-root $(DATA)
ablation:           ## RQ1 attribution
	ecodefender ablation --config $(CFG) --data-root $(DATA)
robustness:         ## RQ3
	ecodefender robustness --config $(CFG) --data-root $(DATA) --dataset $(DS)
	ecodefender drift      --config $(CFG) --data-root $(DATA) --dataset $(DS)
	ecodefender lofo       --config $(CFG) --data-root $(DATA) --dataset $(DS)
	ecodefender transfer   --config $(CFG) --data-root $(DATA)
analyze:
	ecodefender analyze --offline results/offline --out results/analysis --primary $(DS)
figures:
	python scripts/make_figures.py --results results --out figures --dataset $(DS)
all: offline ablation robustness analyze figures
