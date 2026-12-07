PY := .venv/bin/python
W  ?= 8          # worker processes for the baseline batteries
EP ?= 200        # held-out episodes

.PHONY: help setup data check test satquma e1 e2 e3 e4 e5 e6 e7 e8 e9 e10 e11 \
        train ablations variants aggregate tables figures paper-numbers all \
        clean-cache

help:
	@echo "Reproduction targets.  The batteries parallelise over episodes (W=)."
	@echo "PPO training is ~3M steps per run on one core; the paper used 55 runs,"
	@echo "so run 'train', 'ablations' and 'variants' on a many-core machine."
	@echo ""
	@echo "  make setup       create .venv and install dependencies"
	@echo "  make data        download hourly ERA5 cloud cover (already committed)"
	@echo "  make test        unit tests of the simulator, key layer and planners"
	@echo "  make check       numerical check of the certified upper bound"
	@echo "  make satquma     finite-key layer against SatQuMA (SATQUMA=path to a clone)"
	@echo "  make e2          channel + protocol validation"
	@echo "  make e1          co-visibility survey: India, Europe, 600 km, 15 deg"
	@echo "  make e5 e6       finite-key threshold; ground-aperture sweep"
	@echo "  make e7          closed-form break-even rule vs numerical evaluation"
	@echo "  make e3          baselines, reference B6 and bound UB, main study"
	@echo "  make e4          slew-rate sweep, India and Europe"
	@echo "  make e8          sensitivity: mask, altitude, season, horizon, ..."
	@echo "  make e9          B6 and UB against the exact optimum on small instances"
	@echo "  make e10         scaling with the number of stations, planner timing"
	@echo "  make e11         ablation of the finite-key planner"
	@echo "  make train       PPO, 10 seeds"
	@echo "  make ablations   4 ablations x 5 seeds"
	@echo "  make variants    synthetic-trained, July, Europe, 72 h horizon"
	@echo "  make aggregate   seed statistics and paired tests -> summary.json"
	@echo "  make tables      LaTeX rows of every results table -> results/latex"
	@echo "  make figures     rebuild every figure from results/tables"
	@echo ""
	@echo "  make paper-numbers   everything the manuscript reports"

setup:
	@if command -v uv >/dev/null 2>&1; then \
	    uv venv --python 3.12 .venv; \
	    uv pip install --python .venv/bin/python -r requirements.txt; \
	else \
	    python3.12 -m venv .venv; \
	    $(PY) -m pip install -q --upgrade pip; \
	    $(PY) -m pip install -q -r requirements.txt; \
	fi

data:
	$(PY) scripts/fetch_cloud.py --first 2005 --last 2024

check:
	$(PY) scripts/check_bound.py

test:
	$(PY) -m pytest -q tests

SATQUMA ?= ../SatQuMA
satquma:
	$(PY) scripts/check_satquma.py --satquma $(SATQUMA)

# --- experiments -------------------------------------------------------------
# Every command below is the exact invocation whose output is quoted in the
# manuscript.  The experimental condition is echoed into the "setup" key of
# each JSON file under results/tables/.

T := results/tables
E1 := $(PY) scripts/e1_covisibility.py --days 365 --fine-days 30 --dt 30

e1:
	$(E1) --network india_all --alt-km 500 --mask 20
	$(E1) --network europe    --alt-km 500 --mask 20 --out $(T)/e1_europe.json
	$(E1) --network india_all --alt-km 600 --mask 20 --out $(T)/e1_alt600.json
	$(E1) --network india_all --alt-km 500 --mask 15 --out $(T)/e1_mask15.json

e2:
	$(PY) scripts/e2_validate_channel.py

e3:
	$(PY) scripts/e3_baselines.py --episodes $(EP) --workers $(W)

e4:
	$(PY) scripts/e4_slew_sweep.py --episodes $(EP) --workers $(W)

e5:
	$(PY) scripts/e5_finite_key.py

e6:
	$(PY) scripts/e6_aperture.py

e7:
	$(PY) scripts/e7_breakeven.py

e8:
	$(PY) scripts/e8_sensitivity.py --episodes $(EP) --workers $(W)

e9:
	$(PY) scripts/e9_exact.py --episodes $(EP) --workers $(W)

e10:
	$(PY) scripts/e10_scaling.py --episodes $(EP) --workers $(W)

e11:
	$(PY) scripts/e11_planner_ablation.py --episodes $(EP) --workers $(W)

TRAIN := $(PY) scripts/train_ppo.py --episodes $(EP)

train:
	for s in 0 1 2 3 4 5 6 7 8 9; do $(TRAIN) --seed $$s; done

ablations:
	for a in no_block no_forecast no_shaping myopic; do \
	  for s in 0 1 2 3 4; do $(TRAIN) --seed $$s --ablate $$a; done; done

variants:
	for s in 0 1 2 3 4; do \
	  $(TRAIN) --seed $$s --train-weather synthetic; \
	  $(TRAIN) --seed $$s --month 7 --no-transfer; \
	  $(TRAIN) --seed $$s --network europe --no-transfer; \
	  $(TRAIN) --seed $$s --hours 72 --no-transfer; \
	  $(TRAIN) --seed $$s --hours 72 --ablate no_block --no-transfer; \
	done

aggregate:
	$(PY) scripts/aggregate.py

tables:
	$(PY) scripts/make_tables.py

figures:
	$(PY) scripts/make_figures.py

paper-numbers: test check e2 e1 e5 e6 e7 e3 e4 e8 e9 e10 e11 train ablations \
               variants aggregate tables figures

all: paper-numbers

clean-cache:
	rm -rf data/cache
