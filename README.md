# Multi-site scheduling for satellite QKD over India

Simulation framework for scheduling a single low Earth orbit quantum satellite
across several Indian ground stations **within one pass**, under retargeting
dead time, stochastic cloud, and composable finite-key constraints.

Everything in the accompanying manuscript is produced by the code in this
repository. Each experiment writes a JSON file under `results/tables/` with its
full configuration and per-episode results, and each figure is regenerated from
those files. The baselines run in seconds; the learned-policy results need 55
training runs of about 38 minutes each on one core, so use a many-core machine
for those.

The scheduler proposed in the paper is `FiniteKeyPlanner` in
`src/baselines.py`: a causal receding-horizon planner that plans the rest of
each pass exactly under the dead-time constraints, once per subset of visible
stations, and commits to the plan with the largest expected finite-key length.
In the main study it distils 97.5 % of a perfect-information reference
schedule, against 72 % for the best heuristic and 75 ± 6 % for PPO.

---

## 1. What the framework models

**Angle-dependent retargeting.** A handover from station *a* to station *b*
costs `Δθ/ω_max + t_settle + t_acquire`, during which no station receives key.
`Δθ` is the angle the two stations subtend at the satellite (`src/geometry.py`).
The first lock of a pass is an *acquisition* and costs `t_settle + t_acquire`
with no slew. Earlier schedulers (Polnik et al. 2020, Wang et al. 2023) already
schedule within a pass with a fixed switching allowance; what is different here
is that the cost depends on the pair of stations and on the slew rate.

**A pooled finite-key block per station.** `src/qkd.py` implements the
composable decoy-state BB84 bound of Lim et al. (2014). Each station holds one
block per accounting horizon (24 h by default), processed once at the end, and
the objective is the sum of the block lengths. Below a threshold a block is
worth exactly zero, so the objective is not additive over contacts.

**Observed cloud.** `src/weather.py` drives a hidden line-of-sight state from
hourly ERA5 low, mid and high cloud cover at each site (2005-2024, in
`data/era5/`). Training uses 2005-2018 and evaluation 2019-2024. A synthetic
model is kept for the sim-to-data transfer test only.

**A reference and a bound.** `src/baselines.py` contains five causal
heuristics, a perfect-information reference schedule B6 (exact per-pass dynamic
program on weighted additive surrogates, replayed in the environment) and a
certified upper bound UB on the key of any schedule. B6 is a feasible schedule,
not an optimum; the optimum lies between B6 and UB.

---

## 2. Quick start

```bash
git clone <this repository>
cd QKD-Project
make setup      # creates .venv (Python 3.12) and installs dependencies, ~2 min
make e2         # fastest end-to-end check, ~1 s
```

`make setup` uses [uv](https://github.com/astral-sh/uv) if it is on your PATH
and falls back to `python3.12 -m venv` otherwise. No GPU, no database and no
account registration are needed for anything in the paper. Dependencies are
pinned in `requirements.txt`; the significant ones are numpy, scipy, skyfield,
gymnasium, stable-baselines3 and matplotlib.

`make e2` should print a total link loss of **35.92 dB** against a published
35.91 dB and a maximum QBER error of **0.0007 percentage points**. If it does,
the channel and protocol layers are working and every other target will run.

---

## 3. Reproducing every number in the paper

```bash
make paper-numbers W=16     # batteries on 16 workers, then 55 training runs
```

| Target | What it produces | Cost |
|---|---|---|
| `make test` | 16 unit tests: geometry, finite-key layer, dead time and dwell, fairness, planners | seconds |
| `make check` | numerical check of the certified bound on 20,000 blocks | seconds |
| `make satquma SATQUMA=<clone>` | finite-key layer against the SatQuMA code on identical counts | seconds |
| `make e2` | channel and protocol validation | ~1 s |
| `make e1` | co-visibility surveys: India, Europe, 600 km, 15° mask | minutes |
| `make e5`, `make e6` | finite-key threshold; ground-aperture sweep | seconds |
| `make e7` | closed-form break-even rule against numerical evaluation | seconds |
| `make e3` | heuristics, reference B6 and bound UB, 200 held-out days | ~12 s on 16 cores |
| `make e4` | slew-rate sweep, India and Europe | ~1 min on 16 cores |
| `make e8` | sensitivity: mask, altitude, season, horizon, forecast, cloud model, aperture, Europe | ~5 min on 16 cores |
| `make e9` | B6 and UB against the exact optimum, by enumeration, on 2- and 3-station instances | ~6 min on 8 cores |
| `make e10` | nested networks of 2 to 8 stations; planner timing | ~5 min on 10 cores |
| `make e11` | ablation of the finite-key planner in seven conditions | ~5 min on 12 cores |
| `make train` | PPO, 10 seeds | 36 min per seed, one core each |
| `make ablations` | 4 ablations × 5 seeds | as above |
| `make variants` | synthetic-trained, July, Europe, 72 h (with and without block state), 5 seeds each | as above |
| `make aggregate` | seed statistics and paired tests → `summary.json` | seconds |
| `make tables` | LaTeX rows of every results table → `results/latex/` | seconds |
| `make figures` | all figures | seconds |

The training loops in the Makefile are sequential; on a server run the
`train_ppo.py` invocations in parallel, one per core.

### Which command produces which table or figure

| Paper item | Produced by | Written to |
|---|---|---|
| Pairwise co-visibility, Europe comparison, Figs. 1-2 | `make e1` | `e1_covisibility.json`, `e1_europe.json` |
| Link budget and protocol validation, Fig. 3 | `make e2` | `e2_validation.json` |
| Threshold vs loss, Figs. 4-5 | `make e5` | `e5_finite_key.json` |
| Break-even rule table | `make e7` | `e7_breakeven.json` |
| Accounting table, main comparison (heuristics, B6, UB), Figs. 6, 8 | `make e3` | `e3_baselines.json` |
| Slew sweep, Fig. 7 | `make e4` | `e4_slew_sweep.json` |
| Sensitivity table | `make e8` | `e8_sensitivity.json` |
| PPO rows, ablations, Figs. 9-11, 13 | `make train ablations variants aggregate` | `ppo_*.json`, `summary.json` |
| Aperture table | `make e6` | `e6_aperture.json` |
| Exact-optimum table, Fig. 14 | `make e9` | `e9_exact.json` |
| Scaling table, Fig. 15 | `make e10` | `e10_scaling.json` |
| Planner ablation table | `make e11` | `e11_planner_ablation.json` |
| SatQuMA comparison | `make satquma` | `satquma_check.json` |

`results/tables/*.json` and `results/figures/*.pdf` are committed.

---

## 4. Verifying it against published work

`make e2` reproduces the uplink budget of Behera & Sinha, EPJ Quantum Technol.
11:66 (2024), correction 12:107 (2025), in three separate parts. The parts are
kept apart on purpose, because what matters is the distinction between what is
*verified* and what is *calibrated*.

| Check | Free parameters | Result |
|---|---|---|
| Tx gain, path loss, Rx gain against their Table 1 | none | max error **0.004 dB** |
| All eight rows assembled into a total loss | none | **35.92 dB** vs published 35.91 dB |
| QBER at three sites | two detector params, three constraints | max error **0.0007 pp** |
| Implied source rate consistency across the three sites | none beyond the above | **5.79 ± 0.20 MHz**, 3.5 % spread |

The finite-key layer is checked separately against
[SatQuMA](https://github.com/cnqo-qcomms/SatQuMA), the code behind Sidhu et al.,
npj Quantum Inf. 8:18 (2022). `make satquma` passes identical detection and
error counts to SatQuMA's routines and to `src.qkd.secret_key_length` for 85
blocks from 20 to 40 dB and 10^8 to 10^12 pulses. Thresholds agree to three
significant figures and key lengths to within one bit once both codes floor a
negative lower bound at zero (SatQuMA does not; without the floor this code is
at most 1.4 % higher, just above the threshold).

The last row of the table is the meaningful one. Our per-pulse key-rate formula reproduces
theirs up to a *single* unstated constant, and the same constant comes out at
all three sites independently, which is what makes it a validation rather than
a fit.

---

## 5. Layout

```
src/
  stations.py   ground stations: 8 Indian candidates + a 5-site European control
  geometry.py   SGP4 propagation, study orbit, Sun elevation, look-angle separation
  channel.py    link budget: diffraction, Kasten-Young air mass, Hufnagel-Valley
  qkd.py        decoy-state BB84: asymptotic rate, composable bound, additive majorants
  weather.py    ERA5-driven cloud episodes and the synthetic model
  env.py        Gymnasium POMDP, actions {STAY, retarget to j}, 5 s decision grid
  baselines.py  B1-B5 heuristics, the finite-key planner, reference B6,
                certified bound UB, exact optimum by enumeration
scripts/
  common.py              the default condition, train/test splits, batteries
  fetch_cloud.py         one-off ERA5 download via Open-Meteo
  check_bound.py         numerical check of the bound
  check_satquma.py       finite-key layer against a SatQuMA clone
  e1 ... e11             experiments (see the table above)
  train_ppo.py           PPO training, held-out evaluation, transfer, timing
  aggregate.py           seed statistics and paired tests
  make_tables.py         LaTeX rows of every results table
  make_figures.py        all figures, read only from results/tables/
tests/         unit tests (pytest)
data/era5/     committed hourly cloud series, one .npz per site
results/
  tables/    committed JSON, one file per experiment
  latex/     committed table rows generated from them
  figures/   committed PDF figures
  models/    trained agents (git-ignored)
```

---

## 6. Determinism and what varies between runs

Evaluation episode *i* uses seed `10000 + i`, which fixes the day of the orbit,
the calendar day of the weather record and the hidden cloud state, so every
policy sees identical episodes and all comparisons are paired. Geometry,
channel, finite-key arithmetic, heuristics, B6 and UB are deterministic.

PPO is not stable across training seeds. Over ten seeds the main policy ranges
from 41 % to 86 % of the reference B6 (mean 66 %, best heuristic 61 %). Report
seed statistics, never a single run; `scripts/aggregate.py` computes them.

---

## 7. Data

**Orbits.** A synthetic sun-synchronous orbit at 500 km with local time of
ascending node 12:00 (`geometry.study_satellite`). The training geometry uses
mean anomaly 0° over 60 days and the held-out geometry 137° over 30 days.

**Cloud.** Hourly ERA5 cloud cover (low, mid, high, total) at the grid point
nearest each of the 13 sites, 2005-2024, downloaded once through the Open-Meteo
archive API (`scripts/fetch_cloud.py`, no account needed) and committed under
`data/era5/` (about 8 MB). ERA5 is a 0.25° reanalysis and does not resolve the
local conditions of a mountain observatory; the paper lists this among its
limitations.

---

## 8. Citation

The manuscript is not yet public. This repository is the code that accompanies
it; the LaTeX source is deliberately excluded while the paper is under review.
