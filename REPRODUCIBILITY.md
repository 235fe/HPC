# Reproducing the reported comparisons

Run `python verify_results.py` with Python 3.10 or later. The script uses the standard library and reads the CSV files relative to its own location. It checks condition IDs, paired counts and aggregate results. It does not run the simulator.

| Manuscript | File | Selection |
|---|---|---|
| II-A and IX-A | [libero.csv](results/libero.csv) | IX-A, 1,280 Gaussian episodes per method |
| II-B | [gaussian_timing.csv](results/gaussian_timing.csv) | 160 shared episode IDs per method |
| IV | [libero_plus.csv](results/libero_plus.csv) | 10,030 paired instances, one per row |
| V | [libero.csv](results/libero.csv) | V-clean and the corresponding 320-condition subset of IX-A |
| IX-B | [libero.csv](results/libero.csv) | Join the two IX-B controls to IX-A by suite, task, state rank and policy seed |
| IX-D | [libero.csv](results/libero.csv) | 160-episode independent check of call counts |

The V-clean rows omit call counts. The IX-D rows omit success outcomes. Blank fields denote quantities outside the corresponding comparison. The Plus columns use `state` for HPC-State and `anchor` for HPC-Anchor. Policy time is measured separately from episode wall time.

## Controller

[policy.py](src/policy.py) implements the gate in Algorithm 1. Pass the zero-based replan index, the state score, the last accepted index (initially None) and the number of accepted calls (initially zero). Only an accepted call updates the latter two quantities. The state threshold is strictly greater than 0.1.

| Code | Method |
|---|---|
| F | Direct |
| ALWAYS | Always-IDM |
| T | HPC-Anchor |
| H | HPC-State |
| AR | HPC-Rand |
| S | State-score-only |
| R, P | Random and periodic controls |

HPC-Rand uses the suite and episode quarter to index the calibrated probabilities described in Supplementary Table S13. The random controls use a physical initial-state hash and a policy seed. The caller supplies the fitted score and calibration parameters.

[noise.py](src/noise.py) applies deterministic Gaussian noise to both camera streams. [features.py](src/features.py) implements the 64-dimensional BASE representation in Supplementary Section 1.3. These two modules require NumPy. To run their local checks from the repository root:

```sh
python -c "from src import noise, features; print(noise.selftest(), features.selftest())"
```

The repository contains selected source modules and evaluation records. End-to-end rollouts additionally require the simulator, model weights, fitted state scorer and evaluation runtime.
