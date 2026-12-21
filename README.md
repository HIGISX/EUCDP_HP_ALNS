# HP-ALNS for electric vehicle–UAV collaborative delivery

This repository contains the implementation and 27 synthetic benchmark instances for *HP-ALNS: A Hybrid Portfolio-Based Adaptive Large Neighborhood Search for Electric Vehicle–UAV Collaborative Delivery*.

HP-ALNS jointly assigns customers to depot-based UAV sorties and multi-stop electric vehicle routes. It selects a starting plan from three constructions, adapts destroy and repair operators, and recombines routes through restricted set partitioning. The optimizer uses SciPy's bundled HiGHS solver.

The repository root contains the revised implementation used for the CPU-time experiments. The [previous release](legacy/README.md) is self-contained and uses a fixed iteration count.

[Benchmark data](data/) · [Instance manifest](instances.csv) · [HP-ALNS implementation](hp_alns.py) · [Legacy version](legacy/)

## Quick start

Use Python 3.12 in a fresh virtual environment. Run the following commands from the directory containing this README, with Python assertions enabled.

```sh
python -m pip install -r requirements.txt
python benchmark.py
python run.py
```

The command `python benchmark.py` reconstructs each instance from its generation seed and verifies the JSON data against `instances.csv`. The default run solves `c-B-20-k4-s1` with HP-ALNS and seed 2026. The terminal shows cost, EV route count and UAV sortie count. Open `output/one/c-B-20-k4-s1_2026_Full.json` for the routes.

Each entry of `events` contains elapsed process CPU seconds, incumbent cost in cost units (CU), stage, EV routes and UAV customer IDs, in that order. The final entry is the best feasible plan recorded by the cutoff. Node 0 is the depot. Every logged improvement is checked for complete and unique customer service, route closure, loads, UAV range and objective value.

## Run the experiments

| Command | Scope |
| --- | --- |
| `python run.py one --case rc-B-50-k6-s1 --method Full --seed 2027` | One selected case, method and seed |
| `python run.py demo` | All eight configurations on one 20-customer case |
| `python run.py benchmark` | HP-ALNS on all 27 cases with one seed |
| `python run.py study` | All 27 cases × five matched seeds × eight configurations |
| `python analyze.py` | After `study`, validate trajectories, summarize Tables 2–4 and generate convergence curves |
| `python exact.py` | Nine small-instance optima and all scenarios for Tables 5–7 |

The study has a nominal budget of 2,736 CPU seconds plus overhead. It resumes from validated files under `output/study/`. Use a fresh output directory after code or environment changes. Other commands replace their own outputs. The analysis writes CSV files and `convergence.pdf` to `output/summary_study/`. Exact solutions and scenario summaries are written to `output/exact/`. No precomputed results are required.

| Method label | Configuration |
| --- | --- |
| Full | HP-ALNS |
| MS | Multi-start ALNS |
| Dual | Dual-adaptive ALNS |
| Extended | Adapted SISSRs, our EUCDP adaptation of [Nguyen et al. (2022)](https://doi.org/10.1016/j.ejor.2021.07.008) |
| Single | Only the UAV-aware nearest-neighbor starting plan |
| Static | Fixed operator weights |
| NoRoute | Route-aware removal disabled |
| NoPool | Route pool and recombination disabled |

## Benchmark design

The JSON files under `data/` are the reference inputs. Each combination of layout (r random, c clustered, rc mixed) and size (20, 50, 100 customers) has three cases. The third clustered 20-customer case uses its internal seed 4 and ID `c-B-20-k4-s4`. The same input is named `c-B-20-k4-s3.json` in the legacy dataset. Instance seeds govern generation. Search seeds govern the randomized algorithm.

- The depot and customer records contain coordinates. Customer fields `q` and `li` are demand and UAV eligibility. Each eligible UAV delivery is a separate round trip from the depot.
- `Q_ev` and `Q_uav` are payload capacities. `L_uav` limits round-trip flight length. Benchmark EVs start with sufficient charge. No charging decisions are modeled.
- Each EV route costs `f_ev` plus `a_ev` times its ground length. The default ground length is Euclidean length multiplied by `rho = 1.3`. A UAV sortie costs `f_uav` plus `a_uav` times its Euclidean round-trip distance.
- The heuristic entry point uses these baseline distances. The exact scenario script varies prices, payload, capacity, EV and UAV range, and ground distances one factor at a time. It enumerates feasible EV subsets, obtains their shortest tours by dynamic programming and solves a full set-partitioning model. Scenario means include feasible cases only.

## Timing and interpretation

The study uses seeds 2026–2030 and process CPU cutoffs of 0.6, 2 and 5 seconds for 20, 50 and 100 customers, respectively. Timed work includes construction, search and recombination. A running operation may finish after the cutoff. Only improvements recorded by the cutoff count. Each method runs serially. MS and Dual restart after 3,000 iterations with a seed increment of 10,000. Each HP-ALNS recombination call has a wall-time limit of 8% of the nominal CPU budget. Hardware, system load and software versions can change the result of a timed search even with fixed seeds.

The analysis averages five runs per instance before paired comparisons. Positive reductions and wins favor HP-ALNS. Absolute differences up to 0.000001 CU count as ties. The exact two-sided signed-rank test excludes zero differences and assigns midranks to tied magnitudes. Holm adjustment covers the three included comparisons and the four ablations separately. The original analysis also included two historical comparators in the first family, so adjusted values can differ.

The root scripts cover the main benchmark, ablations and exact scenarios. The repository excludes auxiliary datasets, separate exploratory runs, precomputed results and generated figures. See [legacy/README.md](legacy/README.md) for the earlier iteration-based experiments.
