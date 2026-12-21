# EUCDP HP-ALNS — previous version

This directory preserves the earlier iteration-based comparison of LNS, ALNS and HP-ALNS on 27 synthetic instances. For the revised experiments with equal CPU-time budgets, use the [current implementation](../README.md) at the repository root.

## Setup and quick start

Use Python 3.10 or later. From the repository root, change into this directory and run the following commands in a virtual environment.

```sh
cd legacy
python -m pip install -r requirements.txt
python run.py --instances data/c-B-20-k4-s1.json --iterations 1000 --repeats 1
```

The examples below assume that your working directory is `legacy/`. For a quick test of all three methods, set `--iterations 20`. Use `--seed` to set the first random seed. Each repeat increments it by one.

## Files and results

| Path | Purpose |
| --- | --- |
| `data/` | The 27 original JSON instances |
| `src/` | Data structures, solver wrappers, objective functions and feasibility checks |
| `eucdp_solver_LNS.py`, `eucdp_solver_ALNS.py` | Legacy search operators and solvers |
| `run.py` | Run selected algorithms and validate their solutions |
| `plot.py` | Plot routes and convergence from local run outputs |
| `outputs/summary.csv` | Costs, running times, route counts, assignments and distances |
| `outputs/solutions/` | Final EV routes and UAV assignments in JSON format |
| `outputs/histories/` | Best cost by iteration in CSV format |

The depot is node 0. Each EV route starts and ends at the depot. Each UAV serves a single customer on a round trip from the depot. The validator checks service coverage, capacity and flight range before saving a solution.

The original file `data/c-B-20-k4-s3.json` has the internal ID `c-B-20-k4-s4` and seed 4. The current release uses that ID as its filename. The customer data are identical.

## Run all 27 instances

```sh
python run.py --instances data --iterations 50000 --repeats 20 --seed 2026
```

To run only the previous version of HP-ALNS, use a separate output directory.

```sh
python run.py --instances data --methods HP-ALNS --iterations 50000 --repeats 20 --output outputs/hp_only
```

These commands specify an iteration count for the main search. Initialization costs vary by method, so equal iteration counts do not imply equal CPU time.

## Plot a single instance

Run the quick-start example first, then generate the figures.

```sh
python plot.py --instance data/c-B-20-k4-s1.json --output outputs --figures figures
```

The plotting script uses the first matching run for each method. It writes route comparisons and convergence plots to `figures/` as PNG and PDF files, with the suffixes `__routes` and `__convergence`.
