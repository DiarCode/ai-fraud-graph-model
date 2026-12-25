# Revision artifact

Corrected experiments for *Graph Refresh Is Not the Lever: Point-in-Time Utility and Decision Compatibility of Graph Adaptation for Fraud Detection*.

This folder implements the fixes from the independent audit. The original audit registry is at `../AUDIT_ISSUE_REGISTRY_ORIGINAL.csv`; every issue is mapped to its revision status in `RESPONSE_TO_AUDIT.md`. This folder is the corrected evidence package.

## What changed

1. **Elliptic graph experiment.** All 234,355 Elliptic edges are same-step. Under a 2-step label delay no neighbour label is matured at a node's decision time, so the old neighbour-label rates were identically zero. The revision records that diagnostic and replaces the old graph block with label-free structural features: degree, PageRank, local clustering, and k-core on the same-step graph at each node's time step. The rewired control is a degree-preserving double-edge swap within each time step. The result is reported as a weak/ambiguous structural effect, not a topology effect.
2. **Adaptation.** The old classifier-only/full/oracle heads were trained on labels matured by the end of the test window, including test-window labels. The revision uses a decision time `tau`, a frozen pipeline at `tau - 5`, an updated pipeline at `tau`, and the pending cohort `tau - 2 < t <= tau` as the test set. No test label enters any deployable training set; the oracle is the only exception and is labelled as such.
3. **Bootstrap.** The old synthetic bootstrap collapsed duplicate block draws through `isin`. The revision resamples block row indices with replacement, so a block drawn twice contributes its rows twice. The revision uses a two-level bootstrap that resamples seeds and 7-day blocks; the point estimate is the mean of the three per-seed differences.
4. **Synthetic compatibility.** The old encoder/head features included `matured_fraud`/`matured_rate` built from labels not matured at the origin. The revision removes all label-derived features, standardizes the account features, and reports two seeds. The synthetic check is secondary; the Elliptic compatibility test is primary.
5. **Rate denominator.** The synthetic graph block divides by the number of matured neighbours and reports matured-degree coverage, instead of dividing by total degree with pending labels counted as zero.
6. **PaySim robustness.** The main table retains the original total-degree denominator, which attenuates the graph arm. The revision discloses this limitation. A matured-degree, multi-seed PaySim rerun is left to future work because the 6.3 million-row sweep is expensive; the included `paysim_v2_sensitivity.py` is an optional one-seed check.
7. **Statistics.** The synthetic utility map is run with three LightGBM seeds; the contrasts are reported against both raw B0 and the immediate ladder parent B1.

## Layout

```
code/
  config.py                  paths and protocol constants
  common.py                  Elliptic loader, GAE, Procrustes, heads, metrics
  synth_features.py          corrected synthetic features and graph block
  test_append_future_v2.py   corrected append-future gate
  elliptic_features.py       label-free Elliptic structural features + coverage gate
  exp1_elliptic_v2.py        corrected Elliptic utility (6 arms, 3 seeds)
  exp1_synthetic_v2.py       corrected synthetic utility (5 arms, 3 seeds)
  exp2_leakage_v2.py         leakage decomposition (4 arms, 3 seeds)
  bootstrap_v2.py            corrected paired moving-block bootstrap
  exp2_compat_synthetic_v2.py label-free synthetic compatibility
  exp2_exp3_elliptic_v2.py   point-in-time compatibility and adaptation
  paysim_v2_sensitivity.py   matured-degree and seed sensitivity
  exp4_calibration_v2.py     calibration/cost on the corrected scores
  verify_revision.py         deterministic checks over the result files
  results/                   corrected result CSVs; large score caches are regenerated
  figures/                   revised figure scripts and PDFs
  legacy/                    original PaySim and AMLworld scripts for provenance
  decisions.tsv              audit trail
  requirements.txt
  run_all.sh
  data/README.md
```

## Data

The scripts read the project data through `config.py`. Set `PIT_DATA_ROOT` to the folder that contains `code_and_dataset/` and `analysis/impl/data/`, or place the data in the default project layout. Raw data are not redistributed. See `data/README.md` for the sources, expected counts, and licence notes.

## Environment

The reference environment is macOS arm64 with Python 3.13.11:

```
pandas 3.1.2
numpy 2.5.5
scikit-learn 1.10.0
lightgbm 4.7.0
torch 2.16.0 (MPS)
networkx 3.7
scipy 1.18.1
matplotlib 3.11.2
```

Install with `pip install -r requirements.txt` or use `uv run --with ...`.

## Run

```
cd code
bash run_all.sh
```

The full sequence takes roughly one to two hours on the reference machine. The synthetic utility and the two-level bootstrap dominate. The optional PaySim sensitivity is commented out because it is not used in the paper. For a smoke test, run:

```
uv run --with pandas --with numpy python3 verify_revision.py
```

after the result files exist.

## Evidence and audit trail

`decisions.tsv` records the design forks, the evidence pointer for each, and the predicate state. `verify_revision.py` rechecks the label-timing, coverage, rewiring, bootstrap-multiplicity, and metric-consistency assertions and writes `results/verification_summary.json`.

## Known limits

- The Elliptic edgelist is same-step. The revision does not claim a neighbour-label graph result on Elliptic; it reports the coverage diagnostic and a label-free structural test.
- The synthetic corpus has an undocumented generator; the revision keeps the paper's simulation disclosure.
- The PaySim main table is single-seed and uses the total-degree denominator; the optional sensitivity is not part of the paper's claims.
- The code is a research artifact, not a production system.
