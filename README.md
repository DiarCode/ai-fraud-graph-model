# Graph refresh revision release

**Paper.** *Graph Refresh Is Not the Lever: Point-in-Time Utility and Decision Compatibility of Graph Adaptation for Fraud Detection.*
**Author.** Zhappasbai Parasat, School of Artificial Intelligence and Data Science, Astana IT University.
**Revision date.** 2026-12-25.
**Status.** Corrected manuscript built and verified. Independent verification returned READY FOR SUBMISSION modulo the external metadata items below. The artifact is ready for a public repository; the URL and archive DOI must be inserted before submission.

## What this release contains

```
release/
  manuscript/        revised manuscript source, PDF, tables, figures, refs
  code/              corrected experiments, results, decision trail, checks
  AUDIT_ISSUE_REGISTRY_ORIGINAL.csv  original audit findings; disposition in code/RESPONSE_TO_AUDIT.md
```

The audited original is not included. The original audit registry is `AUDIT_ISSUE_REGISTRY_ORIGINAL.csv`; the disposition map is `code/RESPONSE_TO_AUDIT.md`.

## The corrected study in one page

The revision fixes the four code-level failures found by the audit.

1. **Elliptic.** Every edge in the Elliptic transaction graph connects two nodes in the same time step. Under a two-step label delay, no neighbour label is matured. The old neighbour-label rates were identically zero. The revision records the zero coverage and tests a label-free structural block (degree, PageRank, clustering, k-core) with a degree-preserving, time-respecting rewiring. The result is a small, origin-concentrated structural effect, not a topology gain.
2. **Adaptation.** The old classifier-only and full-retrain heads were trained on labels matured at the end of the test window, including test-window labels. The revision uses a decision time `tau`, a frozen pipeline at `tau - 5`, an updated pipeline at `tau`, and the pending cohort `tau - 2 < t <= tau` as the test set. No test label enters any deployable training set.
3. **Bootstrap.** The old synthetic moving-block bootstrap collapsed duplicate block draws through `isin`. The revision resamples block row indices with replacement, so a block drawn twice contributes its rows twice.
4. **Synthetic compatibility.** The old encoder and head used label-derived account features. The revision removes them and standardizes the remaining features. The synthetic check is secondary; the Elliptic compatibility test is primary.

The corrected results are:

- Label-derived account fields add 0.0885 AP on the synthetic testbed; full-period aggregates add about zero.
- Synthetic graph statistics do not beat the tabular baseline. Graph-minus-history point estimates are between +0.0007 and -0.0024 AP; the 2023-Q3 interval excludes zero with the graph below history, and the later origins include zero. Degree adds nothing over history.
- Elliptic label-free structural features add 0.0156 AP on the mean, positive in 8 of 15 seed-origin cells and concentrated at one origin with an unstable baseline. A degree-preserving rewiring matches the observed graph.
- A dot-product graph autoencoder preserves edge reconstruction at 0.96 to 0.98 while a naive point-in-time refresh lowers AP from 0.551 to 0.201 and alert retention from 1.000 to 0.075. An orthogonal rotation reproduces the drift; Procrustes removes it.
- On the pending cohort, a classifier-head update beats frozen in 14 of 15 cells, by a mean of 0.110 AP, at zero encoder compute. Full retraining beats frozen in 10 of 15 cells but remains 0.049 AP below the head update on the mean. Encoder refresh modes are below frozen.

## Build the manuscript

```
cd manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The build needs `sn-jnl.cls`, `sn-basic.bst`, `refs.bib`, `tables/`, and `figures/`. The shipped `main.pdf` is 46 pages, 6 figures, 16 tables, 71 references, with no undefined references and no overfull boxes.

## Reproduce the experiments

```
cd code
bash run_all.sh
```

The scripts read the project data through `config.py`. Set `PIT_DATA_ROOT` to the folder containing `code_and_dataset/` and `analysis/impl/data/`. Raw data are not redistributed. See `code/data/README.md`.

The reference environment is macOS arm64, Python 3.13.11, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, LightGBM 4.7.0, PyTorch 2.16.0 (MPS), networkx 3.7, scipy 1.18.1, matplotlib 3.11.2.

## Verification

`code/verify_revision.py` runs 46 deterministic checks: dataset counts, the Elliptic coverage gate, the append-future gate, degree preservation, label timing, bootstrap multiplicity, metric consistency, and the main result predicates. All 46 pass. The output is `code/results/verification_summary.json`.

The original audit registry is `AUDIT_ISSUE_REGISTRY_ORIGINAL.csv`. `code/RESPONSE_TO_AUDIT.md` maps each audit issue to its revision status.

## Before submission

1. Add the corresponding-author email and ORCID.
2. Confirm the author name order.
3. Create the public repository and insert its URL and archive DOI in the Code Availability statement.
4. Verify the Elliptic, PaySim, and AMLworld licences against the official sources.
5. Decide whether to run the optional matured-degree PaySim sensitivity. The paper discloses the current single-seed total-degree run.
6. Have the human author read and approve every claim and citation.

No public URL has been invented. The local artifact is complete; the remote is the remaining external step.
