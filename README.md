# Graph Refresh Is Not the Lever

**Point-in-Time Utility and Decision Compatibility of Graph Adaptation for Fraud Detection**

Zhappasbai Parasat, School of Artificial Intelligence and Data Science, Astana IT University

This repository is the reproducible artifact for a point-in-time study of graph utility, decision compatibility, and head-first adaptation in financial fraud detection. It contains the corrected pipeline, every result table used in the manuscript, the six figures, and the deterministic verification checks.

**Paper:** [`manuscript/main.pdf`](manuscript/main.pdf)
**Repository:** https://github.com/DiarCode/ai-fraud-graph-model
**Status:** Corrected and verified. Prepared for journal submission. The corresponding-author email and ORCID will be added at submission.

---

## What the paper finds

The study separates event time from label availability, builds features from causal prefixes, and evaluates recent pending transactions whose labels arrive late.

| Result | Evidence |
|---|---|
| Label-derived account fields add **0.0885 AP** (8.9 points) on the synthetic testbed. Full-period aggregates add **-0.0002 AP**. | Table 8, `tables/tab_leakage.tex` |
| Synthetic graph statistics do not beat the tabular baseline. The graph-minus-history interval excludes zero at 2023-Q3 with the graph below history; the later origins include zero. Degree adds nothing. | Table 10, `results/exp1_synthetic_v2_bootstrap.csv` |
| Every Elliptic edge is same-step. Under a two-step delay no neighbour label is matured, so neighbour-label statistics are unavailable. A label-free structural block adds **0.0156 AP** on the mean, positive in 8 of 15 seed-origin cells and concentrated at one unstable origin. A degree-preserving rewiring matches the observed graph. | Table 11, `results/exp1_elliptic_v2_results.csv` |
| PaySim: history gains **0.492 AP** over raw in the pooled contrast; degree alone is within 0.003 AP of history and adds nothing; the full graph arm is 0.645 AP below history on the mean. | Table 12, `results/exp1_paysim_*.csv` |
| A dot-product graph autoencoder preserves edge reconstruction at **0.96 to 0.98** while a point-in-time refresh collapses AP from **0.551 to 0.201** and alert retention from **1.000 to 0.075**. Orthogonal rotation reproduces the drift; Procrustes removes it. | Tables 14 and 15, `results/exp2_compat_elliptic_v2_results.csv` |
| On the pending cohort, a classifier-head update beats frozen in **14 of 15** cells, by a mean of **0.110 AP**, at zero encoder compute. Full retraining beats frozen in 10 of 15 cells but remains **0.049 AP** below the head update on the mean. Encoder refresh modes are below frozen. | Table 15, `results/exp3_adapt_elliptic_v2_results.csv` |

The paper is an empirical and methodological study. It does not introduce a new graph architecture, a new point-in-time protocol, or a new compatibility theory. Its contributions are the pending-cohort interface test, the cross-testbed conditional utility map, the label-free Elliptic diagnostic, and the matched-information head-versus-encoder comparison.

---

## Repository structure

```
.
├── manuscript/
│   ├── main.pdf                 compiled manuscript, 46 pages
│   ├── main.tex                 master file
│   ├── sections/                ten section files
│   ├── tables/                  generated LaTeX table bodies
│   ├── figures/                 six PDF figures
│   └── refs.bib                 71 verified references
├── code/
│   ├── config.py                paths and protocol constants
│   ├── common.py                Elliptic loader, GAE, Procrustes, heads, metrics
│   ├── synth_features.py        corrected synthetic features
│   ├── elliptic_features.py     label-free Elliptic structural features
│   ├── test_append_future_v2.py append-future gate
│   ├── exp1_elliptic_v2.py      corrected Elliptic utility
│   ├── exp1_synthetic_v2.py     corrected synthetic utility
│   ├── exp2_leakage_v2.py       leakage decomposition
│   ├── bootstrap_v2.py          two-level seed-and-block bootstrap
│   ├── exp2_compat_synthetic_v2.py
│   ├── exp2_exp3_elliptic_v2.py point-in-time compatibility and adaptation
│   ├── exp4_calibration_v2.py   calibration and cost
│   ├── make_tables.py           generates every manuscript table
│   ├── make_figures.py          generates every manuscript figure
│   ├── verify_revision.py       46 deterministic checks
│   ├── results/                 result CSVs and verification summary; large score caches are regenerated
│   ├── legacy/                  original PaySim and AMLworld scripts
│   ├── data/                    data manifest and public sources
│   ├── decisions.tsv            decision trail
│   └── run_all.sh
├── CITATION.cff
├── LICENSE                      MIT for the code
└── AUDIT_ISSUE_REGISTRY_ORIGINAL.csv
```

`AUDIT_ISSUE_REGISTRY_ORIGINAL.csv` is the original independent audit. `code/RESPONSE_TO_AUDIT.md` maps every issue to its revision status.

---

## Quick start

### Requirements

Python 3.13 or newer. The reference environment is macOS arm64:

```
pandas 3.1.2
numpy 2.5.5
scikit-learn 1.10.0
lightgbm 4.7.0
torch 2.16.0 (MPS or CPU)
networkx 3.7
scipy 1.18.1
matplotlib 3.11.2
```

Install with `pip install -r code/requirements.txt` or run through `uv`.

### Data

Raw data are **not** included in this repository. The pipeline reads the public datasets from a local data root:

```
export PIT_DATA_ROOT=/path/to/data
```

The expected layout and public sources are in [`code/data/README.md`](code/data/README.md).

| Dataset | Role | Public source |
|---|---|---|
| Synthetic 1M | Controlled testbed and leakage audit | Project-provided simulation; not redistributed |
| Elliptic | Real Bitcoin AML graph | Original: https://www.elliptic.co/ ; mirror used: https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset |
| PaySim | Cold-start mobile-money stress test | https://www.kaggle.com/datasets/mtalaltariq/paysim-data |
| AMLworld HI-Small | AML pilot, inconclusive | Original: https://github.com/IBM/AML-Data ; mirror used: https://huggingface.co/datasets/OsamaMIT/IBM-AML-HI |

The author did not independently verify the licence terms of the public datasets and does not redistribute the raw data. Users must consult the original providers. The MIT licence in this repository covers the code only; it does not cover the datasets or the manuscript text.

### Reproduce

```
cd code
export PIT_DATA_ROOT=/path/to/data
bash run_all.sh
```

The full sequence takes roughly one to two hours on the reference machine. The synthetic utility and the two-level bootstrap dominate. The optional PaySim matured-degree sensitivity is commented out because it is not used in the paper.

A fast check after the result files exist:

```
cd code
uv run --with pandas --with numpy python3 verify_revision.py
```

### Verify

`verify_revision.py` runs **46 deterministic checks**: dataset counts, the append-future gate, Elliptic coverage, degree preservation, label timing, bootstrap multiplicity, metric consistency, and the main result predicates. All 46 pass. The output is `code/results/verification_summary.json`.

The append-future gate covers 333,723 rows and 20 event features, plus 35,016 graph nodes and four graph statistics, with maximum absolute difference zero.

---

## Manuscript

The compiled paper is [`manuscript/main.pdf`](manuscript/main.pdf). It has 46 pages, 6 figures, 16 tables, 71 references, a 250-word abstract, and 6 keywords. The build has no undefined references and no overfull boxes.

To rebuild:

```
cd manuscript
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Data and licensing

This project uses public research data. It does not redistribute raw data.

- **Elliptic** is the Bitcoin transaction graph of Weber et al. (KDD 2019 workshop). The local copy came from a public mirror. The original distribution terms were not independently verified.
- **PaySim** is the mobile-money simulator of Lopez-Rojas et al. (EMSS 2016). A public copy is available at the Kaggle link above. The local file has 6,362,620 rows, 8,213 frauds, and 743 steps. It is used in the main utility map with four origins, five arms, and 200 bootstrap resamples. The optional matured-degree sensitivity is a robustness check, not part of the reported claims.
- **AMLworld HI-Small** is the IBM synthetic AML corpus of Altman et al. (NeurIPS 2023). The original is available from the IBM AML-Data repository.
- **Synthetic 1M** is a project-provided simulator with an undocumented generator. It is treated as a simulation, not as real customer data, and is not redistributed.

No licence is claimed for the datasets. Users must comply with the terms set by the original providers. The repository contains code, configurations, derived splits, and result tables only.

---

## Citation

The citation metadata is in [`CITATION.cff`](CITATION.cff). If you use the code or results, cite the manuscript:

> Zhappasbai Parasat. *Graph Refresh Is Not the Lever: Point-in-Time Utility and Decision Compatibility of Graph Adaptation for Fraud Detection.* Manuscript prepared for submission, 2026.

A DOI can be added after the repository is archived.

---

## Licence

The code in this repository is released under the MIT License. See [`LICENSE`](LICENSE). The MIT License does not apply to the datasets or to the manuscript text and figures, which remain subject to their own terms and the journal's policy. The Springer Nature manuscript template files `sn-jnl.cls` and `sn-basic.bst` are third-party files and remain under the template's terms.

---

## Contact

Corresponding-author email and ORCID will be added at submission. For questions about the artifact, open an issue in this repository.

---

## Limitations

- The Elliptic refresh encoder uses the full published feature set. The paper states that this inherits the dataset's opaque feature-construction caveat; the refresh contrasts test the decision interface, not a point-in-time utility claim.
- The Elliptic utility test is label-free. It does not test neighbour-label propagation, because the same-step edgelist and the two-step delay leave no matured neighbour label.
- The PaySim main table uses one seed and the total-degree graph denominator. The paper discloses this and treats the no-gain conclusion as conservative. The optional matured-degree sensitivity is available but not part of the paper's claims.
- The synthetic compatibility check is near the account base rate; the Elliptic compatibility test is the primary demonstration.
- The pending cohort is recent, not a future cold-start set.
- The reliability gate is a post-hoc threshold analysis, not a validated controller.

---

## Acknowledgements

The author thanks the maintainers of the public datasets and the open-source software used in this study.
