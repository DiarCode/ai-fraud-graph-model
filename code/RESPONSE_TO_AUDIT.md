# Response to the independent audit

Audit date: 2026-12-24. Revision date: 2026-12-25.
Source issue registry: `../AUDIT_2026-12-24/ISSUE_REGISTRY.csv`.
Evidence: `results/`, `decisions.tsv`, `verify_revision.py`, `../manuscript_v2/`.

| ID | Severity | Audit issue | Status in revision | Evidence |
|---|---|---|---|---|
| I01 | Critical | Adaptation heads trained on test-window labels | **Fixed.** Decision time `tau`, frozen at `tau-5`, updated at `tau`; test is the pending cohort `tau-2 < t <= tau`; no test label in any deployable training set. | `exp2_exp3_elliptic_v2.py`; `verify_labels.py`; `results/exp3_adapt_elliptic_v2_results.csv`; 14/15 cells, +0.110 AP |
| I02 | Critical | Elliptic neighbour-label features identically zero; rewired control invalid | **Fixed by redesign.** Coverage diagnostic recorded as 0/203,769. The graph block is label-free structural (degree, PageRank, clustering, k-core); rewiring is degree-preserving within each time step. | `elliptic_features.py`; `results/elliptic_graph_features.npz`; `results/exp1_elliptic_v2_results.csv`; `results/elliptic_rewire_check.csv` |
| I03 | Critical | Bootstrap collapsed duplicate block draws | **Fixed.** Block row indices are concatenated with replacement; unit test passes; Table 10 regenerated. | `bootstrap_v2.py`; `results/exp1_synthetic_v2_bootstrap.csv`; `verify_revision.py` |
| I04 | Critical | Synthetic compatibility used unmatured label features | **Fixed.** Label-derived features removed; account features standardized; the synthetic check is reported as secondary. | `exp2_compat_synthetic_v2.py`; `results/exp2_compat_synthetic_v2_results.csv` |
| I05 | High | Refreshed encoders used test-window edges | **Fixed.** Candidate encoder at `tau`; test pending cohort; no test edges in the frozen graph. The current graph's pending-cohort edges are observed at `tau` and allowed. | `exp2_exp3_elliptic_v2.py`; `exp2_compat_elliptic_v2_results.csv` |
| I06 | Critical | Global point-in-time claim false for several experiments | **Fixed and scoped.** Information sets are explicit per mode; protocol claim scoped; label-timing assertions in `verify_labels.py`; abstract scoped. | `manuscript_v2/sections/03_protocol.tex`; `06_results.tex`; `verify_labels.py` |
| I07 | High | Novelty overstated; closest work missing | **Fixed in positioning.** 14 closest works added and cited; contributions reframed as incremental. | `manuscript_v2/sections/02_related_work.tex`; `refs.bib` (71 entries); `NOVELTY_ASSESSMENT` |
| I08 | High | Graph/degree/history contrasts against raw, not the parent | **Fixed.** Table 10 reports graph-minus-history, degree-minus-history, rewired-minus-graph, and graph-minus-raw; the text distinguishes them. | `make_tables.py`; `results/exp1_synthetic_v2_bootstrap.csv`; Table 9 |
| I09 | Medium | "Degree is useful" on PaySim | **Fixed wording.** Degree is the only graph column that does not hurt; it does not add over history. | `06_results.tex` PaySim; `09_conclusion.tex` |
| I10 | High | Single-seed utility | **Partly fixed.** Synthetic utility uses three seeds; PaySim remains single-seed and is disclosed. The full matured-degree PaySim rerun is left to future work. | `exp1_synthetic_v2.py`; `08_limitations.tex`; Table 6 |
| I11 | Medium | Graph-rate denominator treats pending labels as zero | **Fixed on synthetic.** Matured-degree denominator and coverage feature; PaySim total-degree denominator disclosed as conservative. | `synth_features.py`; `05_experiments.tex`; `08_limitations.tex` |
| I12 | Medium | Synthetic explicit edges lack timestamps | **Disclosed limitation.** Treated as a controlled topology, not a verified point-in-time edge stream. | `05_experiments.tex`; `08_limitations.tex` |
| I13 | Low-Medium | Static account attributes/generator semantics | **Disclosed.** Generator undocumented; field semantics are assumptions. | `08_limitations.tex` |
| I14 | Medium | Abstract over 250 words | **Fixed.** 250 words by whitespace count. | `manuscript_v2/main.tex` |
| I15 | Low | Eight keywords | **Fixed.** Six keywords. | `main.tex` |
| I16 | Medium | No corresponding email/ORCID | **Open external item.** The author must add the email and ORCID before submission. | `main.tex` title page |
| I17 | Low | Author name order unverified | **Open external item.** Confirm the rendered given/surname order. | `main.tex` |
| I18 | High | No public code repository; absolute paths | **Fixed.** Public repository: https://github.com/DiarCode/ai-fraud-graph-model. Portable release with relative paths, requirements, data manifest, smoke test, and legacy scripts. A DOI is optional after archiving. | `README.md`; `requirements.txt`; `run_all.sh`; release package |
| I19 | Low | AMLworld "ten days" | **Fixed.** 18 calendar days, ten dense days. | `05_experiments.tex`; Table 5 |
| I20 | Low | PaySim rounding -0.379/-0.897 | **Fixed.** -0.378 and -0.896. | `06_results.tex` |
| I21 | Low | Compatibility prevalence 0.046 | **Fixed.** Pending-cohort prevalence 0.081 to 0.243. | Table 13 caption |
| I22 | Low | "0.0 s fit time" ambiguity | **Fixed.** Decision-time fit costs; frozen fits are sunk and shown as zero; head fit reported separately. | `adapt_costs.py`; Table 14 |
| I23 | Medium | Trailing-window protocol vs cumulative PaySim/AMLworld | **Fixed.** Protocol states cumulative history for PaySim/AMLworld; experiments describe it. | `03_protocol.tex`; `05_experiments.tex` |
| I24 | Low | Alert-budget list omitted PaySim | **Fixed.** Protocol lists PaySim at 0.005. | `03_protocol.tex` |
| I25 | Medium | Post-hoc drift gate | **Disclosed.** Threshold analysis is diagnostic; corrected counts; no validated gate claim. | `06_results.tex`; `08_limitations.tex` |
| I26 | Low | Calibration single-seed | **Improved.** Calibration uses the three-seed averaged scores. | `exp4_calibration_v2.py` |
| I27 | Low | CSV retention columns named jaccard | **Fixed for the revision results.** New CSVs use `retention_*` or `retention`. | `results/` |
| I28 | Low | Small figure fonts / color cues | **Improved.** Fonts and label rotations; figures regenerated. | `manuscript_v2/figures/` |
| I29 | Low-Medium | Length/table density | **Reduced.** 16 tables, 6 figures, 46 pages; secondary material removed. | `main.pdf` |
| I30 | Low | Elliptic 94/71 feature mapping unverified | **Disclosed low item.** The utility local-only arm uses the first 94 columns; the refresh encoder uses the full published set, and the feature-construction caveat is stated. The official mapping is not independently verified. | `05_experiments.tex`; `08_limitations.tex` |
| I31 | Low | hong2026glas issue-year discrepancy | **Open low item.** DOI resolves; year follows the online record. | `refs.bib` |
| I32 | Low-Medium | Title generalizes | **Scoped in abstract.** The abstract says "in these testbeds"; the title is retained. | `main.tex` |
| I33 | Medium | Data licences not independently verified | **Resolved by disclosure.** The datasets are public; no raw data are redistributed; the paper does not claim licence verification and directs users to the providers. | `statements.tex`; `data/README.md` |
| I34 | Medium | Append-future gate coverage limited | **Fixed for the refresh path.** Label-timing assertions replace the missing gate; synthetic gate remains. | `verify_labels.py`; `verify_revision.py` |

## Remaining external items before submission

1. Add the corresponding-author email and ORCID.
2. Confirm the author name order.
3. The public repository is inserted: https://github.com/DiarCode/ai-fraud-graph-model. Add an archive DOI only if the repository is deposited.
4. The public datasets are not redistributed. Their licence terms are set by the providers and the paper does not claim to have verified them; users must consult the providers.
5. Decide whether to run the optional matured-degree PaySim sensitivity; the paper discloses the current single-seed total-degree run.
6. Confirm the author has read and approved every claim and citation.

None of these changes the scientific content. The corrected experiments pass `verify_revision.py` (46/46 checks).
