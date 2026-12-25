# Revision verification report

**Date:** 2026-12-25
**Scope:** corrected experiments, result files, revised manuscript, and portable release.
**Method:** deterministic checks in `verify_revision.py`, independent recomputation, and a read-only verifier pass.

---

## 1. Environment

macOS 26.6.2 arm64, Python 3.13.11; pandas 3.1.2; numpy 2.5.5; scikit-learn 1.10.0; LightGBM 4.7.0; PyTorch 2.16.0 (MPS); networkx 3.7; scipy 1.18.1; matplotlib 3.11.2; TeX Live 2025, pdfTeX 1.40.27.

## 2. Deterministic checks

Command:

```
cd revision
uv run --with pandas --with numpy --with torch --with scikit-learn \
  --with lightgbm --with networkx --with scipy python3 verify_revision.py
```

Result: **46/46 checks passed**. Output: `results/verification_summary.json`.

| Group | Checks | Result |
|---|---|---|
| Dataset counts (synthetic, Elliptic, AMLworld, PaySim) | 8 | PASS |
| Append-future gate (333,723 rows x 20; 35,016 nodes; zero difference) | 1 | PASS |
| Elliptic coverage gate, degree preservation, structural variation | 3 | PASS |
| Elliptic utility rows/arms, mean gain, rewired closeness | 4 | PASS |
| Synthetic utility rows/seeds/arms, graph vs history, degree vs history | 5 | PASS |
| Leakage rows, label inflation, aggregate null | 3 | PASS |
| Bootstrap multiplicity unit, 15 aggregate rows, 200 reps, seed mean in range, CI order | 5 | PASS |
| Synthetic compatibility rows, orth recovery, edge AP | 3 | PASS |
| Adaptation label timing (five origins, zero overlaps, pending cohort true) | 1 | PASS |
| Compatibility/adaptation rows, naive collapse, warm best single, orth edge identity, Procrustes zero, classifier 14/15, full 10/15, encoder modes below frozen | 9 | PASS |
| Calibration rows | 1 | PASS |
| **Total** | **46** | **PASS** |

## 3. Key corrected results

- Leakage: clean AP 0.8631; label fields 0.9516 (Δ +0.0885); aggregates 0.8629 (Δ -0.0002); both 0.9567. Recall 0.287 to 0.288.
- Synthetic: B0 0.8660, B1 0.8639, B2 0.8628, B3 0.8620, B5 0.8643. Graph-minus-history point estimates between +0.0007 and -0.0024; the 2023-Q3 interval excludes zero with the graph below history, and the later origins include zero. Degree adds nothing. The two-level bootstrap resamples seeds and blocks, 200 replicates.
- Elliptic: coverage 0/203,769; structural B1 0.7449 vs B0 0.7292 (+0.0156), positive in 8/15 seed-origin cells; rewired B4 0.7410, B1-B4 +0.0039; no consistent topology gain.
- PaySim: history 0.9583 vs raw 0.6916 (pooled +0.492 [0.263,0.719]); graph 0.3133; degree 0.9568; degree adds nothing over history. Single seed and total-degree denominator disclosed.
- Compatibility: frozen 0.5509; naive 0.2015; warm 0.4577; naive+aligned 0.4267; warm+aligned 0.4702; retention 1.000/0.075/0.321/0.304/0.304; edge AP 0.976/0.971; orth drift 0.430; Procrustes 0.
- Adaptation: frozen 0.5509; classifier-only 0.6611 (+0.1103, 14/15 cells, range -0.022 to +0.203); full 0.6118 (+0.0609 vs frozen, 10/15, -0.0493 vs classifier); encoder modes below frozen; one negative classifier cell at origin 35 seed 0.

## 4. Manuscript build

```
cd manuscript_v2
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Result: 46 pages, 6 figures, 16 tables, 71 references, no undefined references, no overfull boxes. Abstract 250 words. Keywords 6. All 22 table/figure labels are referenced. The PDF is `manuscript_v2/main.pdf`; the release copy is `release/manuscript/main.pdf`.

## 5. Release

`release/` contains the manuscript source and PDF, the corrected code and result CSVs, the tables and figures, the decision trail, the audit issue registry, and the response map. It is a local git repository with a reviewable commit history. The public URL and archive DOI are not included because no remote is authenticated; the manuscript's Code Availability statement says they must be inserted before submission. No URL was invented.

## 6. Residual limitations

1. The Elliptic refresh encoder uses the full published feature set. The local-only arm is a utility sensitivity; the feature-construction caveat is stated in the limitations.
2. The PaySim main table is single-seed and uses the total-degree graph denominator. The no-gain conclusion is conservative; the matured-degree rerun is left to future work.
3. The synthetic compatibility check is near the account base rate; the Elliptic compatibility test is primary.
4. The pending cohort is recent, not a future cold-start set.
5. The author email/ORCID, name order, public repository URL/DOI, dataset licences, and JBD double-spacing remain external submission items.
6. The reliability gate is a post-hoc threshold analysis, not a validated controller.

## 7. Independent verifier

A read-only verifier checked the revision against the audit issue registry, with evidence from the code, CSVs, and PDF. It ran on the session model because the pstack configuration uses a single model for every role.

**First pass (2026-12-25).** PASS: the Elliptic label-free construction and zero coverage; adaptation label timing (14/15, +0.110; full 10/15, -0.049; negative cell reported); compatibility point-in-time design and the 0.551/0.201/0.075 claims; synthetic compatibility label-free and secondary; novelty/related work; abstract 250 words, 6 keywords, 6 figures, 15 tables at that time, 0 undefined references, 0 overfull boxes.

The first pass flagged four things. (i) The block bootstrap interval was computed on seed-averaged scores while the seed ranges were per-seed differences; one seed mean fell outside its own interval and 6/15 intervals contradicted the seed ranges. **Fixed:** the revision uses a two-level bootstrap that resamples seeds and 7-day blocks, 200 replicates, with the point estimate equal to the mean per-seed difference. (ii) The paper called the rewiring "statistically indistinguishable" while one interval excluded zero. **Fixed:** the text now says the rewiring is not consistently separated and reports the 2023-Q3 exception. (iii) I06 was partially open because of a global point-in-time sentence and no information-set table. **Fixed:** the protocol now scopes the claim and Table 2 lists the information set of every experiment. (iv) I18 was blocking because the release lacked the PaySim, AMLworld, and append-gate scripts and no code URL. **Partly fixed:** the release includes the PaySim and AMLworld legacy scripts, the corrected append gate, and a local git repository; a public URL and DOI remain external items. The first pass also noted the PaySim one-seed limitation; the paper discloses it.

**Second pass (2026-12-25).** PASS on the I06 scoping, the 0.201 alignment, the counts and build (46 pages, 6 figures, 16 tables, 71 references, 250-word abstract, 6 keywords, 0 undefined references, 0 overfull boxes, all 22 table/figure labels referenced), and the release contents. The two residual text defects were fixed before the final rebuild: the oracle is now excluded from the protocol sentence, and the 2024-Q1 per-origin point is 0.0042. The Table 10 caption now explains that a 95 percent interval for the mean need not cover an individual seed. The verifier's verdict is **READY FOR SUBMISSION** modulo the external metadata items: public repository URL and archive DOI, corresponding email and ORCID, author name order, and dataset licence verification.

## 8. Verdict

The corrected revision is scientifically supported by the verified experiments. The scientific issues that blocked the audited version are fixed or explicitly disclosed. The manuscript is **READY FOR SUBMISSION** modulo the external metadata, repository, and licence items listed in Section 6 and the release README. It is a Q2 empirical study; JBD Q1 remains a stretch because the contribution is incremental, not a new theory or method.
