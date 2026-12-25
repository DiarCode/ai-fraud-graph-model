# Legacy scripts (provenance)

These are the audited scripts that generated the PaySim and AMLworld tables used in the paper:

- `exp1_paysim.py` produced `results/exp1_paysim_results.csv`, `exp1_paysim_bootstrap.csv`, and `exp1_paysim_coverage.csv`.
- `exp1_amlworld.py` produced `results/exp1_amlworld_results.csv`.

They use the original project-absolute paths and the original data layout. They are included so a reviewer can inspect how the published tables were generated. They are not the entry point for the corrected pipeline; run `run_all.sh` at the top level for the revision.

The append-future gate for the corrected synthetic pipeline is `../test_append_future_v2.py`, not the older `analysis/impl/test_append_future.py`.
