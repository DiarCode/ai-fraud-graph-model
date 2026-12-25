# Data manifest

The revision reads four corpora. Raw data are not redistributed in this folder.

| Dataset | Expected path under `PIT_DATA_ROOT` | Expected count | Source | Licence note |
|---|---|---|---|---|
| Synthetic 1M | `code_and_dataset/dataset/transactions.csv` (+ `account_profiles.csv`, `network_edges.csv`) | 1,000,000 transactions; 17,143 frauds (1.7143%) | Project-provided simulator; generator undocumented | Treat as simulation; no real-world claim |
| Elliptic | `analysis/impl/data/elliptic/elliptic_processed.npz` and the raw CSVs | 203,769 nodes; 234,355 edges; 49 steps; 46,564 labelled; 4,545 illicit | Weber et al., KDD 2019 workshop; public mirror | Original distribution non-commercial; verify the mirror terms |
| AMLworld HI-Small | `analysis/impl/data/amlworld/HI-Small_Trans.csv` | 5,078,345 rows; 5,177 positives (0.1019%); 18 calendar days | Altman et al., NeurIPS 2023; public mirror | CDLA-Sharing-1.0 per IBM; verify |
| PaySim | `analysis/impl/data/paysim/paysim.csv` | 6,362,620 rows; 8,213 frauds (0.1291%); 743 steps | Lopez-Rojas et al., EMSS 2016; public mirror | CC BY-SA 4.0 per the original; verify |

Set `PIT_DATA_ROOT` to the folder that contains both `code_and_dataset/` and `analysis/impl/data/`. The default is the project root, one level above `revision/`.

## Checks after download

```
cd revision
uv run --with pandas --with numpy python3 - <<'PY'
import pandas as pd
print(len(pd.read_csv("code_and_dataset/dataset/transactions.csv")))
PY
```

The expected counts are also recorded in `results/dataset_checks.csv` from the audit. Do not redistribute the external corpora without checking the original licences.
