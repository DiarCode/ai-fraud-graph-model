# Data manifest

The revision reads four corpora. Raw data are **not** redistributed in this repository.

| Dataset | Expected path under `PIT_DATA_ROOT` | Expected count | Public source | Redistribution |
|---|---|---|---|---|
| Synthetic 1M | `code_and_dataset/dataset/transactions.csv` (+ `account_profiles.csv`, `network_edges.csv`) | 1,000,000 transactions; 17,143 frauds (1.7143%) | Project-provided simulator; generator undocumented | Not redistributed; treat as simulation |
| Elliptic | `analysis/impl/data/elliptic/elliptic_processed.npz` and the raw CSVs | 203,769 nodes; 234,355 edges; 49 steps; 46,564 labelled; 4,545 illicit | Original: https://www.elliptic.co/ ; mirror used: https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset | Not redistributed |
| AMLworld HI-Small | `analysis/impl/data/amlworld/HI-Small_Trans.csv` | 5,078,345 rows; 5,177 positives (0.1019%); 18 calendar days | Original: https://github.com/IBM/AML-Data ; mirror used: https://huggingface.co/datasets/OsamaMIT/IBM-AML-HI | Not redistributed |
| PaySim | `analysis/impl/data/paysim/paysim.csv` | 6,362,620 rows; 8,213 frauds (0.1291%); 743 steps | Public copy: https://www.kaggle.com/datasets/mtalaltariq/paysim-data | Not redistributed |

Set `PIT_DATA_ROOT` to the folder that contains both `code_and_dataset/` and `analysis/impl/data/`. The default is the project root, one level above `revision/`.

## Licence position

The authors did **not** independently verify the licence terms of Elliptic, PaySim, or AMLworld. The terms are set by the original providers. Users must consult the original providers and comply with their terms. No raw data are included in this repository or in the manuscript artifact. The MIT licence in this repository covers the code only.

## Checks after download

```
cd revision
uv run --with pandas --with numpy python3 - <<'PY'
import pandas as pd
print(len(pd.read_csv("code_and_dataset/dataset/transactions.csv")))
PY
```

The expected counts are also recorded in `results/dataset_checks.csv`. Do not redistribute the external corpora without permission from the providers.
