"""Decision-time fit costs for the adaptation modes.

The raw exp3 CSV records the fit time of the encoder that produced each
embedding, including the frozen encoder trained at tau-5.  For the adaptation
decision, a frozen encoder or head is a sunk cost.  This script writes a
separate CSV with the fit time incurred at tau: encoder refits for
naive/warm/full/oracle, and head fits for classifier-only/full/oracle.
"""
import pandas as pd

from config import RESULTS

ENC_MODES = {"naive", "warm", "full", "oracle"}
HEAD_MODES = {"classifier_only", "full", "oracle"}


def main():
    d = pd.read_csv(RESULTS / "exp3_adapt_elliptic_v2_results.csv")
    d["encoder_fit_decision_s"] = d.apply(
        lambda r: r.encoder_fit_s if r["mode"] in ENC_MODES else 0.0, axis=1
    )
    d["head_fit_decision_s"] = d.apply(
        lambda r: r.head_fit_s if r["mode"] in HEAD_MODES else 0.0, axis=1
    )
    d.to_csv(RESULTS / "exp3_adapt_elliptic_v2_costs.csv", index=False)
    print(d.groupby("mode")[["encoder_fit_decision_s", "head_fit_decision_s"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
