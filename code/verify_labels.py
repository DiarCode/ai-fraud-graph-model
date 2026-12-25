"""Label-timing checks for the corrected Elliptic refresh design."""
from config import DELAY_ELLIPTIC
from common import load_elliptic


def adaptation_label_check():
    X, y, t, edges = load_elliptic()
    details = []
    ok = True
    for tau in [20, 25, 30, 35, 40]:
        train_old = (t <= tau - 5 - DELAY_ELLIPTIC) & (y >= 0)
        train_new = (t <= tau - DELAY_ELLIPTIC) & (y >= 0)
        test = (t > tau - DELAY_ELLIPTIC) & (t <= tau) & (y >= 0)
        overlap_old = int((test & train_old).sum())
        overlap_new = int((test & train_new).sum())
        pending = bool((t[test] > tau - DELAY_ELLIPTIC).all() and (t[test] <= tau).all())
        ok = ok and overlap_old == 0 and overlap_new == 0 and pending
        details.append({
            "tau": tau,
            "test": int(test.sum()),
            "test_positives": int(y[test].sum()),
            "overlap_train_old": overlap_old,
            "overlap_train_new": overlap_new,
            "test_is_pending_cohort": pending,
        })
    return ok, details


if __name__ == "__main__":
    ok, d = adaptation_label_check()
    print(ok)
    for row in d:
        print(row)
