"""Guard tests for ci_improve._order, runnable on CPU with no model or data.

The one that matters: the improvement is measured against w=0.0, which claims
to reproduce the archived MonoT5 ordering exactly. If that equivalence is
broken the whole comparison is void, so it is pinned here rather than trusted.

Run: python test_order.py
"""
import sys

from ci_improve import _order, normalize_scores

FAILURES = []


def check(name, cond, detail=""):
    if not cond:
        FAILURES.append(name)
    print("  [%s] %s%s" % ("OK" if cond else "FAIL", name, ("  (%s)" % detail) if detail else ""))


def baseline_order(pool, raw, k=None):
    """What ci_retrieve.Retriever.retrieve does with the same pool and scores.

    order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i]))
    """
    order = sorted(range(len(pool)), key=lambda i: (-raw[i], pool[i]))
    ranked = [pool[i] for i in order]
    return ranked[:k] if k is not None else ranked


def main():
    pool = [17, 3, 42, 8, 91, 25]
    raw = [0.4, -1.2, 2.5, 0.4, -3.0, 1.1]

    print("1. w=0.0 must equal the retrieval module's ordering exactly")
    rel = normalize_scores(raw)
    got = _order(pool, rel, [0.0] * len(pool), 0.0, len(pool))
    want = baseline_order(pool, raw)
    check("matches with negatives and a tie", got == want, "%s vs %s" % (got, want))

    print("2. ties break by sentence index, not by position in the pool")
    pool2 = [50, 10]
    raw2 = [1.0, 1.0]
    got2 = _order(pool2, normalize_scores(raw2), [0.0, 0.0], 0.0, 2)
    check("index order on equal scores", got2 == [10, 50], str(got2))

    print("3. k truncates, and a short pool returns only what exists")
    check("k=3", len(_order(pool, rel, [0.0] * len(pool), 0.0, 3)) == 3)
    check("empty pool", _order([], [], [], 0.0, 5) == [])

    print("4. degenerate range: all scores equal collapses to all-ones, so the")
    print("   order is the original pool order (no noise amplification)")
    flat = normalize_scores([2.0, 2.0, 2.0])
    check("normalize collapse", flat == [1.0, 1.0, 1.0], str(flat))
    got4 = _order([9, 4, 7], flat, [0.0, 0.0, 0.0], 0.0, 3)
    check("w=0.0 on flat scores uses pool order", got4 == [4, 7, 9], str(got4))

    print("5. w>0 actually uses the constraint term")
    pool5 = [0, 1]
    rel5 = [1.0, 0.0]      # sentence 0 far more relevant
    cov5 = [0.0, 1.0]      # sentence 1 satisfies every constraint
    check("w=0.0 picks relevant", _order(pool5, rel5, cov5, 0.0, 1) == [0])
    check("w=1.0 picks constrained", _order(pool5, rel5, cov5, 1.0, 1) == [1])
    check("w=0.5 blends", _order(pool5, rel5, cov5, 0.5, 1) == [0],
          str(_order(pool5, rel5, cov5, 0.5, 1)))

    print("6. normalisation is monotone, so no score is turned into a tie")
    raw6 = [-5.0, -4.9, 0.0, 3.3, 99.0]
    rel6 = normalize_scores(raw6)
    check("strictly increasing preserved",
          all(rel6[i] < rel6[i + 1] for i in range(len(rel6) - 1)), str(rel6))
    check("range is [0,1]", min(rel6) == 0.0 and max(rel6) == 1.0)

    if FAILURES:
        print("\n%d CHECK(S) FAILED: %s" % (len(FAILURES), FAILURES))
        return 1
    print("\nALL ORDER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
