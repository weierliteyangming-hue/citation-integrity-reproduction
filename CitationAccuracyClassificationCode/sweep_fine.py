"""Fine weight grid, computed entirely from the archived score cache (no GPU).

The server sweep only tested w >= 0.15. Diagnostic [2] showed the constraint
signal is weakly positive for gold sentences, so a gentler blend may help where
an aggressive one cannot. This sweeps down to w = 0.01 and reports Dev and Test
separately: the protocol is choose-on-Dev, report-on-Test, so a weight only
counts if a Dev gain transfers.

Also fixes a mislabelled header in analyze_improve.py (it printed "test split"
while computing over all cached instances).
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from ci_data import load_dataset  # noqa: E402

CACHE = BASE / "../../improve/score_cache_devtest.json"
ANN = BASE / "../Data/annotations.zip"
WEIGHTS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]


def order(pool, rel, cov, weight, k):
    if not pool:
        return []
    if weight == 0.0:
        blended = list(rel)
    else:
        blended = [(1.0 - weight) * r + weight * c for r, c in zip(rel, cov)]
    idx = sorted(range(len(pool)), key=lambda i: (-blended[i], pool[i]))
    return [pool[i] for i in idx][:k]


def main():
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    inst_by_id = {i.instance_id: i for i in load_dataset(str(ANN))[0]}

    rows = []
    for iid, (pool, rel, cov) in cache.items():
        inst = inst_by_id.get(iid)
        if inst is None:
            continue
        gold = set(inst.evidence_sent_idx)
        if gold:
            rows.append((inst.split, pool, rel, cov, gold))

    print("instances with gold: %d\n" % len(rows))
    print("%-7s %26s | %26s" % ("", "Dev", "Test"))
    print("%-7s %6s %6s %6s %6s | %6s %6s %6s %6s"
          % ("w", "R@5", "R@10", "R@20", "MRR", "R@5", "R@10", "R@20", "MRR"))
    dev_best = (None, -1.0)
    for w in WEIGHTS:
        cells = []
        for split in ("Dev", "Test"):
            sub = [r for r in rows if r[0] == split]
            acc = {5: 0.0, 10: 0.0, 20: 0.0}
            mrr = 0.0
            for _s, pool, rel, cov, gold in sub:
                sel = order(pool, rel, cov, w, 20)
                for k in (5, 10, 20):
                    acc[k] += len(gold & set(sel[:k])) / len(gold)
                rank = next((j + 1 for j, s in enumerate(sel) if s in gold), None)
                mrr += (1.0 / rank) if rank else 0.0
            n = len(sub)
            cells.append((acc[5] / n, acc[10] / n, acc[20] / n, mrr / n))
        print("%-7s %6.4f %6.4f %6.4f %6.4f | %6.4f %6.4f %6.4f %6.4f"
              % ((w,) + cells[0] + cells[1]))
        if cells[0][2] > dev_best[1]:
            dev_best = (w, cells[0][2])

    w = dev_best[0]
    sub = [r for r in rows if r[0] == "Test"]
    base = {5: 0.0, 10: 0.0, 20: 0.0}
    best = {5: 0.0, 10: 0.0, 20: 0.0}
    for _s, pool, rel, cov, gold in sub:
        s0 = order(pool, rel, cov, 0.0, 20)
        s1 = order(pool, rel, cov, w, 20)
        for k in (5, 10, 20):
            base[k] += len(gold & set(s0[:k])) / len(gold)
            best[k] += len(gold & set(s1[:k])) / len(gold)
    n = len(sub)
    print("\nDev-selected w = %s" % w)
    print("Test R@20: w=0 -> %.4f, at selected w -> %.4f (%+.4f)"
          % (base[20] / n, best[20] / n, (best[20] - base[20]) / n))
    print("Test R@10: w=0 -> %.4f, at selected w -> %.4f (%+.4f)"
          % (base[10] / n, best[10] / n, (best[10] - base[10]) / n))


if __name__ == "__main__":
    main()
