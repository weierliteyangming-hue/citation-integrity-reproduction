"""Diagnose why the constraint-aware rerank (ci_improve) does not help.

Reads the cached scores from the server sweep and asks the questions that
separate the two explanations:

  (a) the constraint signal carries no information about which sentence is
      evidential  -> then blending it can only add noise;
  (b) the signal is informative but the gold sentence is not in the pool, or
      already ranked top-20 -> then reranking has no room to act.

Everything is computed from the archived cache plus the annotations; nothing is
re-scored here, and no number is hand-entered.
"""
import json
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from ci_data import load_dataset  # noqa: E402

CACHE = BASE / "../../improve/score_cache_devtest.json"
ANN = BASE / "../Data/annotations.zip"
K = 20


def order(pool, rel, cov, weight, k):
    """Faithful copy of ci_improve._order (imported semantics, re-stated here so
    this diagnostic cannot silently diverge from the module under test)."""
    if not pool:
        return []
    if weight == 0.0:
        blended = list(rel)
    else:
        blended = [(1.0 - weight) * r + weight * c for r, c in zip(rel, cov)]
    idx = sorted(range(len(pool)), key=lambda i: (-blended[i], pool[i]))
    return [pool[i] for i in idx][:k]


def hit_frac(gold, sel):
    if not gold:
        return None
    return len(gold & set(sel)) / len(gold)


def main():
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    instances = load_dataset(str(ANN))[0]
    inst_by_id = {i.instance_id: i for i in instances}

    rows = []
    for iid, (pool, rel, cov) in cache.items():
        inst = inst_by_id.get(iid)
        if inst is None:
            continue
        gold = set(inst.evidence_sent_idx)
        rows.append((iid, inst.split, pool, rel, cov, gold))

    total = len(rows)
    with_gold = [r for r in rows if r[5]]
    print("cached instances: %d   with gold evidence: %d" % (total, len(with_gold)))

    # --- 1. does the extractor fire at all? -------------------------------
    fires = [r for r in with_gold if any(c > 0 for c in r[4])]
    print("\n[1] constraint extractor scope")
    print("    instances where any candidate has cov>0: %d / %d = %.1f%%"
          % (len(fires), len(with_gold), 100.0 * len(fires) / len(with_gold)))

    # --- 2. is cov higher for gold than non-gold inside the same pool? ----
    diffs, gold_means, other_means = [], [], []
    for iid, split, pool, rel, cov, gold in with_gold:
        in_pool = [i for i in gold if i in pool]
        if not in_pool:
            continue
        gc = [cov[pool.index(i)] for i in in_pool]
        oc = [cov[j] for j, s in enumerate(pool) if s not in gold]
        if not oc:
            continue
        gm, om = statistics.mean(gc), statistics.mean(oc)
        gold_means.append(gm)
        other_means.append(om)
        diffs.append(gm - om)
    print("\n[2] mean constraint coverage, gold vs non-gold in the same pool")
    print("    instances compared: %d" % len(diffs))
    if diffs:
        print("    gold  mean cov: %.4f" % statistics.mean(gold_means))
        print("    other mean cov: %.4f" % statistics.mean(other_means))
        print("    mean difference (gold - other): %+.4f" % statistics.mean(diffs))
        print("    median difference:             %+.4f" % statistics.median(diffs))
        pos = sum(1 for d in diffs if d > 1e-9)
        neg = sum(1 for d in diffs if d < -1e-9)
        print("    gold higher: %d   gold lower: %d   tied: %d"
              % (pos, neg, len(diffs) - pos - neg))

    # --- 3. headroom: gold in pool but outside top-20 at w=0 --------------
    recoverable = [r for r in with_gold if r[5] & set(r[2])
                   and not (r[5] & set(order(r[2], r[3], r[4], 0.0, K)))]
    print("\n[3] headroom for any reranker")
    print("    gold in pool but not in top-20 at w=0: %d / %d = %.1f%%"
          % (len(recoverable), len(with_gold),
             100.0 * len(recoverable) / len(with_gold)))
    fire_rec = [r for r in recoverable if any(c > 0 for c in r[4])]
    print("    of those, extractor fired (method even had a chance): %d" % len(fire_rec))

    # --- 4. what each weight actually does --------------------------------
    print("\n[4] effect of w on this front (test split, %d instances)" % K)
    print("    %-6s %10s %10s %10s %10s" % ("w", "helped", "hurt", "net", "R@20"))
    for w in (0.0, 0.15, 0.3, 0.5, 0.7):
        helped = hurt = 0
        num = den = 0
        for iid, split, pool, rel, cov, gold in with_gold:
            base = set(order(pool, rel, cov, 0.0, K))
            now = set(order(pool, rel, cov, w, K))
            hb, hn = hit_frac(gold, base) or 0.0, hit_frac(gold, now) or 0.0
            if hn > hb + 1e-12:
                helped += 1
            elif hn < hb - 1e-12:
                hurt += 1
            num += hn
            den += 1
        print("    %-6s %10d %10d %10d %10.4f"
              % (w, helped, hurt, helped - hurt, num / den))

    # --- 5. is the blend even changing the order? -------------------------
    changed = 0
    for iid, split, pool, rel, cov, gold in with_gold:
        if order(pool, rel, cov, 0.0, K) != order(pool, rel, cov, 0.15, K):
            changed += 1
    print("\n[5] w=0.15 reorders the top-20 of %d / %d = %.1f%% of instances"
          % (changed, len(with_gold), 100.0 * changed / len(with_gold)))


if __name__ == "__main__":
    main()
