"""Robustness of the negative result to the *form* of the blend.

A linear blend is one choice; if it fails only because it lets a weak term
outvote a strong one, a multiplicative or tie-break-only form might work. This
tests three alternatives from the same archived cache, Dev and Test separately.

Forms
  linear : (1-w)*rel + w*cov                (what the sweep used)
  mult   : rel * (1 + a*cov)                (constraint gates relevance)
  gate   : rel, but cov>0 breaks exact ties (constraint only as a tie-break)
  filt   : rank by rel among candidates with cov >= 0.999, else by rel
"""
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from ci_data import load_dataset  # noqa: E402

CACHE = BASE / "../../improve/score_cache_devtest.json"
ANN = BASE / "../Data/annotations.zip"


def rank(pool, rel, cov, k, mode, param):
    if not pool:
        return []
    if mode == "mult":
        b = [r * (1.0 + param * c) for r, c in zip(rel, cov)]
    elif mode == "gate":
        b = [(r, 1 if c > 0 else 0) for r, c in zip(rel, cov)]
        idx = sorted(range(len(pool)), key=lambda i: (-b[i][0], -b[i][1], pool[i]))
        return [pool[i] for i in idx][:k]
    elif mode == "filt":
        keep = [i for i in range(len(pool)) if cov[i] >= 0.999]
        idx = keep if keep else list(range(len(pool)))
        idx = sorted(idx, key=lambda i: (-rel[i], pool[i]))
        if len(idx) < k:
            rest = [i for i in range(len(pool)) if i not in set(idx)]
            idx = idx + sorted(rest, key=lambda i: (-rel[i], pool[i]))
        return [pool[i] for i in idx][:k]
    else:
        b = [(1.0 - param) * r + param * c for r, c in zip(rel, cov)]
    idx = sorted(range(len(pool)), key=lambda i: (-b[i], pool[i]))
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

    def ev(sel_sub, mode, param):
        out = {}
        for split in ("Dev", "Test"):
            sub = [r for r in rows if r[0] == split]
            s = 0.0
            for _sp, pool, rel, cov, gold in sub:
                sel = rank(pool, rel, cov, 20, mode, param)
                s += len(gold & set(sel)) / len(gold)
            out[split] = s / len(sub)
        return out

    print("%-22s %9s %9s %9s" % ("form", "Dev R@20", "Test R@20", "vs w=0"))
    base = ev(None, "linear", 0.0)
    print("%-22s %9.4f %9.4f %9s"
          % ("w=0 control", base["Dev"], base["Test"], "-"))
    for a in (0.05, 0.1, 0.2, 0.5, 1.0):
        r = ev(None, "mult", a)
        print("%-22s %9.4f %9.4f %+9.4f"
              % ("mult  a=%.2f" % a, r["Dev"], r["Test"], r["Test"] - base["Test"]))
    r = ev(None, "gate", None)
    print("%-22s %9.4f %9.4f %+9.4f"
          % ("gate (tie-break)", r["Dev"], r["Test"], r["Test"] - base["Test"]))
    r = ev(None, "filt", None)
    print("%-22s %9.4f %9.4f %+9.4f"
          % ("filt (cov full only)", r["Dev"], r["Test"], r["Test"] - base["Test"]))


if __name__ == "__main__":
    main()
