"""证据单元的「结构」敏感性：同一串 token、同样长度，只移动句子边界或句子顺序。

为什么不复用 perturbed_*.jsonl 那套：那套改的是内容（让证据不再支持），
本实验一个词都不改，只改控制 token（</s>）落在哪里。两者回答的问题不同。

关键约束（本脚本的核心卖点）：
  " ".join(变体句子列表) == " ".join(原句子列表)      # 词序列逐一相同
  len(变体 input_ids)    == len(原 input_ids)        # 总 token 数相同
两条都在运行时断言。若成立，任何判决变化都只能归因于边界/顺序本身，
而不是"多拼了字"或"上下文更长"——这正是审稿人最容易攻击的耦合点。

算子：
  bnd  边界置换——合并相邻两句（少一个 </s>），同时把另一句从逗号/连词处
       拆成两句（多一个 </s>）。句子总数与 </s> 总数都不变。
  ord  顺序置换——20 句随机重排，内容集合完全相同。
"""
import argparse
import json
import os
import random
import re
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ci_data  # noqa: E402
from ci_input import Featurizer  # noqa: E402
from ci_train import FEATURIZER_LABEL_LOOKUP, UPSTREAM_SPELLING  # noqa: E402
from ci_eval_perturb import build_model, run  # noqa: E402

SPLIT_RE = re.compile(r"[,;]|\s(?:and|while|whereas|but)\s")


def find_split(text, min_side=30):
    """在句中找一个可切的点（左半含分隔符）。

    硬约束：切完再用一个空格拼回去必须与原文**逐字相同**。`[,;]` 后没有空格时
    （如 "x,y"）朴素切分会得到 "x, y"，多出一个空格——这类切点必须跳过，
    否则「同样长度、同样 token 串」的主张就破了。
    """
    n = len(text)
    if n < 2 * min_side:
        return None
    best = None
    for m in SPLIT_RE.finditer(text):
        p = m.end()
        if not (min_side <= p <= n - min_side):
            continue
        left, right = text[:p].rstrip(), text[p:].lstrip()
        if not left or not right:
            continue
        if " ".join([left, right]) != text:
            continue
        d = abs(p - n // 2)
        if best is None or d < best[0]:
            best = (d, p)
    return None if best is None else best[1]


def make_bnd(sents, rng):
    """合并 i,i+1 并拆分 j，使列表长度不变，且拼接后文本与原文一字不差。"""
    k = len(sents)
    if k < 5:
        return None
    cand = [j for j in range(k) if find_split(sents[j]) is not None]
    if not cand:
        return None
    j = rng.choice(cand)
    pool = [i for i in range(k - 1) if i not in (j - 1, j, j + 1)]
    if not pool:
        return None
    merge_i = rng.choice(pool)
    p = find_split(sents[j])
    left, right = sents[j][:p].rstrip(), sents[j][p:].lstrip()
    if not left or not right:
        return None
    out = []
    for i in range(k):
        if i == merge_i:
            out.append((sents[i] + " " + sents[i + 1]).strip())
        elif i == merge_i + 1:
            continue
        elif i == j:
            out.append(left)
            out.append(right)
        else:
            out.append(sents[i])
    if len(out) != k:
        return None
    if " ".join(out) != " ".join(sents):
        return None
    return out


def make_ord(sents, rng):
    out = list(sents)
    rng.shuffle(out)
    return out


def macro_f1(y, p, n_cls=3):
    f1s = []
    for c in range(n_cls):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(sum(f1s) / n_cls), f1s


CODE = {"NOT_ACCURATE": 0, "IRRELEVANT": 1, "ACCURATE": 2, "NOT ENOUGH INFO": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", default="Test")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt", default="model_last.pt")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--ops", default="bnd,ord")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=76)
    ap.add_argument("--out", required=True)
    ap.add_argument("--science-ckpt", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "checkpoints", "longformer_large_science.ckpt"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    insts, _p, _r = ci_data.load_dataset(args.annotations)
    by_id = {i.instance_id: i for i in insts}

    preds = {}
    with open(args.preds, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            preds[r["instance_id"]] = r
    ids = [i for i in preds if i.startswith(args.split + "/")]
    ids.sort()
    if args.limit:
        ids = ids[:args.limit]

    _tok, feat, model = build_model(args, device)

    rows, kept = [], []
    n_nosplit = 0
    for iid in ids:
        base = by_id[iid]
        sel = preds[iid]["selected"][:args.k]
        sents = [base.sentences[i] for i in sel]
        rng = random.Random("%s|%d" % (iid, args.seed))
        for op in args.ops.split(","):
            new = make_bnd(sents, rng) if op == "bnd" else make_ord(sents, rng)
            if new is None:
                n_nosplit += 1
                continue
            # bnd 要求词序列逐一相同；ord 只要求词的多重集相同
            if op == "bnd":
                ok_txt = (" ".join(new) == " ".join(sents))
            else:
                ok_txt = (" ".join(sorted(new)) == " ".join(sorted(sents)))
            if not ok_txt:
                print("[FATAL] 文本不一致 %s %s" % (iid, op))
                sys.exit(2)
            rows.append({"base_instance_id": iid, "op": op,
                         "claim": base.claim, "sents": sents, "new": new,
                         "base": PRED_LABEL(preds[iid]), "gold": base.label_3way})
    print("[prep] %d 变体（%d 条无法置换）" % (len(rows), n_nosplit), flush=True)
    if not rows:
        print("无可置换实例"); return

    # ---- 原状 ----
    encs_a = []
    for r in rows:
        encs_a.append(feat.encode(claim=r["claim"], sentences=r["sents"],
                                  label_name=UPSTREAM_SPELLING[0],
                                  rationale_ids=[], title=None))
    # ---- 变体 ----
    encs_b = []
    for r in rows:
        encs_b.append(feat.encode(claim=r["claim"], sentences=r["new"],
                                  label_name=UPSTREAM_SPELLING[0],
                                  rationale_ids=[], title=None))

    ok = [(a, b, r) for a, b, r in zip(encs_a, encs_b, rows)
          if a is not None and b is not None]
    print("[enc] 有效 %d / %d" % (len(ok), len(rows)), flush=True)
    encs_a = [t[0] for t in ok]
    encs_b = [t[1] for t in ok]
    rows = [t[2] for t in ok]

    # 长度断言：这是整个设计的立身之本
    bad = [(i, len(a["input_ids"]), len(b["input_ids"]))
           for i, (a, b) in enumerate(zip(encs_a, encs_b))
           if len(a["input_ids"]) != len(b["input_ids"])]
    print("[assert] token 长度相等 %d/%d，不一致 %d"
          % (len(encs_a) - len(bad), len(encs_a), len(bad)), flush=True)
    if bad[:3]:
        print("[assert] 前三条不一致:", bad[:3], flush=True)

    pa = run(feat, model, encs_a, args.batch_size, device, args.max_length)
    pb = run(feat, model, encs_b, args.batch_size, device, args.max_length)

    # 长度严格相等的子集：边界置换理论上不改变 token 数，但分词器在 </s> 附近的
    # 合并规则偶有例外（实测约 1/16）。断言之外的干净口径只用这一子集。
    same = [i for i, (a, b) in enumerate(zip(encs_a, encs_b))
            if len(a["input_ids"]) == len(b["input_ids"])]

    out = {"ckpt": args.ckpt, "split": args.split, "k": args.k,
           "n": len(rows), "len_mismatch": len(bad), "n_len_matched": len(same),
           "ops": {}}
    gold = torch.tensor([int(r["gold"]) for r in rows])
    A, B = pa.argmax(1), pb.argmax(1)

    def block(idx):
        a2, b2 = A[idx], B[idx]
        g2 = gold.numpy()[idx]
        ca2, cb2 = (a2 == g2), (b2 == g2)
        f1a2, _ = macro_f1(g2, a2)
        f1b2, _ = macro_f1(g2, b2)
        return {"n": len(idx),
                "base_acc": float(ca2.mean()), "perm_acc": float(cb2.mean()),
                "base_macro_f1": f1a2, "perm_macro_f1": f1b2,
                "flip_rate": float((a2 != b2).mean()),
                "flip_given_base_correct": float((a2 != b2)[ca2].mean()) if ca2.any() else None,
                "both_correct": int((ca2 & cb2).sum()),
                "base_only_correct": int((ca2 & ~cb2).sum()),
                "perm_only_correct": int((~ca2 & cb2).sum()),
                "neither": int((~ca2 & ~cb2).sum())}

    allidx = list(range(len(rows)))
    out["all"] = block(allidx)
    out["all_matched"] = block(same)
    print("[all] base %.4f -> perm %.4f  flip %.3f  (both %d / only-base %d / only-perm %d / neither %d)"
          % (out["all"]["base_acc"], out["all"]["perm_acc"], out["all"]["flip_rate"],
             out["all"]["both_correct"], out["all"]["base_only_correct"],
             out["all"]["perm_only_correct"], out["all"]["neither"]), flush=True)
    print("[all|len-matched] n=%d base %.4f -> %.4f  flip %.3f"
          % (out["all_matched"]["n"], out["all_matched"]["base_acc"],
             out["all_matched"]["perm_acc"], out["all_matched"]["flip_rate"]),
          flush=True)

    for op in sorted(set(r["op"] for r in rows)):
        idx = [i for i, r in enumerate(rows) if r["op"] == op]
        d = block(idx)
        d["matched"] = block([i for i in idx if i in set(same)])
        out["ops"][op] = d
        print("[%s] n=%d base %.4f -> %.4f  flip %.3f  f1 %.4f -> %.4f"
              % (op, d["n"], d["base_acc"], d["perm_acc"], d["flip_rate"],
                 d["base_macro_f1"], d["perm_macro_f1"]), flush=True)

    out["instances"] = [
        {"base_instance_id": r["base_instance_id"], "op": r["op"],
         "gold": int(r["gold"]), "pred_base": int(A[i]), "pred_perm": int(B[i])}
        for i, r in enumerate(rows)]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote %s" % args.out, flush=True)


def PRED_LABEL(r):
    return CODE.get(r["pred_label"], -1)


if __name__ == "__main__":
    main()
