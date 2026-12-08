#!/usr/bin/env python
"""MPU-1 补充：MIL 式探针（逐句打分后取最大）。

为什么必须补这一步
------------------
`ci_probe.py` 里的 `max` 是在**特征空间**取最大：

    pred = argmax_c (W · max_j h_j)_c

而"信号存在于某一句"对应的读法是**在打分层**取最大：

    pred = argmax_c max_j (W · h_j)_c

两者不等价（max 与线性不可交换）。前者会被 20 句噪声的逐维极值淹没，
后者只看"分数最高的那一句"。若只测前者就断言"信息不在句状态里"，
会被审稿人一句话推翻。

本脚本实现后者，即标准的 multiple-instance learning 线性探针：
一个共享的逐句线性打分器 + 句间取最大。参数量与 cls 探针相同（1024×3），
唯一差别是"先打分再聚合"而不是"先聚合再打分"。

同时输出两个诊断量
------------------
* **逐句 oracle**：训练好的打分器在每条实例上，是否存在某一句自己的
  argmax 等于金标。这是"血统"上的 0.7532，用来判断 MIL 探针的低分是
  "信号不在"还是"逐句打分噪声太大"。
* **句间分歧率**：多句实例中，20 句的逐句 argmax 不全相同的比例。
  若分歧率极低，说明打分器对所有句子给出同一个答案，MIL 退化为常数。

用法
----
  python ci_probe_mil.py --train hidden_..._Train.npz --dev ... --test ... --out mil.json
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

NAMES = ["NOT_ACCURATE", "IRRELEVANT", "ACCURATE"]


def load(path):
    d = np.load(path, allow_pickle=True)
    return {
        "h": d["h"].astype(np.float32),
        "mask": d["mask"].astype(np.float32),
        "cls": d["cls"].astype(np.float32),
        "probs": d["probs"].astype(np.float32),
        "labels": d["labels"].astype(np.int64),
    }


def macro_f1(y, p, n_cls=3):
    f1s, recs = [], []
    for c in range(n_cls):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        recs.append(rec)
    return float(np.mean(f1s)), recs


def standardize(tr, dv, te):
    """按 (instance, sentence) 展平拟合均值方差，只用 Train。"""
    htr = tr["h"].reshape(-1, tr["h"].shape[2])
    mtr = tr["mask"].reshape(-1) > 0.5
    mu = htr[mtr].mean(0, keepdims=True)
    sd = htr[mtr].std(0, keepdims=True) + 1e-6
    for d in (tr, dv, te):
        d["h"] = (d["h"] - mu) / sd
    return mu, sd


class MIL(nn.Module):
    """逐句线性打分 + 句间聚合。pool ∈ {max, top3}。"""

    def __init__(self, d_in, pool="max", n_cls=3):
        super().__init__()
        self.w = nn.Linear(d_in, n_cls)
        self.pool = pool

    def scores(self, h):
        return self.w(h)                      # [B,K,C]

    def forward(self, h, mask):
        s = self.scores(h).masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        if self.pool == "max":
            return s.max(dim=1).values
        k = min(3, s.shape[1])
        return s.topk(k, dim=1).values.mean(dim=1)


def fit(tr, dv, wd, seed, pool, epochs=300, bs=64, lr=1e-3):
    torch.manual_seed(seed)
    net = MIL(tr["h"].shape[2], pool=pool)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    H = torch.from_numpy(tr["h"])
    M = torch.from_numpy(tr["mask"])
    Y = torch.from_numpy(tr["labels"])
    Hd = torch.from_numpy(dv["h"])
    Md = torch.from_numpy(dv["mask"])
    n = len(Y)
    best = (-1.0, None, -1)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(H[idx], M[idx]), Y[idx])
            loss.backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            net.eval()
            with torch.no_grad():
                pdv = net(Hd, Md).argmax(1).numpy()
            f1, _ = macro_f1(dv["labels"], pdv)
            if f1 > best[0]:
                best = (f1, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


def evaluate(net, d):
    with torch.no_grad():
        H = torch.from_numpy(d["h"])
        M = torch.from_numpy(d["mask"])
        s = net.scores(H)                                  # [N,K,C]
        s = s.masked_fill(M.unsqueeze(-1) < 0.5, -1e9)
        p = net(H, M).argmax(1).numpy()
        sent_pred = s.argmax(-1).numpy()                   # [N,K]
        valid = M.numpy() > 0.5
    y = d["labels"]
    f1, rec = macro_f1(y, p)
    # 逐句 oracle：某一句自己的 argmax 命中金标
    hit = (sent_pred == y[:, None]) & valid
    oracle = float(hit.any(axis=1).mean())
    # 句间分歧率：逐句 argmax 不全相同的实例比例
    agree = []
    for i in range(len(y)):
        vals = set(sent_pred[i][valid[i]].tolist())
        agree.append(len(vals) > 1)
    return {
        "acc": float((p == y).mean()),
        "macro_f1": f1,
        "per_class_recall": dict(zip(NAMES, rec)),
        "correct": int((p == y).sum()),
        "n": int(len(y)),
        "pred_counts": {NAMES[c]: int((p == c).sum()) for c in range(3)},
        "sentence_oracle": oracle,
        "sentence_disagreement_rate": float(np.mean(agree)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pools", default="max,top3")
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()

    tr, dv, te = load(args.train), load(args.dev), load(args.test)
    standardize(tr, dv, te)
    print("train=%d dev=%d test=%d D=%d K=%d"
          % (len(tr["labels"]), len(dv["labels"]), len(te["labels"]),
             tr["h"].shape[2], tr["h"].shape[1]), flush=True)

    ref = {}
    for name, d in (("dev", dv), ("test", te)):
        p = d["probs"].argmax(1)
        f1, rec = macro_f1(d["labels"], p)
        ref[name] = {"acc": float((p == d["labels"]).mean()), "macro_f1": f1,
                     "per_class_recall": dict(zip(NAMES, rec))}
    print("archived dev acc=%.4f test acc=%.4f"
          % (ref["dev"]["acc"], ref["test"]["acc"]), flush=True)

    R = {"archived": ref, "mil": {}}
    for pool in args.pools.split(","):
        best_wd, best_f1 = None, -1e9
        for wd in (1e-4, 1e-3, 1e-2, 1e-1):
            _, f1, _ = fit(tr, dv, wd, 0, pool, epochs=args.epochs)
            if f1 > best_f1:
                best_wd, best_f1 = wd, f1
        runs = []
        for s in [int(x) for x in args.seeds.split(",")]:
            net, f1dv, ep = fit(tr, dv, best_wd, s, pool, epochs=args.epochs)
            runs.append({"dev": evaluate(net, dv), "test": evaluate(net, te),
                         "best_epoch": ep})
        accs = [r["test"]["acc"] for r in runs]
        R["mil"][pool] = {
            "agg": {
                "wd": best_wd,
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_min": float(np.min(accs)),
                "test_acc_max": float(np.max(accs)),
                "test_macro_f1_mean": float(np.mean([r["test"]["macro_f1"] for r in runs])),
                "dev_acc_mean": float(np.mean([r["dev"]["acc"] for r in runs])),
                "sentence_oracle_mean": float(np.mean([r["test"]["sentence_oracle"] for r in runs])),
                "disagreement_mean": float(np.mean([r["test"]["sentence_disagreement_rate"] for r in runs])),
                "delta_vs_archived_test": float(np.mean(accs) - ref["test"]["acc"]),
            },
            "runs": runs,
        }
        a = R["mil"][pool]["agg"]
        print("  mil_%-5s wd=%-6g dev=%.4f test=%.4f [%.4f,%.4f] Δ=%+.4f "
              "sent_oracle=%.4f disagree=%.2f"
              % (pool, best_wd, a["dev_acc_mean"], a["test_acc_mean"],
                 a["test_acc_min"], a["test_acc_max"], a["delta_vs_archived_test"],
                 a["sentence_oracle_mean"], a["disagreement_mean"]), flush=True)

    best = max((v["agg"]["test_acc_mean"], k) for k, v in R["mil"].items())
    d = best[0] - ref["test"]["acc"]
    if d <= -0.03:
        v = ("逐句打分后取最大仍低于归档（最佳 %s 为 %.4f，Δ=%+.4f）。"
             "句状态里没有可线性抽取的标签信息，P1 作废。" % (best[1], best[0], d))
    elif d < 0.01:
        v = ("MIL 探针与归档持平（最佳 %s，Δ=%+.4f），换读出位置不构成改进。"
             % (best[1], d))
    else:
        v = ("逐句打分后取最大超过归档（最佳 %s，Δ=%+.4f），"
             "CLS 单点读出确为瓶颈。" % (best[1], d))
    R["verdict"] = {"best_pool": best[1], "best_acc": best[0],
                    "baseline_test_acc": ref["test"]["acc"], "delta": d, "text": v}
    R["elapsed_s"] = round(time.time() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("\n判定：" + v, flush=True)
    print("wrote %s (%.1fs)" % (args.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
