#!/usr/bin/env python
"""A 方向第一阶段：证据侧结构化核验的逐句概率导出。

对每条实例导出两组量，都不改模型、不重训，只改推理时喂进去的句子集合：

  per_sent  把 top-k 候选句逐句单独喂给模型（claim + 1 句），得到
            p(标签 | claim, 单独这一句)。这是 SciLens 式"原子级蕴含再聚合"
            在本流水线上的落地形式，也是 MedSNIP 所谓 clause-grouped snippet
            的最小单元。
  sweep     喂 top-k 的前 1/2/5/10/k 句，得到上下文削减的剂量-反应曲线。
            它与 per_sent 一起回答同一个问题：判别头到底用了多少候选句信息。

编译期不变量
------------
* 所有变体都是 `Instance.remap_for_retrieval` 出来的副本，句子文本逐字来自
  原文，不做任何改写——这一点是相对于 DI-CC (2608.10627) 的自觉约束：
  生成式分解器会把自己的参数化信念写进"分解结果"，自一致性检测不到。
* 变体靠改写 instance_id 区分（`<id>::s<j>` / `<id>::k<m>`），因为
  `CitationDataset` 的 retrieval 字典按 instance_id 索引，同一条实例的多个
  变体不能共用一个键。

用法
----
  python ci_struct.py --run baseline_topk20 --split Dev \
      --preds ../runs/baseline_topk20/preds_dev_ep4.jsonl \
      --out struct_dev.json
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

import ci_data
from ci_input import Featurizer
from ci_model import MultiVerSModel, build_tokenizer
from ci_train import CitationDataset, FEATURIZER_LABEL_LOOKUP, make_collate
import ci_split

KS = (1, 2, 5, 10)


def load_preds(path, k):
    """读归档预测，取检索序与全候选下的标签概率。"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["instance_id"]] = {
                "selected": list(r["selected"])[:k],
                "full_probs": list(r["label_probs"]),
                "gold_label": r["gold_label"],
                "pred_label": r["pred_label"],
            }
    return out


def build_variants(instances, preds, k, ks, limit=None, claim_atoms=False, atoms_only=False):
    """为每条实例构造变体。

    per_sent : 一句证据 + 完整 citance
    sweep    : 前 m 句证据 + 完整 citance
    atom     : 完整 k 句证据 + 单个断言原子（citance 切分后的 clause group）
    """
    views, meta = [], []
    atoms_map = {}
    used = 0
    for inst in instances:
        rec = preds.get(inst.instance_id)
        if rec is None:
            continue
        sel = rec["selected"]
        if not sel:
            continue
        if limit is not None and used >= limit:
            break
        used += 1
        # per_sent：一句一组
        for j, sidx in enumerate(sel if not atoms_only else []):
            v = inst.remap_for_retrieval([sidx])
            views.append(dataclasses.replace(v, instance_id="%s::s%d" % (inst.instance_id, j)))
            meta.append({"base": inst.instance_id, "kind": "sent", "param": j})
        # atom：断言侧分解，证据保持整组
        if claim_atoms:
            spans = ci_split.split_spans(inst.claim)
            texts = [inst.claim[a:b] for a, b in spans]
            atoms_map[inst.instance_id] = texts
            v0 = inst.remap_for_retrieval(sel)
            for j, txt in enumerate(texts):
                views.append(dataclasses.replace(
                    v0, claim=txt, instance_id="%s::a%d" % (inst.instance_id, j)))
                meta.append({"base": inst.instance_id, "kind": "atom", "param": j})
        # sweep：前缀 m 句
        for m in (ks if not atoms_only else ()):
            if m > len(sel):
                continue
            v = inst.remap_for_retrieval(sel[:m])
            views.append(dataclasses.replace(v, instance_id="%s::k%d" % (inst.instance_id, m)))
            meta.append({"base": inst.instance_id, "kind": "sweep", "param": m})
        # 全 k 句：与归档预测对照，用于自检
        v = inst.remap_for_retrieval(sel)
        if not atoms_only:
            views.append(dataclasses.replace(v, instance_id="%s::k%d" % (inst.instance_id, len(sel))))
        meta.append({"base": inst.instance_id, "kind": "sweep", "param": len(sel)})
    return views, meta, used, atoms_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="Dev", choices=["Dev", "Test"])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--run-dir", required=True, help="directory holding the checkpoint")
    ap.add_argument("--ckpt", default="model_best.pt", help="model_best.pt | model_last.pt")
    ap.add_argument("--annotations", default="../Data/annotations.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--claim-atoms", action="store_true",
                    help="额外导出断言侧分解：citance 切子句组后逐个核验")
    ap.add_argument("--atoms-only", action="store_true",
                    help="只跑断言侧，跳过 per_sent 与 sweep（用于补齐已有导出）")
    args = ap.parse_args()

    t0 = time.time()
    instances, _, _ = ci_data.load_dataset(args.annotations)
    instances = [i for i in instances if i.split == args.split]
    print("instances[%s] = %d" % (args.split, len(instances)), flush=True)

    preds = load_preds(args.preds, args.k)
    print("preds = %d" % len(preds), flush=True)

    views, meta, n_used, atoms_map = build_variants(
        instances, preds, args.k, KS, args.limit, args.claim_atoms, args.atoms_only)
    print("variants = %d over %d instances" % (len(views), n_used), flush=True)

    retrieval = {v.instance_id: list(range(len(v.sentences))) for v in views}

    tokenizer = build_tokenizer("allenai/longformer-large-4096")
    featurizer = Featurizer(tokenizer, FEATURIZER_LABEL_LOOKUP, max_length=4096)
    ds = CitationDataset(views, featurizer, retrieval_mode="topk", retrieval=retrieval)
    print("dataset = %d (dropped %d)" % (len(ds), ds.n_dropped), flush=True)

    collate = make_collate(tokenizer.pad_token_id, False, None)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate
    )

    model = MultiVerSModel(
        label_weight=1.0,
        rationale_weight=0.0,
        num_labels=3,
        lr=1e-5,
        label_threshold=None,
        rationale_threshold=0.5,
        encoder_name="longformer-large-science",
        longformer_science_ckpt="checkpoints/longformer_large_science.ckpt",
        starting_checkpoint=None,
        max_length=4096,
    )
    ckpt = torch.load(Path(args.run_dir) / args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(args.device).eval()
    print("model loaded from %s" % args.ckpt, flush=True)

    out = {}
    for inst in instances:
        if args.limit is not None and inst.instance_id not in {m["base"] for m in meta}:
            continue
        rec = preds.get(inst.instance_id)
        if rec is None:
            continue
        out[inst.instance_id] = {
            "gold_label": rec["gold_label"],
            "pred_label": rec["pred_label"],
            "full_probs": rec["full_probs"],
            "selected": rec["selected"],
            "per_sent": [],
            "sweep": {},
            "atoms": [],
            "atom_probs": [],
        }

    for iid, texts in atoms_map.items():
        if iid in out:
            out[iid]["atoms"] = texts

    off = 0
    with torch.no_grad():
        for bi, batch in enumerate(dl):
            B = batch["input_ids"].shape[0]
            items = [ds[off + b] for b in range(B)]
            off += B
            toked = {
                key: batch[key].to(args.device)
                for key in ("input_ids", "attention_mask", "global_attention_mask")
            }
            res = model(
                toked,
                batch["abstract_sent_idx"].to(args.device),
                rationale_sents=batch["rationale_sets"].to(args.device),
                claim_sent_idx=batch["claim_sent_idx"].to(args.device),
            )
            lps = res["label_probs"].cpu().tolist()
            for b, it in enumerate(items):
                vid = it["orig"].instance_id
                base, _, tag = vid.partition("::")
                item_out = out.get(base)
                if item_out is None:
                    continue
                if tag.startswith("s"):
                    item_out["per_sent"].append(lps[b])
                elif tag.startswith("a"):
                    item_out["atom_probs"].append(lps[b])
                else:
                    item_out["sweep"][tag[1:]] = lps[b]
            if bi % 50 == 0:
                print("  batch %d / %d  (%.1fs)" % (bi, len(dl), time.time() - t0), flush=True)

    # per_sent 按 j 排序（dataset 顺序已经保证，但显式落一下）
    for rec in out.values():
        rec["sweep"] = {k: v for k, v in sorted(rec["sweep"].items(), key=lambda kv: int(kv[0]))}

    payload = {
        "run": args.run,
        "split": args.split,
        "k": args.k,
        "n_instances": len(out),
        "n_variants": len(views),
        "dropped": ds.dropped_ids[:20],
        "elapsed_s": round(time.time() - t0, 1),
        "instances": out,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("wrote %s  (%d instances, %.1fs)" % (args.out, len(out), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
