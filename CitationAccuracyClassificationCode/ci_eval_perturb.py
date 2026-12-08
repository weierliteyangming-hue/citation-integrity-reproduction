"""评估模型在扰动配对上的判决——MPU-4 的核心测量。

对每条扰动样本跑两次前向：
  (a) 扰动后的证据句   —— 金标应为 NOT_ACCURATE
  (b) 同一实例的原始证据句 —— 金标是 ACCURATE（对照，确认模型原本判对）

报告：
  * 原始侧判 ACCURATE 的比例（确认对照有效）
  * 扰动侧判 NOT_ACCURATE 的比例（翻转率）——这就是 P4 已有的余量
  * 按算子分组的翻转率
  * 原始侧正确但在扰动侧仍判 ACCURATE 的比例（真正的 hard negative）

翻转率高 ⇒ 模型已能做，P4 无空间；翻转率低 ⇒ 负例难，P4 有空间。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import ci_data  # noqa: E402
from ci_input import Featurizer  # noqa: E402
from ci_model import MultiVerSModel, build_tokenizer  # noqa: E402
from ci_train import (FEATURIZER_LABEL_LOOKUP, UPSTREAM_SPELLING,  # noqa: E402
                      make_collate)

CODE = {"NOT_ACCURATE": 0, "IRRELEVANT": 1, "ACCURATE": 2}
NAMES = ["NOT_ACCURATE", "IRRELEVANT", "ACCURATE"]


def build_model(args, device):
    tok = build_tokenizer("allenai/longformer-large-4096")
    feat = Featurizer(tok, FEATURIZER_LABEL_LOOKUP, max_length=args.max_length)
    model = MultiVerSModel(
        label_weight=1.0, rationale_weight=0.0, num_labels=3, lr=1e-5,
        label_threshold=None, rationale_threshold=0.5,
        encoder_name="longformer-large-science",
        longformer_science_ckpt=args.science_ckpt,
        starting_checkpoint=None, max_length=args.max_length)
    sd = torch.load(os.path.join(args.run_dir, args.ckpt), map_location="cpu",
                    weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    print("[model] loaded %s from %s" % (args.ckpt, args.run_dir), flush=True)
    return tok, feat, model


def encode_all(feat, rows, which):
    """which = 'perturbed' | 'original'。返回可 collate 的 enc 列表与保留标记。"""
    encs, keep = [], []
    n_drop = 0
    for r in rows:
        full = r["sentences"] if which == "perturbed" else r["orig_sentences"]
        # 只喂归档的 top-k（selected），不是整篇论文的全部句子。
        # 直接喂全文会超过 max_length=4096，encode 返回 None 而被大量丢弃。
        sel = [i for i in r["selected"] if i < len(full)]
        pos = {o: j for j, o in enumerate(sel)}
        sents = [full[i] for i in sel]
        evs = r["evidence_idx"]
        if isinstance(evs, int):
            evs = [evs]
        ev = [pos[i] for i in evs if i in pos]
        enc = feat.encode(
            claim=r["claim"], sentences=sents,
            label_name=UPSTREAM_SPELLING[0],          # NOT_ACCURATE
            rationale_ids=ev,
            title=None)
        if enc is None:
            n_drop += 1
            continue
        encs.append(enc)
        keep.append(r)
    print("[enc] %s: kept %d, dropped overlong %d" % (which, len(encs), n_drop),
          flush=True)
    return encs, keep


def run(feat, model, encs, batch, device, max_length):
    from torch.utils.data import DataLoader
    collate = make_collate(feat.tok.pad_token_id, False, None)
    # make_collate 取自 ci_train，它按 CitationDataset 的 item 形状读 it["enc"]，
    # 这里直接给裸 enc，必须包一层同形状的 dict。
    dl = DataLoader([{"enc": e} for e in encs], batch_size=batch,
                    shuffle=False, collate_fn=collate)
    probs = []
    with torch.no_grad():
        for b in dl:
            b = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            tokz = {k: b[k] for k in ("input_ids", "attention_mask",
                                      "global_attention_mask")}
            out = model(tokz, b["abstract_sent_idx"],
                        rationale_sents=b["rationale_sets"],
                        claim_sent_idx=b["claim_sent_idx"])
            probs.append(out["label_probs"].float().cpu())
    return torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--perturbed", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt", default="model_last.pt")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--science-ckpt",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "checkpoints",
                                         "longformer_large_science.ckpt"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rows = [json.loads(l) for l in open(args.perturbed, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]

    instances, _p, _r = ci_data.load_dataset(args.annotations)
    by_id = {i.instance_id: i for i in instances}
    for r in rows:
        base = by_id[r["base_instance_id"]]
        r["orig_sentences"] = list(base.sentences)
    print("[data] %d perturbed rows, ops=%s"
          % (len(rows), dict(Counter(r["operator"] for r in rows))), flush=True)

    _tok, feat, model = build_model(args, device)

    out = {"n": len(rows), "ckpt": args.ckpt}
    encs_p, keep_p = encode_all(feat, rows, "perturbed")
    probs_p = run(feat, model, encs_p, args.batch_size, device, args.max_length)
    encs_o, keep_o = encode_all(feat, rows, "original")
    probs_o = run(feat, model, encs_o, args.batch_size, device, args.max_length)
    print("[run] perturbed %d, original %d" % (len(encs_p), len(encs_o)), flush=True)

    pred_p = probs_p.argmax(1)
    pred_o = probs_o.argmax(1)
    if len(keep_o) != len(keep_p):
        print("[warn] keep 长度不一致 %d vs %d" % (len(keep_p), len(keep_o)),
              flush=True)

    orig_ok = pred_o == 2                      # 对照：原始侧判 ACCURATE
    flip = pred_p == 0                         # 扰动侧判 NOT_ACCURATE
    still = pred_p == 2                        # 扰动侧仍判 ACCURATE（难负例）

    out["original_pred_dist"] = {NAMES[i]: int((pred_o == i).sum()) for i in range(3)}
    out["perturbed_pred_dist"] = {NAMES[i]: int((pred_p == i).sum()) for i in range(3)}
    out["control_accurate_rate"] = float(orig_ok.mean())
    out["flip_rate"] = float(flip.mean())
    out["still_accurate_rate"] = float(still.mean())
    m = orig_ok
    out["control_accurate_rate_on_valid"] = float(m.mean()) if m.any() else None
    out["flip_rate_given_control_ok"] = float(flip[m].mean()) if m.any() else None
    out["still_accurate_given_control_ok"] = float(still[m].mean()) if m.any() else None

    per_op = defaultdict(lambda: {"n": 0, "flip": 0, "still": 0, "ctrl_ok": 0})
    n_common = min(len(pred_p), len(pred_o), len(keep_p))
    for i in range(n_common):
        r = keep_p[i]
        d = per_op[r["operator"]]
        d["n"] += 1
        d["flip"] += int(pred_p[i] == 0)
        d["still"] += int(pred_p[i] == 2)
        d["ctrl_ok"] += int(pred_o[i] == 2)
    out["n_scored"] = n_common
    out["per_op"] = {
        k: {**v, "flip_rate": v["flip"] / max(1, v["n"]),
            "still_rate": v["still"] / max(1, v["n"]),
            "ctrl_ok_rate": v["ctrl_ok"] / max(1, v["n"])}
        for k, v in per_op.items()}

    # 逐实例明细：供不同编辑条件之间做严格配对比较（McNemar），
    # 避免用不同分母上的两个比例硬比。
    out["instances"] = [
        {"base_instance_id": keep_p[i]["base_instance_id"],
         "instance_id": keep_p[i]["instance_id"],
         "operator": keep_p[i]["operator"],
         "pred_original": NAMES[int(pred_o[i])],
         "pred_perturbed": NAMES[int(pred_p[i])]}
        for i in range(n_common)]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n=== 结果 ===", flush=True)
    print("对照（原始侧判 ACCURATE）: %.4f" % out["control_accurate_rate"], flush=True)
    print("扰动侧判 NOT_ACCURATE（翻转率）: %.4f" % out["flip_rate"], flush=True)
    print("扰动侧仍判 ACCURATE（难负例）: %.4f" % out["still_accurate_rate"], flush=True)
    print("在对照成立的子集上：翻转 %.4f / 仍 ACCURATE %.4f"
          % (out["flip_rate_given_control_ok"] or 0,
             out["still_accurate_given_control_ok"] or 0), flush=True)
    for k, v in sorted(out["per_op"].items()):
        print("  %-14s n=%-4d flip=%.3f still=%.3f ctrl_ok=%.3f"
              % (k, v["n"], v["flip_rate"], v["still_rate"], v["ctrl_ok_rate"]),
              flush=True)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
