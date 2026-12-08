#!/usr/bin/env python
"""MPU-1：导出逐句隐状态，供线性探针判断"信息在不在句状态里"。

为什么需要这一步
----------------
归档模型单句 oracle 达 0.7532，而整组只有 0.6804；但两者之差可能来自
"20 句压进一个 CLS 的信息瓶颈"，也可能来自"聚合函数形式"。这两种解释
对应完全不同的后续工作，必须先用一个不接聚合的线性探针把它们分开：

  probe(h_j, 池化) → 3 类       若显著低于 0.6804 ⇒ 信息不在句状态里
  probe(CLS)      → 3 类       若也低，说明瓶颈不在"读哪句"而在"读不读得出"

本脚本只做前向，不训练、不改模型、不重训。输出 npz，探针在本地跑。

关键实现事实
------------
* `MultiVerSModel.forward` 内部已经算过 `sentence_states =
  batched_index_select(dropout(last_hidden_state), abstract_sent_idx)`
  （ci_model.py:480-481），只是没有返回。评测模式下 dropout 为恒等，
  所以这里直接在 encoder 输出上复刻同一个索引选择，数值等价。
* `abstract_sent_idx` 在 collate 时用 **0** 填充（ci_input.py:175-181），
  且位置 0 永远是 BOS，因此 `abstract_sent_idx > 0` 是可靠的句子有效性掩码。
* 句子表示取该句 `</s>` 位置的隐状态，不是均值池化、不是首 token——
  这与模型内部给 rationale 头用的表示完全一致。

用法
----
  python ci_hidden.py --split Train --out hidden_baseline_topk20_Train.npz
  python ci_hidden.py --split Dev   --out hidden_baseline_topk20_Dev.npz
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

import ci_data
from ci_input import Featurizer
from ci_model import MultiVerSModel, build_tokenizer
from ci_train import CitationDataset, FEATURIZER_LABEL_LOOKUP, make_collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["Train", "Dev", "Test"])
    ap.add_argument("--retrieval", default="../runs/retrieval_topk/retrieval_k20.json")
    ap.add_argument("--run-dir", default="../runs/baseline_topk20",
                    help="目录含 config.json 与 checkpoint；用于确认权重来源")
    ap.add_argument("--ckpt", default="model_last.pt", help="model_best.pt | model_last.pt")
    ap.add_argument("--annotations", default="../Data/annotations.zip")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    instances, _, _ = ci_data.load_dataset(args.annotations)
    instances = [i for i in instances if i.split == args.split]
    print("instances[%s] = %d" % (args.split, len(instances)), flush=True)

    with open(args.retrieval, encoding="utf-8") as f:
        retrieval_all = json.load(f)

    views = []
    kept = []
    for inst in instances:
        sel = list(retrieval_all.get(inst.instance_id, []))[:args.k]
        if not sel:
            continue
        views.append(inst.remap_for_retrieval(sel))
        kept.append(inst.instance_id)
        if args.limit is not None and len(views) >= args.limit:
            break
    print("views = %d  (k=%d)" % (len(views), args.k), flush=True)

    # 每条变体都声明"我自己的全部句子"，与 ci_struct.py 同一手法
    retr = {v.instance_id: list(range(len(v.sentences))) for v in views}
    tokenizer = build_tokenizer("allenai/longformer-large-4096")
    featurizer = Featurizer(tokenizer, FEATURIZER_LABEL_LOOKUP, max_length=4096)
    ds = CitationDataset(views, featurizer, retrieval_mode="topk", retrieval=retr)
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

    D = model.encoder.config.hidden_size
    K = args.k
    N = len(ds)
    H = np.zeros((N, K, D), dtype=np.float16)
    M = np.zeros((N, K), dtype=np.uint8)
    C = np.zeros((N, D), dtype=np.float16)
    P = np.zeros((N, 3), dtype=np.float32)
    Y = np.zeros((N,), dtype=np.int8)
    NS = np.zeros((N,), dtype=np.int16)

    off = 0
    IDS = [None] * N
    with torch.no_grad():
        for bi, batch in enumerate(dl):
            B = batch["input_ids"].shape[0]
            items = [ds[off + b] for b in range(B)]
            for b, it in enumerate(items):
                IDS[off + b] = it["orig"].instance_id
            toked = {
                key: batch[key].to(args.device)
                for key in ("input_ids", "attention_mask", "global_attention_mask")
            }
            sidx = batch["abstract_sent_idx"].to(args.device)
            enc = model.encoder(**toked, output_attentions=False)
            hs = enc.last_hidden_state                      # [B, L, D]
            # 与 ci_model.py:480-481 等价（eval 下 dropout 为恒等）
            sent = hs.gather(1, sidx.unsqueeze(-1).expand(-1, -1, D))
            cls = model.dropout(enc.pooler_output)
            logits = model.label_classifier(cls)
            probs = torch.softmax(logits, dim=1)

            L = int(sidx.shape[1])
            kk = min(K, L)
            H[off:off + B, :kk, :] = sent[:, :L, :].float().cpu().numpy().astype(np.float16)[:, :kk, :]
            M[off:off + B, :kk] = (sidx[:, :L] > 0).cpu().numpy().astype(np.uint8)[:, :kk]
            C[off:off + B] = cls.float().cpu().numpy().astype(np.float16)
            P[off:off + B] = probs.float().cpu().numpy()
            Y[off:off + B] = batch["label"].cpu().numpy().astype(np.int8)
            NS[off:off + B] = (sidx > 0).sum(dim=1).cpu().numpy().astype(np.int16)
            off += B
            if bi % 20 == 0:
                print("  batch %d / %d  (%.1fs)" % (bi, len(dl), time.time() - t0), flush=True)

    assert off == N, (off, N)
    np.savez_compressed(
        args.out,
        h=H, mask=M, cls=C, probs=P, labels=Y, n_sent=NS,
        ids=np.array(IDS, dtype=object),
        meta=np.array([args.split, args.ckpt, str(args.k)]),
    )
    print("wrote %s  (%d x %d x %d, %.1fs)" % (args.out, N, K, D, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
