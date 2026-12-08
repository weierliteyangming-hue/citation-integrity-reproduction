#!/usr/bin/env python
"""效率诊断：输入长度与批大小对前向/训练步吞吐的影响。

回答一个具体问题：把候选句从 20 句砍到 5 句（输入 token 约 1/4）到底省不省时间？
以及 batch=1（发布配置为省显存而设）是否是训练成本的真正瓶颈？

不改模型、不训练收敛，只做定长测量：
  eval  : 纯前向，测 samples/s
  train : 前向+反向+优化器步（fp16 autocast，与 ci_train 训练循环一致），测 samples/s

同时记录实际喂进去的 padded 序列长度，用来核对 Longformer 「pad 到 512 整数倍」
带来的浪费。

用法
----
  python ci_thru.py --run baseline_topk20 --split Dev \
      --preds ../runs/baseline_topk20/preds_dev_ep5.jsonl \
      --run-dir ../runs/baseline_topk20 --ckpt model_last.pt \
      --out thru_baseline.json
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


def load_preds(path, k):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["instance_id"]] = {"selected": list(r["selected"])[:k]}
    return out


def build_views(instances, preds, k, n):
    views = []
    for inst in instances:
        rec = preds.get(inst.instance_id)
        if rec is None:
            continue
        sel = list(rec["selected"])[:k]
        if not sel:
            continue
        v = inst.remap_for_retrieval(sel)
        v = dataclasses.replace(v, instance_id="%s::k%d" % (inst.instance_id, k))
        views.append(v)
        if len(views) >= n:
            break
    return views


def make_ds(views, featurizer):
    retrieval = {v.instance_id: list(range(len(v.sentences))) for v in views}
    return CitationDataset(views, featurizer, retrieval_mode="topk", retrieval=retrieval)


def toked_of(batch, device):
    return {
        key: batch[key].to(device)
        for key in ("input_ids", "attention_mask", "global_attention_mask")
    }


def time_eval(model, ds, collate, device, bs, max_batches=None):
    dl = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate
    )
    with torch.no_grad():
        # 预热一个 batch（kernel 选择 / cuDNN autotune 不计入）
        for batch in dl:
            tok = toked_of(batch, device)
            model(tok, batch["abstract_sent_idx"].to(device),
                  rationale_sents=batch["rationale_sets"].to(device),
                  claim_sent_idx=batch["claim_sent_idx"].to(device))
            break

        n = 0
        lens = []
        torch.cuda.synchronize()
        t0 = time.time()
        for bi, batch in enumerate(dl):
            tok = toked_of(batch, device)
            model(tok, batch["abstract_sent_idx"].to(device),
                  rationale_sents=batch["rationale_sets"].to(device),
                  claim_sent_idx=batch["claim_sent_idx"].to(device))
            n += batch["input_ids"].shape[0]
            lens.append(int(batch["input_ids"].shape[1]))
            if max_batches and bi + 1 >= max_batches:
                break
        torch.cuda.synchronize()
        dt = time.time() - t0
    return {
        "n": n,
        "secs": dt,
        "samples_per_s": n / dt if dt > 0 else None,
        "padded_len_mean": sum(lens) / len(lens) if lens else None,
        "padded_len_max": max(lens) if lens else None,
    }


def time_train(model, ds, collate, device, bs, max_batches=None):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collate
    )

    def one_step(batch):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
            out = model(toked_of(batch, device), b["abstract_sent_idx"],
                        rationale_sents=b["rationale_sets"],
                        claim_sent_idx=b["claim_sent_idx"])
            loss, _, _ = model.compute_loss(out, b)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    # 预热
    for batch in dl:
        one_step(batch)
        break
    torch.cuda.synchronize()

    n = 0
    lens = []
    torch.cuda.synchronize()
    t0 = time.time()
    for bi, batch in enumerate(dl):
        one_step(batch)
        n += batch["input_ids"].shape[0]
        lens.append(int(batch["input_ids"].shape[1]))
        if max_batches and bi + 1 >= max_batches:
            break
    torch.cuda.synchronize()
    dt = time.time() - t0
    model.eval()
    return {
        "n": n,
        "secs": dt,
        "samples_per_s": n / dt if dt > 0 else None,
        "padded_len_mean": sum(lens) / len(lens) if lens else None,
        "padded_len_max": max(lens) if lens else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="Dev", choices=["Dev", "Test"])
    ap.add_argument("--preds", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt", default="model_last.pt")
    ap.add_argument("--annotations", default="../Data/annotations.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=96, help="每条 k 采样的实例数")
    ap.add_argument("--ks", default="5,20")
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="打开 encoder 的梯度检查点，检验能否用更低显存换取更大批")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    bss = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    device = torch.device(args.device)

    instances, _, _ = ci_data.load_dataset(args.annotations)
    instances = [i for i in instances if i.split == args.split]
    print("instances[%s] = %d" % (args.split, len(instances)), flush=True)

    preds = load_preds(args.preds, max(ks))
    print("preds = %d" % len(preds), flush=True)

    tokenizer = build_tokenizer("allenai/longformer-large-4096")
    featurizer = Featurizer(tokenizer, FEATURIZER_LABEL_LOOKUP, max_length=4096)
    collate = make_collate(tokenizer.pad_token_id, False, None)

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
    model = model.to(device).eval()
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable()
        print("gradient checkpointing enabled", flush=True)
    print("model loaded from %s" % args.ckpt, flush=True)

    R = {"run": args.run, "split": args.split, "ckpt": args.ckpt, "n": args.n,
         "ks": ks, "batch_sizes": bss, "grad_ckpt": bool(args.grad_ckpt),
         "eval": {}, "train": {}, "errors": []}

    for k in ks:
        views = build_views(instances, preds, k, args.n)
        ds = make_ds(views, featurizer)
        print("k=%d views=%d ds=%d dropped=%d" % (k, len(views), len(ds), ds.n_dropped), flush=True)
        if len(ds) == 0:
            R["errors"].append({"k": k, "error": "empty dataset"})
            continue
        R["eval"][str(k)] = {}
        R["train"][str(k)] = {}
        for bs in bss:
            for mode, fn, store in (("eval", time_eval, R["eval"]), ("train", time_train, R["train"])):
                try:
                    torch.cuda.reset_peak_memory_stats()
                    r = fn(model, ds, collate, device, bs)
                    r["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                    store[str(k)][str(bs)] = r
                    print("%-5s k=%2d bs=%2d  %6.1f samples/s  len~%.0f  %.1fs  peak %dMB"
                          % (mode, k, bs, r["samples_per_s"], r["padded_len_mean"],
                             r["secs"], r["peak_gpu_mb"]), flush=True)
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    store[str(k)][str(bs)] = {"oom": True}
                    R["errors"].append({"k": k, "bs": bs, "mode": mode, "error": "OOM"})
                    print("%-5s k=%2d bs=%2d  OOM" % (mode, k, bs), flush=True)

    Path(args.out).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
