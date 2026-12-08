"""Training and evaluation driver for the Citation-Integrity reproduction.

This replaces the released `train_target.py` + `multivers/train.py`
(pytorch-lightning 1.2) with a plain PyTorch loop. Deviation D1 in `ci_model.py`.
Nothing else about the optimisation protocol is changed:

    train_batch_size = 1, accumulate_grad_batches = 8 // n_gpus
      -> on one GPU, 8 micro-steps of one sample each
    lr 1e-5, 5 epochs, precision 16, --no_reweight_labels
    starting checkpoint checkpoints/healthver.ckpt
    encoder longformer-large-science

The one thing to be careful about: `MultiVerSModel.compute_loss` reduces with
`.sum()`, not `.mean()`. With 8 accumulated single-sample micro-steps the applied
gradient is the sum over 8 samples. That is the released behaviour and it is
preserved here on purpose. Switching to `.mean()` would silently divide the
effective learning rate by 8.

Usage (on the server):

    uv run --python 3.12 --env ci python ci_train.py \
        --annotations ../Data/annotations.zip \
        --out-dir runs/main_full \
        --retrieval-mode full

Every run writes, under `--out-dir`:
    config.json     resolved arguments + git commit + timestamp
    metrics.json    per-epoch dev/test metrics, including coverage and abstention
    predictions.jsonl  one line per evaluated instance
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import ci_data
import ci_input
from ci_input import Featurizer
from ci_metrics import (
    ClassificationReport,
    CoverageTracker,
    EvidenceRecallAtK,
    SciFactMetrics,
)
from ci_model import LABEL_LOOKUP, MultiVerSModel, build_tokenizer

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"

#: The released `label_lookup` keys. Featurizer keys on the *name*, not the int,
#: because that is what `_tensorize` receives.
FEATURIZER_LABEL_LOOKUP = {
    "NOT_ACCURATE": 0,
    "NOT ENOUGH INFO": 1,
    "ACCURATE": 2,
}
#: int code -> canonical name string, used for the JSON `gold_label`/`pred_label`
#: fields. NOT the inverse of `FEATURIZER_LABEL_LOOKUP`: the Featurizer keys on
#: the upstream spelling "NOT ENOUGH INFO", but every name we WRITE OUT uses the
#: paper's term (Sarol et al. sec 2.5.3), because that is the label system the
#: course requires us to preserve. Two spellings for one class previously leaked
#: into the artifacts -- `ci_data.CLASS_NAMES` said IRRELEVANT while
#: preds_test_ep5.jsonl said "NOT ENOUGH INFO" -- so a confusion matrix and a
#: predictions file read for the same run disagreed on spelling.
#: Mapping is recorded here so the provenance of the other spelling is explicit:
#: upstream `multivers/data_train.py:140` uses "NOT ENOUGH INFO";
#: `ci_model.LABEL_LOOKUP` uses the short alias "NEI".
LABEL_SPELLING = {
    0: "NOT_ACCURATE",
    1: "IRRELEVANT",
    2: "ACCURATE",
}
#: upstream spelling -> our canonical spelling, for docs and cross-checking.
UPSTREAM_SPELLING = {0: "NOT_ACCURATE", 1: "NOT ENOUGH INFO", 2: "ACCURATE"}
NAME_OF_CODE = LABEL_SPELLING
# {0: "NOT_ACCURATE", 1: "IRRELEVANT", 2: "ACCURATE"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


class CitationDataset(Dataset):
    """Holds already-encoded examples so the over-long drop count is visible.

    Encoding eagerly rather than in `__getitem__` is deliberate: the released
    code drops over-long inputs inside `__getitem__` with a bare
    `print("remove it")`, which makes the drop rate invisible. Every run records
    it in `metrics.json`, because the nominal 606-instance test split is only
    reachable at some retrieval settings.
    """

    def __init__(
        self,
        instances: Sequence[ci_data.Instance],
        featurizer: Featurizer,
        retrieval_mode: str = "full",
        retrieval: Optional[Dict[str, List[int]]] = None,
    ):
        self.items: List[Dict] = []
        self.n_dropped = 0
        self.n_overlong = 0
        self.dropped_ids: List[str] = []

        for inst in instances:
            view, selected = self._select(inst, retrieval_mode, retrieval)
            if view is None:
                self.n_dropped += 1
                self.dropped_ids.append(inst.instance_id)
                continue
            # The Featurizer keys on the UPSTREAM spelling ("NOT ENOUGH INFO"),
            # not our canonical one, so it must be translated. Passing
            # LABEL_SPELLING here raised KeyError: 'IRRELEVANT' and killed all
            # four ablation runs in 70 s.
            enc = featurizer.encode(
                claim=view.claim,
                sentences=view.sentences,
                label_name=UPSTREAM_SPELLING[view.label_3way],
                rationale_ids=view.rationale_ids,
                title=None,  # the released references_sentence files carry no title
            )
            if enc is None:
                self.n_overlong += 1
                self.dropped_ids.append(inst.instance_id)
                continue
            self.items.append(
                {
                    "enc": enc,
                    "instance": view,
                    "orig": inst,
                    "selected": selected,
                }
            )

    @staticmethod
    def _select(inst, mode, retrieval):
        """Return (view, selected_indices_or_None).

        `selected_indices` indexes into `inst.sentences` and lets prediction
        output be mapped back to original sentence positions.
        """
        if mode == "full":
            return inst, list(range(len(inst.sentences)))

        gold = inst.evidence_sent_idx  # already flat + sorted + de-duplicated

        if mode == "gold":
            # "Oracle: gold evidence sentences only" — the paper's upper bound.
            sel = gold
        elif mode in ("topk", "topk+gold"):
            if retrieval is None:
                raise ValueError("retrieval-mode %s needs --retrieval" % mode)
            sel = list(retrieval.get(inst.instance_id, []))
            if mode == "topk+gold":
                # "top-k plus the annotated evidence" — lets the verifier see the
                # gold sentence without changing the retrieval budget.
                seen = set(sel)
                sel = sel + [i for i in gold if i not in seen]
        else:
            raise ValueError("unknown retrieval-mode %r" % mode)

        if not sel:
            return None, sel

        view = inst.remap_for_retrieval(sel)
        # Pin the contract: remap must keep the order it was handed.
        if list(view.sentences) != [inst.sentences[i] for i in sel]:
            raise AssertionError(
                "remap_for_retrieval reordered or altered sentences for %s"
                % inst.instance_id
            )
        return view, sel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id: int, reweight_labels: bool, label_weights=None):
    """Wrap `ci_input.collate` and add the two keys `compute_loss` expects.

    `compute_loss` reads `batch["weight"]` and `batch["rationale_mask"]`. Both are
    per-instance SCALARS in the released code and are collated with
    `_collate_scalar` -> shape `[B]` (multivers/data_train.py:77-78,86-92):
    `weight` comes from the entry, `rationale_mask` from
    `SciFactDataset.rationale_mask` (data_train.py:135-153, always 1.0 in the
    non-ablation path; `multivers/data.py:42`). They are NOT per-sentence, so they
    must not be broadcast to `[B, n_sents]`: `SciFactMetrics.update` treats
    `rationale_mask` as a boolean per instance (`if rat_mask:`, metrics.py:151),
    which a multi-element tensor would corrupt. `weight` multiplies a
    per-instance summed loss (`(batch["weight"] * label_loss).sum()`,
    multivers/model.py:281) and enters `masked_binary_cross_entropy_with_logits`
    as a `[B]` multiplier (`means * weight * rationale_mask`). `weight` is 1.0
    everywhere unless label reweighting is switched on, matching the released
    `--no_reweight_labels`.
    """
    base = ci_input.collate

    def _collate(items):
        encs = [it["enc"] for it in items]
        out = base(encs, pad_id)
        if reweight_labels and label_weights is not None:
            w = torch.tensor(
                [float(label_weights[e["label"]]) for e in encs], dtype=torch.float
            )
        else:
            w = torch.ones(len(encs), dtype=torch.float)
        out["weight"] = w
        # Per-instance rationale-availability flag, scalar like the released
        # `SciFactDataset.rationale_mask` (1.0 for the released non-ablation run).
        out["rationale_mask"] = torch.ones(len(encs), dtype=torch.float)
        return out

    return _collate


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, loader, device, ks=(1, 3, 5, 10)) -> Dict:
    """Run one evaluation pass and collect every metric block plus per-sample output.

    The offset bookkeeping exists for a specific reason: under `--retrieval-mode
    topk` the model sees only the retrieved sentences, so a rationale index of 3
    means "the 4th retrieved sentence", not "sentence 3 of the cited paper".
    Evidence recall is meaningless unless indices are mapped back to original
    positions, so `selected` is applied here. Eval loaders do not shuffle, so the
    dataset index advances in lockstep with the batches.
    """
    model.eval()
    ds = loader.dataset
    sci = SciFactMetrics()
    clf = ClassificationReport(ci_data.CLASS_NAMES)
    cov = CoverageTracker(treat_nei_as_abstain=True)
    ev = EvidenceRecallAtK(list(ks))

    predictions: List[Dict] = []
    offset = 0

    for batch in loader:
        bs = int(batch["input_ids"].shape[0])
        items = [ds[offset + b] for b in range(bs)]
        offset += bs

        tokenized = {k: v.to(device) for k, v in batch.items()
                     if k in ("input_ids", "attention_mask", "global_attention_mask")}
        out = model(
            tokenized,
            batch["abstract_sent_idx"].to(device),
            rationale_sents=batch["rationale_sets"].to(device),
            claim_sent_idx=batch["claim_sent_idx"].to(device),
        )
        # `SciFactMetrics.update` consumes the RAW forward output, not the
        # human-readable `decode` list: the released `_invoke_metrics` passes the
        # model output straight through (multivers/model.py:295/320-330) and
        # `multivers/metrics.py:88-91` indexes `preds["predicted_labels"]` /
        # `preds["predicted_rationales"]` as tensors. Feeding a decoded list of
        # dicts would raise. The per-sample prediction records are built directly
        # from `out` below; `ci_model.decode` remains the released inference
        # entry point and is exercised by `smoke_test.py`, not by validation.
        # Device: this port keeps the metric accumulators on CPU (deviation #2 in
        # ci_metrics.py). pytorch-lightning moved the whole batch to the GPU, so
        # released pred and target shared a device; here `out` is on `device` and
        # `batch` is on CPU, so `out` is detached to CPU to match the accumulators.
        sci.update({k: v.detach().cpu() for k, v in out.items()}, batch)

        gold = [int(x) for x in batch["label"].tolist()]
        pred = [int(x) for x in out["predicted_labels"].detach().cpu().tolist()]
        clf.update(gold, pred)
        # NEI is the model's structural abstain exit. Accuracy is therefore
        # always reported next to coverage, never on its own.
        cov.update(pred)

        probs = out["rationale_probs"].detach().float().cpu().tolist()
        label_probs = out["label_probs"].detach().float().cpu().tolist()

        for b, it in enumerate(items):
            view, orig, selected = it["instance"], it["orig"], it["selected"]
            nsent = len(view.sentences)
            rp = probs[b][:nsent]
            order = sorted(range(nsent), key=lambda j: -rp[j])
            # Map evidence positions back to the cited paper's sentence indices.
            pred_orig = [selected[j] for j in order]
            gold_orig = list(orig.evidence_sent_idx)
            # NEI has no gold evidence by construction, so it contributes
            # nothing to evidence recall and would only deflate the denominator.
            if gold_orig:
                ev.update(gold_orig, pred_orig)

            predictions.append({
                "instance_id": orig.instance_id,
                "split": orig.split,
                "cited_paper_id": orig.cited_paper_id,
                "citing_paper_id": orig.citing_paper_id,
                "fine_label": orig.fine_label,
                "gold_label": NAME_OF_CODE[gold[b]],
                "pred_label": NAME_OF_CODE[pred[b]],
                "label_probs": [round(x, 6) for x in label_probs[b]],
                "n_sentences_seen": nsent,
                "selected": selected,
                "gold_evidence_idx": gold_orig,
                "ranked_pred_idx": pred_orig,
                "top_pred_idx": pred_orig[:max(ks)],
                "claim": orig.claim,
            })

    return {
        "n": len(predictions),
        "scifact": sci.compute(),
        "scifact_counts": sci.counts(),
        "classification": clf.compute(),
        "coverage": cov.compute(),
        "evidence_at_k": ev.compute(),
        "predictions": predictions,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--retrieval", type=Path, default=None,
                   help="JSON {instance_id: [sentence indices]} from ci_retrieve.py")
    p.add_argument("--retrieval-mode", default="full",
                   choices=["full", "topk", "topk+gold", "gold"])
    p.add_argument("--gpus", default="0")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--train-batch-size", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=8,
                   help="8 // n_gpus in the released script; 8 on one GPU")
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--rationale-weight", type=float, default=0.0,
                   help="released default 0.0 = rationale head untrained")
    p.add_argument("--select-metric", default="macro_f1",
                   choices=("macro_f1", "sentence_label_f1"),
                   help="dev metric that decides which epoch is saved as "
                        "model_best.pt. Default macro_f1: the released "
                        "`--monitor valid_sentence_label_f1` is sentence-wise "
                        "and stayed flat across 5 epochs (dev 0.059-0.064) "
                        "while macro-F1 went 0.2512->0.5375, so it selected the "
                        "WORST epoch. Pass sentence_label_f1 for released "
                        "behaviour. Selection never reads test.")
    p.add_argument("--label-weight", type=float, default=1.0)
    p.add_argument("--label-threshold", type=float, default=None)
    p.add_argument("--rationale-threshold", type=float, default=0.5)
    # `multivers/train.py:99` calls `pl.seed_everything(76)`; 76 is the released
    # seed, so it is the default here rather than a rounder number.
    p.add_argument("--seed", type=int, default=76)
    p.add_argument("--reweight-labels", action="store_true",
                   help="released script passes --no_reweight_labels")
    p.add_argument("--starting-checkpoint", type=Path,
                   default=CKPT_DIR / "healthver.ckpt")
    p.add_argument("--longformer-science-ckpt", type=Path,
                   default=CKPT_DIR / "longformer_large_science.ckpt")
    p.add_argument("--encoder-name", default="longformer-large-science")
    p.add_argument("--max-train", type=int, default=None, help="smoke tests")
    p.add_argument("--max-dev", type=int, default=None)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--no-save-model", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- data ------------------------------------------------------------
    instances, papers, report = ci_data.load_dataset(args.annotations)
    retrieval = None
    if args.retrieval is not None:
        retrieval = json.loads(args.retrieval.read_text(encoding="utf-8"))

    tokenizer = build_tokenizer("allenai/longformer-large-4096")
    featurizer = Featurizer(tokenizer, FEATURIZER_LABEL_LOOKUP, max_length=args.max_length)

    def pick(split, limit):
        xs = [i for i in instances if i.split == split]
        return xs[:limit] if limit else xs

    tr = CitationDataset(pick("Train", args.max_train), featurizer, args.retrieval_mode, retrieval)
    dv = CitationDataset(pick("Dev", args.max_dev), featurizer, args.retrieval_mode, retrieval)
    te = CitationDataset(pick("Test", args.max_test), featurizer, args.retrieval_mode, retrieval)

    # Label weights, only if not using the released --no_reweight_labels.
    label_weights = None
    if args.reweight_labels:
        counts = np.zeros(3, dtype=np.float64)
        for it in tr.items:
            counts[it["enc"]["label"]] += 1
        inv = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
        label_weights = (inv / inv.mean()).tolist()

    collate_tr = make_collate(tokenizer.pad_token_id, args.reweight_labels, label_weights)
    collate_ev = make_collate(tokenizer.pad_token_id, False, None)

    # Guard against a silently empty split. In `full` mode the cited paper's whole
    # sentence list routinely overflows the 4096-token window, so *every* instance
    # is dropped as over-long and DataLoader then raises a bare `num_samples=0`
    # that hides the actual cause. The released pipeline never hit this because it
    # always retrieved before encoding, which is itself worth recording: "give the
    # model the whole article" is not a configuration this architecture supports.
    _picks = {"train": ("Train", args.max_train),
              "dev": ("Dev", args.max_dev),
              "test": ("Test", args.max_test)}
    for _name, _ds in (("train", tr), ("dev", dv), ("test", te)):
        if len(_ds) == 0:
            _split, _lim = _picks[_name]
            raise SystemExit(
                "split %r kept 0 of %d instances under --retrieval-mode %r "
                "(%d had no selected sentences, %d exceeded --max-length %d). "
                "A whole cited paper rarely fits 4096 tokens; use "
                "--retrieval-mode gold or topk instead of full."
                % (_name, len(pick(_split, _lim)), args.retrieval_mode,
                   _ds.n_dropped, _ds.n_overlong, args.max_length)
            )

    # Per-split drop accounting, recorded in config.json rather than only logged.
    # `gold` mode discards any instance whose gold evidence set is empty; that is
    # OUR design choice and not released behaviour (the original trains from
    # `Data/*.jsonl`, which has no such filter), so the counts have to travel with
    # the run instead of silently shrinking the evaluation set. Comparability
    # against the paper depends on knowing how many instances each split lost.
    drop_accounting = {
        _name: {
            "requested": len(pick(_picks[_name][0], _picks[_name][1])),
            "kept": len(_ds),
            "no_selected_sentences": _ds.n_dropped,
            "over_long": _ds.n_overlong,
        }
        for _name, _ds in (("train", tr), ("dev", dv), ("test", te))
    }
    for _name, _acc in drop_accounting.items():
        if _acc["kept"] != _acc["requested"]:
            print("[drop-accounting] %s kept %d of %d requested "
                  "(%d with no selected sentences, %d over-long)"
                  % (_name, _acc["kept"], _acc["requested"],
                     _acc["no_selected_sentences"], _acc["over_long"]))

    def loader(ds, bs, shuffle):
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0,
                          collate_fn=collate_tr if shuffle else collate_ev)

    dl_tr, dl_dv, dl_te = loader(tr, args.train_batch_size, True), \
        loader(dv, args.eval_batch_size, False), loader(te, args.eval_batch_size, False)

    # ---- model -----------------------------------------------------------
    model = MultiVerSModel(
        label_weight=args.label_weight,
        rationale_weight=args.rationale_weight,
        num_labels=3,
        lr=args.lr,
        label_threshold=args.label_threshold,
        rationale_threshold=args.rationale_threshold,
        encoder_name=args.encoder_name,
        longformer_science_ckpt=str(args.longformer_science_ckpt),
        starting_checkpoint=str(args.starting_checkpoint) if args.starting_checkpoint.exists() else None,
        max_length=args.max_length,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Verbatim from `multivers/model.py:343-373` (`configure_optimizers`):
    #     steps_per_epoch = ceil(num_training_instances /
    #                           (n_gpus * train_batch_size * accumulate_grad_batches))
    #     num_steps       = scheduler_total_epochs * steps_per_epoch
    #     warmup_steps    = num_steps * frac_warmup      # float, NOT int()
    #     get_linear_schedule_with_warmup(...)
    # `num_training_instances` is `len(data_module.folds["train"])`
    # (`multivers/train.py:65-73`), i.e. the post-filter training set length, and
    # n_gpus is 1 because the released script notes a DDP bug in this model.
    # `scheduler_total_epochs` is passed the same value as `max_epochs`.
    frac_warmup = 0.1
    steps_per_epoch = math.ceil(len(tr) / (args.train_batch_size * args.accumulate))
    total_steps = args.epochs * max(1, steps_per_epoch)
    warmup = total_steps * frac_warmup  # deliberately a float

    def lr_lambda(step):
        # Same shape as transformers.get_linear_schedule_with_warmup, so the
        # decay curve matches the released run rather than merely resembling it.
        if step < warmup:
            return float(step) / float(max(1.0, warmup))
        return max(
            0.0,
            float(total_steps - step) / float(max(1.0, total_steps - warmup)),
        )

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    cfg = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "python": sys.version,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dataset_report": {k: report[k] for k in
                           ("n_instances", "n_papers", "papers_by_split", "fine_label_counts",
                            "three_way_counts", "leaked_papers", "loc_strategies")
                           if k in report},
        "sizes": {"train": len(tr), "dev": len(dv), "test": len(te)},
        "drop_accounting": drop_accounting,
        "dropped": {"train": tr.dropped_ids, "dev": dv.dropped_ids, "test": te.dropped_ids},
        "encode": featurizer.stats.summary(),
        "label_weights": label_weights,
        "effective_batch": args.train_batch_size * args.accumulate,
        "loss_reduction": "sum (released behaviour)",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    print("[config]", json.dumps({k: cfg[k] for k in
                                  ("sizes", "encode", "effective_batch")}, default=str))

    history = []
    # Model selection. The released config uses
    #   `--monitor valid_sentence_label_f1` -> our dev `sentence_label_f1`.
    # That metric is computed SENTENCE-wise: its denominator is the number of
    # retrieved sentences (~5833 = 20 sents x 291 instances) while the relevant
    # mass is `relevant_sentence` (~257). Measured over the 5 baseline epochs it
    # moved only within dev 0.059-0.064 / test 0.065-0.075, while macro-F1 climbed
    # 0.2512 -> 0.5375. Selecting on a near-flat metric is selecting at random --
    # and it chose epoch 1, the worst epoch. Default is therefore dev macro-F1,
    # the instance-level quantity the paper actually reports.
    # `--select-metric sentence_label_f1` restores the released behaviour.
    # Test is evaluated every epoch so the record is complete, but it never
    # chooses, otherwise the reported test number would be fitted to the split it
    # is reported on.
    sel_key = args.select_metric
    best = {"epoch": None, "select_metric": sel_key, "dev_score": None,
            "test_at_best": None}

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl_tr):
            tokenized = {k: v.to(device) for k, v in batch.items()
                         if k in ("input_ids", "attention_mask", "global_attention_mask")}
            gidx = batch["abstract_sent_idx"].to(device)
            b = {
                "label": batch["label"].to(device),
                "rationale": batch["rationale"].to(device),
                "rationale_sets": batch["rationale_sets"].to(device),
                "rationale_mask": batch["rationale_mask"].to(device),
                "weight": batch["weight"].to(device),
            }
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out_ = model(tokenized, gidx,
                             rationale_sents=b["rationale_sets"],
                             claim_sent_idx=batch["claim_sent_idx"].to(device))
                loss, label_loss, rationale_loss = model.compute_loss(out_, b)
            scaler.scale(loss).backward()
            if (i + 1) % args.accumulate == 0 or (i + 1) == len(dl_tr):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            running += float(label_loss.detach())
            nb += 1
        row = {
            "epoch": epoch,
            "label_loss_sum_per_sample": running / max(1, nb),
            "seconds": round(time.time() - t0, 1),
        }
        for name, dl in (("dev", dl_dv), ("test", dl_te)):
            res = evaluate(model, dl, device)
            row[name] = res
            (out_dir / ("preds_%s_ep%d.jsonl" % (name, epoch))).write_text(
                "\n".join(json.dumps(p, default=str) for p in res["predictions"]),
                encoding="utf-8")
        history.append(row)
        dev_score = (row["dev"]["classification"].get("macro_f1")
                     if sel_key == "macro_f1"
                     else row["dev"]["scifact"].get(sel_key))
        improved = dev_score is not None and (
            best["dev_score"] is None or dev_score > best["dev_score"]
        )
        row["dev_select_score"] = dev_score
        row["selected_as_best"] = bool(improved)
        if improved:
            best.update(epoch=epoch, dev_score=dev_score,
                        test_at_best=_headline(row["test"]))
            if not args.no_save_model:
                torch.save({"state_dict": model.state_dict(), "config": cfg,
                            "epoch": epoch, "select_metric": sel_key,
                            "dev_score": dev_score},
                           out_dir / "model_best.pt")
        print("[epoch %d] %s" % (epoch, json.dumps(
            {k: v for k, v in row.items() if k in ("label_loss_sum_per_sample", "seconds")},
            default=str)))
        print("   dev  %s" % json.dumps(_headline(row["dev"]), default=str))
        print("   test %s" % json.dumps(_headline(row["test"]), default=str))
        (out_dir / "metrics.json").write_text(
            json.dumps({"history": history, "selection": best},
                       indent=2, default=str), encoding="utf-8")

    if not args.no_save_model:
        # `model_best.pt` (written above, dev-selected) is the checkpoint that
        # counts; this is only the final epoch, kept for auditability.
        torch.save({"state_dict": model.state_dict(), "config": cfg},
                   out_dir / "model_last.pt")
    print("SELECTION %s" % json.dumps(best, default=str))
    print("DONE")
    return 0


def _need(block: Dict, key: str, where: str):
    """Fetch a metric that every `compute()` emits unconditionally.

    Silent absence is the failure mode worth designing against here. Reading
    `recall_at_10` out of a dict that actually emits `evidence_recall@10` made
    `.get()` return None on *every* run, which left the whole
    evidence-localisation line blank while looking exactly like "no gold
    evidence". A key that should always be there has to fail loudly instead.
    """
    if key not in block:
        raise KeyError(
            "_headline: %s has no key %r; available: %s"
            % (where, key, sorted(block))
        )
    return block[key]


#: Every key `_headline` reads, as (metric-block, key). Kept as data so the local
#: self-test can assert the list still matches what the `compute()` methods emit,
#: which is the check that would have caught the `recall_at_10` bug.
HEADLINE_KEYS = (
    ("scifact", "sentence_label_f1"),
    ("scifact", "label_accuracy"),
    ("scifact", "abstract_label_only_f1"),
    ("scifact", "abstract_rationalized_f1"),
    ("scifact", "sentence_selection_f1"),
    ("classification", "macro_f1"),
    ("coverage", "coverage"),
    ("coverage", "abstain_rate"),
    ("evidence_at_k", "evidence_recall@10"),
)


def _headline(res: Dict) -> Dict:
    """The numbers the spec demands: accuracy *and* coverage, never accuracy alone.

    `macro_f1` is the instance-level macro-F1 and is the selection metric by
    default, because it is the quantity the paper reports (0.52) and the one that
    actually responds to training.

    `sentence_label_f1` is the released `--monitor valid_sentence_label_f1`
    (`multivers/train.py:81`, where `valid` is the split prefix). It is SENTENCE
    wise: over the 5 baseline epochs it stayed within dev 0.059-0.064 while
    macro-F1 went 0.2512 -> 0.5375, so it selected epoch 1 -- the worst epoch.
    It is kept here because it is the metric whose flatness is itself a
    reproduction finding, not because it is useful for selection. See
    EXPERIMENTS.md "model selection".

    Every key is fetched through `_need`, so a renamed or missing metric fails
    loudly at the first run rather than turning the write-up's numbers into
    silent `None`s.
    """
    n = res["n"]
    blocks = {name: res[name] for name, _ in HEADLINE_KEYS}
    out = {"n": n}
    out["sentence_label_f1"] = _need(blocks["scifact"], "sentence_label_f1", "scifact")
    out["macro_f1"] = _need(blocks["classification"], "macro_f1", "classification")
    out["label_accuracy"] = _need(blocks["scifact"], "label_accuracy", "scifact")
    out["abstract_label_only_f1"] = _need(
        blocks["scifact"], "abstract_label_only_f1", "scifact")
    out["abstract_rationalized_f1"] = _need(
        blocks["scifact"], "abstract_rationalized_f1", "scifact")
    out["sentence_selection_f1"] = _need(
        blocks["scifact"], "sentence_selection_f1", "scifact")
    out["coverage"] = _need(blocks["coverage"], "coverage", "coverage")
    out["abstain_rate"] = _need(blocks["coverage"], "abstain_rate", "coverage")
    # Emitted as "evidence_recall@<k>" by `EvidenceRecallAtK.compute()`.
    out["evidence_recall_at_10"] = _need(
        blocks["evidence_at_k"], "evidence_recall@10", "evidence_at_k")
    return out


if __name__ == "__main__":
    raise SystemExit(main())