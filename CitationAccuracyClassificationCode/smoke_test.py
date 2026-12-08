"""Smoke test: exercise ci_model load + one forward/backward/optimizer.step.

Goal (per task spec): the ONLY completely unexecuted link is
`ci_model.MultiVerSModel` state_dict remapping and the `ci_train` training loop.
Highest risk is Lightning's `_linear_layers.N.*` -> `nn.Sequential` rename in
`MultiVerSModel.remap_state_dict()`.

This script does the minimum needed to falsify or confirm that link:
  (a) healthver.ckpt loads, and missing/unexpected keys are sane
  (b) forward shapes: predicted_labels [B], label_probs [B,3],
      rationale_probs [B, n_sents]
  (c) loss is finite
  (d) rationale_weight=0.0 prints the expected [WARNING]
Then exactly ONE forward + backward + optimizer.step, and stop.

Nothing here launches full training; that is deliberate and gated on the user.
"""
from __future__ import annotations

import argparse
import traceback
from pathlib import Path

import torch

import ci_data
import ci_input  # noqa: F401  (import for side-effect parity / early failure)
import ci_train
from ci_input import Featurizer
from ci_model import LABEL_LOOKUP, MultiVerSModel, build_tokenizer, safe_torch_load
from ci_metrics import SciFactMetrics
from ci_train import (
    FEATURIZER_LABEL_LOOKUP,
    NAME_OF_CODE,
    CitationDataset,
    make_collate,
)


def _p(msg: str) -> None:
    print(msg, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True, type=Path)
    ap.add_argument("--starting-checkpoint", default="checkpoints/healthver.ckpt")
    ap.add_argument("--longformer-science-ckpt",
                    default="checkpoints/longformer_large_science.ckpt")
    # Deliberately NOT ci_train's default ("longformer-large-science"), which is
    # a fairseq-era sentinel, not a hub repo id. We isolate that question here.
    ap.add_argument("--encoder-name", default="allenai/longformer-large-4096")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    # 'full' feeds every sentence of the cited paper and is NOT trainable on this
    # dataset: diag shows 100% of Train instances exceed the 4096 window there.
    # The reproduction's baseline is citance context + retrieved sentences, so the
    # default here is 'gold' (works with no retrieval file) and 'topk'/'topk+gold'
    # take a --retrieval JSON.
    ap.add_argument("--retrieval-mode", default="gold",
                    choices=["full", "gold", "topk", "topk+gold"])
    ap.add_argument("--retrieval", type=Path, default=None)
    args = ap.parse_args()

    _p("[smoke] ===== environment =====")
    _p(f"[smoke] torch        {torch.__version__}")
    _p(f"[smoke] cuda avail   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        _p(f"[smoke] device_count {torch.cuda.device_count()}")
        _p(f"[smoke] dev0         {torch.cuda.get_device_name(0)}")
        _p(f"[smoke] cap0         {torch.cuda.get_device_capability(0)}")
        free, total = torch.cuda.mem_get_info(0)
        _p(f"[smoke] vram0 free   {free/1e9:.1f} / {total/1e9:.1f} GB")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        _p("[smoke] FATAL cuda requested but unavailable")
        return 2

    _p("[smoke] ===== data =====")
    instances, papers, report = ci_data.load_dataset(str(args.annotations))
    tr = [i for i in instances if i.split == "Train"][: max(args.batch, 2)]
    _p(f"[smoke] total instances {len(instances)}; smoke Train n={len(tr)}")
    _p(f"[smoke] sizes {report.get('sizes') or report.get('papers_by_split')}")

    tokenizer = build_tokenizer("allenai/longformer-large-4096")
    featurizer = Featurizer(tokenizer, FEATURIZER_LABEL_LOOKUP, max_length=args.max_length)
    retrieval = None
    if args.retrieval is not None:
        retrieval = json.loads(args.retrieval.read_text(encoding="utf-8"))
    ds = CitationDataset(tr, featurizer, args.retrieval_mode, retrieval)
    _p(f"[smoke] retrieval_mode={args.retrieval_mode} "
       f"dataset items={len(ds)} dropped={ds.n_dropped} overlong={ds.n_overlong}")
    if len(ds) == 0:
        _p("[smoke] FATAL no encodable Train example")
        return 2

    collate = make_collate(tokenizer.pad_token_id, False, None)
    batch = collate([ds[0]])
    _p("[smoke] batch keys: " + ", ".join(sorted(batch.keys())))
    _p(f"[smoke] input_ids {tuple(batch['input_ids'].shape)} "
       f"abs_sent_idx={int(batch['abstract_sent_idx'].max())}")
    # Pin the released collator contract (multivers/data_train.py:73-78):
    #   - abstract_sent_idx / rationale / rationale_sets are [B, n_sents], and the
    #     batch=1 run used to hide that the old port sized the first to [B, n_tok].
    #   - abstract_sent_idx pads with 0; rationale / rationale_sets pad with -1.
    #   - weight / rationale_mask are per-instance scalars -> [B].
    n_sents = batch["n_sents"][0]
    _p(f"[smoke] rationale {tuple(batch['rationale'].shape)} "
       f"sets {tuple(batch['rationale_sets'].shape)} n_sents={n_sents}")
    _p(f"[smoke] weight {tuple(batch['weight'].shape)} "
       f"rationale_mask {tuple(batch['rationale_mask'].shape)}")
    assert batch["rationale"].shape == (1, n_sents), batch["rationale"].shape
    assert batch["rationale_sets"].shape == (1, n_sents), batch["rationale_sets"].shape
    assert batch["abstract_sent_idx"].shape == (1, n_sents), batch["abstract_sent_idx"].shape
    assert batch["weight"].shape == (1,), batch["weight"].shape
    assert batch["rationale_mask"].shape == (1,), batch["rationale_mask"].shape
    # Padding-value contract can only be observed when a row is actually padded,
    # which needs B>=2 (checked below); at B=1 there is nothing to pad.

    _p("[smoke] ===== ckpt load =====")
    abs_ckpt = str(Path(args.starting_checkpoint).resolve())
    _p(f"[smoke] starting_checkpoint abs = {abs_ckpt}")
    try:
        model = MultiVerSModel(
            rationale_weight=0.0,
            num_labels=3,
            label_threshold=None,
            rationale_threshold=0.5,
            encoder_name=args.encoder_name,
            longformer_science_ckpt=str(Path(args.longformer_science_ckpt).resolve()),
            starting_checkpoint=abs_ckpt,
            max_length=args.max_length,
        )
    except Exception:
        _p("[smoke] FATAL model construction failed:")
        traceback.print_exc()
        return 3

    # Where did the label/rationale heads come from? Compare a head weight to the
    # ckpt value to prove the remap actually landed (not just "no error").
    raw = safe_torch_load(abs_ckpt, map_location="cpu")
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    remapped, dropped = MultiVerSModel.remap_state_dict(sd)
    _p(f"[smoke] remap: in={len(sd)} out={len(remapped)} dropped_ff={len(dropped)}")
    _p(f"[smoke] dropped sample: {dropped[:3]}")
    for probe in ("label_classifier.0.weight", "rationale_classifier.0.weight",
                  "label_classifier.3.weight", "rationale_classifier.3.weight"):
        if probe in remapped:
            ck = remapped[probe]
            cur = dict(model.named_parameters()).get(probe)
            if cur is not None:
                same = torch.allclose(ck.float(), cur.detach().cpu().float())
                _p(f"[smoke] {probe}: ckpt{tuple(ck.shape)} model{tuple(cur.shape)} match={same}")
        else:
            _p(f"[smoke] {probe}: NOT in remapped ckpt")

    model = model.to(device)
    model.train()

    _p("[smoke] ===== one fwd/bwd/step =====")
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
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    opt.zero_grad(set_to_none=True)
    try:
        out = model(tokenized, gidx, rationale_sents=b["rationale_sets"],
                    claim_sent_idx=batch["claim_sent_idx"].to(device))
        _p(f"[smoke] out keys {sorted(out.keys())}")
        _p(f"[smoke] predicted_labels {tuple(out['predicted_labels'].shape)}")
        _p(f"[smoke] label_probs      {tuple(out['label_probs'].shape)}")
        _p(f"[smoke] label_logits     {tuple(out['label_logits'].shape)}")
        _p(f"[smoke] rationale_probs  {tuple(out['rationale_probs'].shape)} "
           f"(expect [B, n_sents], n_sents={int((batch['abstract_sent_idx']>=0).sum(dim=1).max())})")
        loss, label_loss, rationale_loss = model.compute_loss(out, b)
        _p(f"[smoke] loss={float(loss.detach()):.6f} label_loss={float(label_loss.detach()):.6f} "
           f"rationale_loss={float(rationale_loss.detach()):.6f}")
        _p(f"[smoke] loss finite = {torch.isfinite(loss).item()}")
        loss.backward()
        gnorm = sum(float(p.grad.norm()) ** 2 for p in model.parameters()
                    if p.grad is not None) ** 0.5
        _p(f"[smoke] grad_norm = {gnorm:.6f}")
        opt.step()
    except Exception:
        _p("[smoke] FATAL forward/backward/step failed:")
        traceback.print_exc()
        return 4

    # Decode path (exercises ci_model.decode + ci_metrics LABEL_LOOKUP). The
    # released `decode` unbatches the batch itself; it must not need a separate
    # `instances` key, so a failure here is a real port bug, not a warning.
    dec = model.decode(out, batch)
    _p(f"[smoke] decode ok: {len(dec)} prediction(s); "
       f"first label={dec[0]['predicted_label']} "
       f"rationale_len={len(dec[0]['predicted_rationale'])}")
    assert dec[0]["predicted_label"] in LABEL_LOOKUP.values()

    # --- batch=2 contract check -------------------------------------------
    # A batch of 1 cannot detect a weight/rationale_mask shape error: with B=1 a
    # [B, n] broadcast and a [B] scalar behave alike. This repeats the forward,
    # loss and metrics at B=2 so an accidental [B, n] weight would surface as a
    # shape assertion, and it exercises `SciFactMetrics.update(out, batch)` --
    # the eval contract (raw forward output, not the decoded list).
    if len(ds) >= 2:
        _p("[smoke] ===== batch=2 contract check =====")
        batch2 = collate([ds[0], ds[1]])
        n2 = int(max(batch2["n_sents"]))
        _p(f"[smoke] batch2 in={tuple(batch2['input_ids'].shape)} "
           f"rationale={tuple(batch2['rationale'].shape)} "
           f"weight={tuple(batch2['weight'].shape)} "
           f"rationale_mask={tuple(batch2['rationale_mask'].shape)}")
        assert batch2["weight"].shape == (2,), batch2["weight"].shape
        assert batch2["rationale_mask"].shape == (2,), batch2["rationale_mask"].shape
        assert batch2["rationale"].shape == (2, n2), batch2["rationale"].shape
        assert batch2["rationale_sets"].shape == (2, n2), batch2["rationale_sets"].shape
        # Proof that the two sentence fields carry the released padding value and
        # that the per-row loss mask (`target > -1`) actually excludes padding.
        # Only assert what is guaranteed: columns beyond a row's own sentence count
        # are padding. `abstract_sent_idx` pads with 0 (line above), so a padded
        # column must be one of these. This is the case a batch of 1 could not show.
        for bi, s_i in enumerate(batch2["n_sents"]):
            for j in range(s_i, n2):
                assert float(batch2["rationale"][bi, j]) == -1.0, (bi, j)
                assert int(batch2["rationale_sets"][bi, j]) == -1, (bi, j)
                assert int(batch2["abstract_sent_idx"][bi, j]) == 0, (bi, j)
        assert int((batch2["rationale"] > -1).sum()) == sum(batch2["n_sents"]), "pad leaked into loss mask"
        tok2 = {k: v.to(device) for k, v in batch2.items()
                if k in ("input_ids", "attention_mask", "global_attention_mask")}
        b2 = {
            "label": batch2["label"].to(device),
            "rationale": batch2["rationale"].to(device),
            "rationale_sets": batch2["rationale_sets"].to(device),
            "rationale_mask": batch2["rationale_mask"].to(device),
            "weight": batch2["weight"].to(device),
            "claim_sent_idx": batch2["claim_sent_idx"].to(device),
        }
        with torch.no_grad():
            out2 = model(tok2, batch2["abstract_sent_idx"].to(device),
                         rationale_sents=b2["rationale_sets"],
                         claim_sent_idx=b2["claim_sent_idx"])
        loss2, ll2, rl2 = model.compute_loss(out2, b2)
        _p(f"[smoke] batch2 loss={float(loss2):.6f} finite={torch.isfinite(loss2).item()}")
        assert torch.isfinite(loss2)
        m = SciFactMetrics()
        # Same device convention as `ci_train.evaluate`: accumulators are CPU, so
        # the forward output is detached to CPU (the port's deviation #2 from PL).
        m.update({k: v.detach().cpu() for k, v in out2.items()}, batch2)
        met = m.compute()
        _p(f"[smoke] SciFactMetrics.update(out,batch) ok: "
           f"label_accuracy={met['label_accuracy']:.4f} counts={m.counts()['total_label']}")
        dec2 = model.decode(out2, batch2)
        assert len(dec2) == 2, len(dec2)
        _p(f"[smoke] decode batch2 ok: {len(dec2)} preds "
           f"labels={[d['predicted_label'] for d in dec2]}")

    _p("[smoke] SMOKE_OK_MARKER")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
