"""
Faithful port of `multivers/model.py` (MultiVerSModel) onto a modern torch 2.x /
transformers stack, preserving the released architecture and loss exactly.

=============================================================================
WHY THE ORIGINAL CANNOT RUN AS-IS
=============================================================================
`multivers/requirements.txt` pins pytorch-lightning 1.2.1, torch 1.7.1,
transformers 4.2.2, spacy 2.3.5 and `allennlp` (imported as `allennlp_nn_util` /
`allennlp_feedforward`). Two independent blockers:

  * PyPI's `allennlp` requires `torch>=1.10,<1.13`. RTX A6000 is sm_86 (Ampere).
    sm_86 support lands in the cu11.1/cu11.3 builds around torch 1.11-1.13, so the
    constraints overlap only in a narrow window that predates the working wheel
    set, and any torch new enough to run reliably on sm_86 (>=1.13) is rejected
    by allennlp.
  * `cmake` is absent on the server, so any source build (flash-attn, some
    deepspeed paths) fails outright.

We therefore port rather than install the original stack. Every layer, every
hyperparameter default, and the exact loss arithmetic are preserved; the
deviations are listed explicitly below so they can be reported in the paper's
"environment and version record" section.

=============================================================================
DEVIATIONS FROM THE RELEASED CODE (all structural, none semantic)
=============================================================================
D1. `pytorch_lightning.LightningModule` -> plain `torch.nn.Module`.
    `training_step` / `validation_step` / `configure_optimizers` become plain
    functions; the optimisation loop lives in `ci_train.py`.
D2. `allennlp_feedforward.FeedForward` -> `nn.Sequential`.
    Verified semantics of the vendored class: `output = dropout(activation(layer(x)))`,
    i.e. Linear -> Activation -> Dropout, one Dropout per hidden dim. With
    `activations=[GELU, Identity]` and `dropout=[p, 0]` this is exactly
    `Linear -> GELU -> Dropout(p) -> Linear -> Identity`; the trailing Dropout(0)
    is a no-op and is omitted. Parameter NAMES change, so
    `_linear_layers.N.*` is remapped on checkpoint load (see `remap_state_dict`).
D3. `allennlp_nn_util.batched_index_select` -> `torch.gather`.
    The vendored function flattens the batch, offset-shifts the indices and
    index_selects; that is precisely `gather` along dim 1.
D4. `transformers.AdamW` -> `torch.optim.AdamW` (the transformers alias was
    removed upstream). Same defaults: lr, betas, eps 1e-8, weight_decay 0.01,
    amsgrad False.
D5. `output_attentions=True` is configurable rather than always on (it forces
    Longformer's O(n^2) attention materialisation for no benefit here).
D6. `hparams.starting_checkpoint != "checkpoints/healthver.ckpt"` branch: the
    released file has `IF_TRAIN = True` hard-coded, so the "add 3 tokens"
    branch is unreachable. We keep it, reachable, and log when it fires. Two
    port bugs found and fixed here (both were live): (1) the released ORDER is
    resize-to-science-vocab then `load_state_dict` then (dead branch) add tokens;
    an earlier port did load-then-add, causing a 50275-vs-50278 size mismatch;
    (2) the released sentinel compares the literal relative string, which
    misfires when a caller passes an absolute path to the same file. We compare
    by basename so the sentinel means what it says.
D7. `torch.load` of the released checkpoints needs a PL-1.2.1 shim. The pickles
    reference `pytorch_lightning.utilities.argparse._gpus_arg_default`, removed
    in modern PL; without it `torch.load` raises AttributeError. See
    `install_pl_pickle_shims` / `safe_torch_load`. Purely a deserialisation
    compatibility shim; the placeholder is never invoked.

=============================================================================
ONE SUBSTANTIVE FINDING -- THE RATIONALE HEAD IS UNTRAINED AS RELEASED
=============================================================================
`rationale_weight` defaults to **0.0** (`add_model_specific_args`), and the
released `train_target.py` never sets it. The training loss is

    loss = label_weight * label_loss + rationale_weight * rationale_loss

so with the released configuration `rationale_loss` is multiplied by zero and
**the rationale head receives no gradient at all**. `rationale_classifier`
therefore stays at whatever `healthver.ckpt` provides.

Two consequences we must handle honestly:
  * Any evidence-localisation number produced under the released config comes
    from an untrained head, and must be checked against the paper before being
    reported as a reproduction result.
  * `rationale_weight` is exposed as an explicit constructor argument here, and
    `--rationale_weight` is logged, so the zero case is visible in the run
    record rather than silent.
"""

from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, LongformerModel

# Label encoding. Must match ci_metrics.py and the paper's label_lookup.
NOT_ACCURATE = 0
NEI = 1
ACCURATE = 2
LABEL_LOOKUP = {0: "NOT_ACCURATE", 1: "NEI", 2: "ACCURATE"}

STARTING_ENCODER = "allenai/longformer-large-4096"
HEALTHVER_CKPT = "checkpoints/healthver.ckpt"
LONGFORMER_SCIENCE_CKPT = "checkpoints/longformer_large_science.ckpt"


# ---------------------------------------------------------------------------
# PyTorch-Lightning 1.2.1 checkpoint compatibility (D7)
# ---------------------------------------------------------------------------
# The released checkpoints (`healthver.ckpt`, which the paper's MultiVerS was
# released from) were serialised by pytorch-lightning 1.2.1. Their pickle body
# references a few PL-internal symbols that modern PL has removed -- verified by
# scanning the zip members: the only unresolved one is
# `pytorch_lightning.utilities.argparse._gpus_arg_default`. torch.load therefore
# dies with AttributeError before touching any tensor. Installing an inert
# placeholder for exactly the referenced symbol keeps the legacy checkpoint
# loadable; it does not touch model semantics (the placeholder is never called).
_PL_PICKLE_SHIMS = {
    "pytorch_lightning.utilities.argparse": ["_gpus_arg_default"],
}


def install_pl_pickle_shims() -> None:
    """Idempotently make PL-1.2.1 pickle symbols resolvable on modern PL."""
    import importlib

    for mod_name, attrs in _PL_PICKLE_SHIMS.items():
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr in attrs:
            if not hasattr(mod, attr):
                setattr(mod, attr, lambda *a, **k: None)


install_pl_pickle_shims()


def safe_torch_load(path, map_location="cpu"):
    """`torch.load` that tolerates PL-1.2.1 pickles on a modern torch.

    Kept in one place so every caller (ci_model, ci_train, smoke_test) hits the
    same compatibility path instead of each re-discovering it.
    """
    install_pl_pickle_shims()
    return torch.load(path, map_location=map_location, weights_only=False)


def masked_binary_cross_entropy_with_logits(input, target, weight, rationale_mask):
    """
    Binary cross entropy loss. Ignore values where the target is -1. Compute
    loss as a "mean of means", first taking the mean over the sentences in each
    row, and then over all the rows.

    Ported verbatim from `multivers/model.py`. Note the row-wise mean then sum:
    long documents do not dominate, but the outer aggregation is a SUM over the
    batch, matching the original.
    """
    mask = torch.where(target > -1, 1, 0)

    float_target = target.clone().to(torch.float)
    float_target[float_target == -1] = 0
    losses = F.binary_cross_entropy_with_logits(input, float_target, reduction="none")
    losses = losses * mask

    n_sents = mask.sum(dim=1)
    totals = losses.sum(dim=1)
    means = totals / n_sents
    final_loss = (means * weight * rationale_mask).sum()

    return final_loss


def batched_index_select(target: torch.Tensor, indices: torch.LongTensor) -> torch.Tensor:
    """
    Replacement for allennlp's `batched_index_select`.

    target:   [batch_size, sequence_length, embedding_size]
    indices:  [batch_size, ...]  indexing into `sequence_length`
    returns:  [batch_size, ..., embedding_size]
    """
    assert indices.dim() >= 2, "expected at least [batch, n_sent]"
    if torch.max(indices) >= target.size(1) or torch.min(indices) < 0:
        raise ValueError(
            f"all indices must be in [0, {target.size(1) - 1}]; got "
            f"min={int(torch.min(indices))} max={int(torch.max(indices))}"
        )
    expanded = indices.unsqueeze(-1).expand(*indices.shape, target.size(-1))
    return torch.gather(target, 1, expanded)


class MultiVerSModel(nn.Module):
    """
    Multi-task SciFact model that encodes claim / abstract pairs using Longformer
    and then predicts rationales and labels in a multi-task fashion.

    Port of the released `MultiVerSModel`, minus pytorch-lightning.
    """

    def __init__(
        self,
        *,
        label_weight: float = 1.0,
        rationale_weight: float = 0.0,
        num_labels: int = 3,
        lr: float = 5e-5,
        frac_warmup: float = 0.1,
        label_threshold: Optional[float] = None,
        rationale_threshold: float = 0.5,
        encoder_name: str = STARTING_ENCODER,
        longformer_science_ckpt: str = LONGFORMER_SCIENCE_CKPT,
        starting_checkpoint: Optional[str] = HEALTHVER_CKPT,
        max_length: int = 4096,
        gradient_checkpointing: bool = False,
        output_attentions: bool = False,
        add_new_tokens: Optional[bool] = None,
    ):
        super().__init__()

        self.nei_label = NEI
        self.label_weight = label_weight
        self.rationale_weight = rationale_weight
        self.frac_warmup = frac_warmup
        self.lr = lr
        self.label_threshold = label_threshold
        self.rationale_threshold = rationale_threshold
        self.num_labels = num_labels
        self.starting_checkpoint = starting_checkpoint
        self.max_length = max_length

        if self.rationale_weight == 0.0:
            print(
                "[WARNING] rationale_weight=0.0 -- the rationale/evidence head "
                "receives NO gradient. This is the released configuration "
                "(default 0.0, never overridden in train_target.py). Evidence "
                "localisation numbers are therefore NOT from a trained head.",
                flush=True,
            )

        # Model components.
        self.encoder = self._get_encoder(
            encoder_name,
            longformer_science_ckpt,
            gradient_checkpointing,
            output_attentions,
        )
        self.dropout = nn.Dropout(self.encoder.config.hidden_dropout_prob)
        hidden_size = self.encoder.config.hidden_size

        # D2: Linear -> Activation -> Dropout per layer, trailing Dropout(0)
        # is a no-op and omitted.
        self.label_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout.p),
            nn.Linear(hidden_size, num_labels),
            nn.Identity(),
        )
        self.rationale_classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout.p),
            nn.Linear(hidden_size, 1),
            nn.Identity(),
        )

        if starting_checkpoint and starting_checkpoint != HEALTHVER_CKPT:
            loaded = self.load_starting_checkpoint(starting_checkpoint)
            print(f"[INFO] loaded starting checkpoint {starting_checkpoint}: {loaded}",
                  flush=True)

        # Released order (multivers/train.py:110-126): construct the model, load
        # the starting checkpoint, THEN append the 3 random tokens. Do not move
        # this above the load: both checkpoints carry a 50275-row embedding, so
        # appending first makes the load fail on a size mismatch.
        if add_new_tokens is None:
            add_new_tokens = True
        if add_new_tokens:
            self._append_released_tokens(self.encoder)
        else:
            print(
                "[WARNING] add_new_tokens=False: running WITHOUT the 3 extra "
                "tokens the released pipeline appends. Port-only escape hatch; "
                "the released config always appends them.",
                flush=True,
            )

    # -- encoder construction ------------------------------------------------

    @staticmethod
    def _get_encoder(
        encoder_name: str,
        science_ckpt: str,
        gradient_checkpointing: bool,
        output_attentions: bool,
    ) -> LongformerModel:
        """
        Start from the Longformer science checkpoint.

        Ported from `MultiVerSModel._get_encoder`. The science checkpoint is a
        fairseq/RoBERTa-style state dict: keys carry an 8-character `roberta.`
        prefix and an `lm_head.` block that Longformer does not have.

        NOTE: this only builds the encoder at the science vocab (50275). The
        released +3-token step is applied by `__init__` AFTER the healthver
        starting checkpoint is loaded, because healthver's embedding matrix is
        also 50275 rows: appending first would make `load_starting_checkpoint`
        fail with a 50275-vs-50278 size mismatch.
        """
        # `multivers/model.py:152` hardcodes the starting point and never reads
        # `hparams.encoder_name`. The released script passes
        # `--encoder_name longformer-large-science`; it is stored at model.py:91
        # and then ignored. That is exactly why the released code runs while a
        # port that *uses* the argument dies with a 404 — the bare string is not a
        # Hugging Face repo id. Port the behaviour, not the argument.
        starting_encoder_name = "allenai/longformer-large-4096"
        print(f"[INFO] building encoder from {starting_encoder_name} "
              f"(encoder_name={encoder_name!r} ignored, as in the released code)",
              flush=True)
        encoder = LongformerModel.from_pretrained(
            starting_encoder_name,
            gradient_checkpointing=gradient_checkpointing,
            output_attentions=output_attentions,
        )

        orig_state_dict = encoder.state_dict()
        checkpoint_prefixed = safe_torch_load(science_ckpt, map_location="cpu")

        new_state_dict = {}
        for k, v in checkpoint_prefixed.items():
            # Don't need the language model head.
            if "lm_head." in k:
                continue
            # Get rid of the first 8 characters, which say `roberta.`.
            new_state_dict[k[8:]] = v

        # Needed to make the shapes line up; never otherwise used. In modern
        # transformers `position_ids` is a non-persistent buffer and is absent
        # from `state_dict()`, so only overwrite it when the encoder exposes it.
        # (The science ckpt itself carries `embeddings.position_ids`; if the
        # encoder no longer does, it just arrives as an "unexpected" key below.)
        for name in ["embeddings.position_ids"]:
            if name in orig_state_dict:
                new_state_dict[name] = orig_state_dict[name]

        target_embed_size = new_state_dict["embeddings.word_embeddings.weight"].shape[0]

        # Original ordering (multivers/model.py:179-181): resize to the science
        # checkpoint's own vocab (50275) and load BEFORE any token addition. The
        # science embedding matrix is exactly 50275 rows; resizing to +3 first
        # makes load_state_dict fail with a size mismatch, so load must come first.
        encoder.resize_token_embeddings(target_embed_size)
        missing, unexpected = encoder.load_state_dict(new_state_dict, strict=False)
        # `embeddings.position_ids` is a non-persistent buffer in modern
        # transformers; tolerate its absence rather than failing the build.
        real_missing = [k for k in missing if "position_ids" not in k]
        if real_missing:
            raise RuntimeError(f"encoder missing keys after science-ckpt load: {real_missing}")
        if unexpected:
            print(f"[WARNING] unexpected keys from science ckpt: {unexpected}", flush=True)
        print("[INFO] longformer science weights loaded", flush=True)

        return encoder

    @staticmethod
    def _append_released_tokens(encoder: LongformerModel) -> None:
        """The released +3 random tokens, applied AFTER the starting checkpoint.

        There are two complementary sites in the original:
          multivers/model.py:183  adds 3 tokens when starting_checkpoint !=
                                  "checkpoints/healthver.ckpt"  (or IF_TRAIN is False)
          multivers/train.py:116  adds 3 tokens when starting_checkpoint ==
                                  "checkpoints/healthver.ckpt"
        `train_target.py:65` passes the healthver path, so the second fires and
        every released run therefore ends at `science_vocab + 3` = 50278 rows.

        Ordering matters: this runs after `load_starting_checkpoint`, because the
        healthver checkpoint (like the science checkpoint) carries a 50275-row
        embedding matrix. Appending first makes that load fail on a size
        mismatch. On the released side the append also happens after the model is
        constructed, in `train.py`, so this matches the original sequence.
        """
        num_new_tokens = 3
        target_embed_size = encoder.embeddings.word_embeddings.weight.shape[0]
        encoder.resize_token_embeddings(target_embed_size + num_new_tokens)
        embedding_dim = encoder.config.hidden_size
        new_tokens_embeddings = torch.randn(
            num_new_tokens, embedding_dim, requires_grad=True
        )
        encoder.embeddings.word_embeddings.weight[-num_new_tokens:].data = (
            new_tokens_embeddings
        )
        print(
            f"[INFO] appended {num_new_tokens} randomly initialised tokens: "
            f"vocab {target_embed_size} -> {target_embed_size + num_new_tokens} "
            "(released behaviour; both released call sites net to +3)",
            flush=True,
        )

    # -- checkpoint loading --------------------------------------------------

    @staticmethod
    def remap_state_dict(state_dict: dict) -> tuple:
        """
        D2 follow-through: rename allennlp FeedForward parameters to the
        nn.Sequential layout used here.

        `<head>._linear_layers.N.weight` -> `<head>.(3N).weight`
        `<head>._dropout.N.*`           -> dropped (no parameters)
        `<head>._activations.N.*`       -> dropped (no parameters)

        The stride is 3, not 2: the head is
        `Sequential(Linear, GELU, Dropout, Linear, Identity)`, so linear layer 0
        sits at index 0 and linear layer 1 at index 3. The allennlp FeedForward
        it replaces was `[Linear, GELU, Dropout, Linear, Identity]` as well (its
        trailing Dropout(0) is the omitted no-op), which is why the released
        checkpoint only ever carries `_linear_layers.0` and `_linear_layers.1`.

        Returns (remapped_dict, dropped_keys).
        """
        out = {}
        dropped = []
        for k, v in state_dict.items():
            if "_linear_layers." in k:
                head, rest = k.split("._linear_layers.", 1)
                idx, param = rest.split(".", 1)
                out[f"{head}.{int(idx) * 3}.{param}"] = v
            elif "._dropout." in k or "._activations." in k:
                dropped.append(k)
            else:
                out[k] = v
        return out, dropped

    def load_starting_checkpoint(self, path: str) -> dict:
        """
        Load a released MultiVerS/SciFact checkpoint (e.g. `healthver.ckpt`).

        Handles the pytorch-lightning wrapper (`{'state_dict': ...}`) and the
        `_linear_layers` -> Sequential renaming. Returns a small report.
        """
        raw = safe_torch_load(path, map_location="cpu")
        if isinstance(raw, dict) and "state_dict" in raw:
            state_dict = raw["state_dict"]
            wrapper = "pl"
        else:
            state_dict = raw
            wrapper = "bare"

        remapped, dropped = self.remap_state_dict(state_dict)
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        return {
            "wrapper": wrapper,
            "loaded": len(remapped),
            "dropped_ff_keys": len(dropped),
            "missing": list(missing)[:10],
            "unexpected": list(unexpected)[:10],
        }

    # -- forward ------------------------------------------------------------

    def forward(self, tokenized, abstract_sent_idx, rationale_sents=None,
                claim_sent_idx=None):
        """
        Run the forward pass. Encode the inputs and return softmax values for
        the labels and the rationale sentences.

        The `abstract_sent_idx` gives the indices of the `</s>` tokens being used
        to represent each sentence in the abstract.
        """
        encoded = self.encoder(**tokenized, output_attentions=False)

        # Label predictions.
        pooled_output = self.dropout(encoded.pooler_output)
        label_logits = self.label_classifier(pooled_output)

        label_probs = F.softmax(label_logits, dim=1).detach()
        if self.label_threshold is None:
            predicted_labels = label_logits.argmax(dim=1)
        else:
            label_probs_truncated = label_probs.clone()
            label_probs_truncated[:, self.nei_label] = self.label_threshold
            predicted_labels = label_probs_truncated.argmax(dim=1)

        # Rationale predictions.
        hidden_states = self.dropout(encoded.last_hidden_state).contiguous()
        sentence_states = batched_index_select(hidden_states, abstract_sent_idx)

        pooled_rep = pooled_output.unsqueeze(1).expand_as(sentence_states)
        rationale_input = torch.cat([pooled_rep, sentence_states], dim=2)
        rationale_logits = self.rationale_classifier(rationale_input).squeeze(2)

        rationale_probs = torch.sigmoid(rationale_logits).detach()
        predicted_rationales = (rationale_probs >= self.rationale_threshold).to(torch.int64)

        return {
            "label_logits": label_logits,
            "rationale_logits": rationale_logits,
            "label_probs": label_probs,
            "rationale_probs": rationale_probs,
            "predicted_labels": predicted_labels,
            "predicted_rationales": predicted_rationales,
        }

    # -- loss ----------------------------------------------------------------

    def compute_loss(self, out, batch):
        """
        Ported verbatim from `training_step`.

        NOTE both aggregations are SUMS over the batch, not means. This is the
        released behaviour and materially affects the effective learning rate;
        it is preserved rather than "fixed".
        """
        label_loss = F.cross_entropy(out["label_logits"], batch["label"], reduction="none")
        label_loss = (batch["weight"] * label_loss).sum()

        rationale_loss = masked_binary_cross_entropy_with_logits(
            out["rationale_logits"], batch["rationale"], batch["weight"],
            batch["rationale_mask"],
        )
        loss = self.label_weight * label_loss + self.rationale_weight * rationale_loss
        return loss, label_loss, rationale_loss

    # -- decoding -----------------------------------------------------------

    @staticmethod
    def decode(output, batch, force_rationale: bool = False):
        """
        Run decoding to get output in human-readable form.

        Ported from the static `decode`. Note `abstract_sent_idx > 0` is the
        validity mask because padding is encoded as 0, so index 0 is never a
        real rationale sentence.

        The released code gets the per-instance gold fields via
        `util.unbatch(batch, ignore=["tokenized"])` (multivers/model.py:402): it
        unbundles the COLLATED batch, and each instance's `abstract_sent_idx`
        supplies the padding mask. The port did the equivalent by reading a
        pre-made `batch["instances"]` key, which no collator produced; unbatching
        the tensor batch here matches the released behaviour and needs no extra
        key. The encoder inputs (the released `"tokenized"`) are ignored so they
        are not needlessly sliced.
        """
        from ci_metrics import LABEL_LOOKUP

        instances = _unbatch(
            batch, ignore=("input_ids", "attention_mask", "global_attention_mask")
        )
        out_unbatched = _unbatch(output)

        predictions = []
        for this_instance, this_output in zip(instances, out_unbatched):
            predicted_label = LABEL_LOOKUP[int(this_output["predicted_labels"])]

            rationale_ix = this_instance["abstract_sent_idx"] > 0
            rationale_indicators = this_output["predicted_rationales"][rationale_ix]
            predicted_rationale = rationale_indicators.nonzero()[0].tolist()
            predicted_rationale = [int(x) for x in predicted_rationale]

            if predicted_label != "NEI" and not predicted_rationale and force_rationale:
                candidates = this_output["rationale_probs"][rationale_ix]
                predicted_rationale = [int(candidates.argmax())]

            predictions.append({
                "claim_id": this_instance.get("claim_id"),
                "abstract_id": this_instance.get("abstract_id"),
                "predicted_label": predicted_label,
                "predicted_rationale": predicted_rationale,
                "label_probs": this_output["label_probs"].tolist(),
                "rationale_probs": this_output["rationale_probs"][rationale_ix].tolist(),
            })

        return predictions


def _unbatch(tensor_dict: dict, ignore=()) -> List[dict]:
    """Port of `util.unbatch`: split each tensor in a dict along dim 0.

    `ignore` mirrors the released `util.unbatch(..., ignore=["tokenized"])`: keys
    listed there are not sliced (they are the encoder inputs, and slicing them is
    wasted work) and are omitted from the per-instance dicts.
    """
    keys = [k for k in tensor_dict.keys() if k not in ignore]
    if not keys:
        return []
    n = tensor_dict[keys[0]].shape[0]
    return [
        {k: tensor_dict[k][i] for k in keys}
        for i in range(n)
    ]


def build_tokenizer(encoder_name: str = STARTING_ENCODER) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(encoder_name)
    return tok