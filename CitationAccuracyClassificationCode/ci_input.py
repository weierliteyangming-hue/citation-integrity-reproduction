"""Faithful port of the released input construction.

Source of truth: `multivers/data_train.py` lines 163-235 (`_tensorize` and
`_tokenize_longformer`) and lines 294-323 (`_get_global_attention_mask`,
`_get_abstract_sent_tokens`, `_get_claim_sent_tokens`).

Everything here is a behaviour-preserving port. The one deliberate change is
that samples which exceed the encoder window return `None` *and are counted*, so
the caller can report the drop rate. The released code drops them with a
`print("remove it")` and returns `{}`, which makes the drop invisible. Since the
evaluation set is nominally 606 instances but every configuration loses a
different number of them, reporting the drop count is required to make the
numbers comparable at all.

Separation note: this module only encodes. It holds no training logic and no
metrics, so the training driver in `ci_train.py` stays readable.

Why the window check must stay explicit
---------------------------------------
`tokenizer(...)` is called with truncation off, exactly as in the original. If
truncation were enabled at 4096 the tail sentences would vanish but
`abstract_sent_idx` is built from `</s>` positions, so `len(abstract_sent_idx)
!= len(sentences)` and the assert fires. The original therefore relies on
detecting over-long input and dropping the sample rather than truncating it. We
keep that behaviour and count it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

#: `allenai/longformer-large-4096` is RoBERTa-based.
NEG_INF = -10000  # Longformer uses -10000, not torch.finfo.min, for local attention


@dataclass
class EncodeStats:
    """Bookkeeping the released code threw away."""

    n_seen: int = 0
    n_dropped_overlong: int = 0

    @property
    def drop_rate(self) -> float:
        return self.n_dropped_overlong / self.n_seen if self.n_seen else 0.0

    def summary(self) -> str:
        return (
            "encoded %d, dropped %d over-long (%.2f%%)"
            % (self.n_seen, self.n_dropped_overlong, 100.0 * self.drop_rate)
        )


def groups_from_flat(rationale_ids: Sequence[int]) -> List[List[int]]:
    """Recover per-group sentence indices from the flat group-id vector.

    `ci_data` stores `rationale_ids`: one int per sentence, `0` for
    non-evidence and a distinct positive int per gold evidence group. The
    original built this vector the other way round — iterating the list of
    evidence index-lists and stamping 1, 2, 3... into a zero vector — so
    ordering by id value recovers exactly the original group order.
    """
    order: List[int] = []
    for v in rationale_ids:
        if v and v not in order:
            order.append(v)
    return [
        [i for i, v in enumerate(rationale_ids) if v == gid]
        for gid in order
    ]


class Featurizer:
    """Mirrors `EvidenceDataset._tensorize` / `_tokenize_longformer`."""

    def __init__(self, tokenizer, label_lookup: Dict[str, int], max_length: int = 4096):
        self.tok = tokenizer
        self.label_lookup = label_lookup
        self.max_length = max_length
        if tokenizer.eos_token_id is None or tokenizer.bos_token_id is None:
            raise ValueError("tokenizer needs both bos and eos tokens")
        self.stats = EncodeStats()

    # -- released helpers, ported verbatim ---------------------------------

    def _global_attention_mask(self, input_ids: Sequence[int]) -> List[int]:
        """All special tokens, plus every token before the first </s>."""
        first_eos = input_ids.index(self.tok.eos_token_id)
        return [
            1 if (t in (self.tok.bos_token_id, self.tok.eos_token_id) or i < first_eos) else 0
            for i, t in enumerate(input_ids)
        ]

    def _abstract_sent_idx(self, input_ids: Sequence[int], title: Optional[str]) -> List[int]:
        """Token index of the </s> closing each cited sentence."""
        eos_idx = [i for i, t in enumerate(input_ids) if t == self.tok.eos_token_id]
        # No title: the first </s> is the claim/cited-text separator. With a
        # title, the first two are the claim separator and the title.
        return eos_idx[1 if title is None else 2:]

    # -- the main entry point ---------------------------------------------

    def encode(
        self,
        claim: str,
        sentences: Sequence[str],
        label_name: str,
        rationale_ids: Sequence[int],
        title: Optional[str] = None,
    ) -> Optional[Dict]:
        """Return one encoded example, or `None` if it exceeds the window.

        `label_name` must be a key of `label_lookup`. `rationale_ids` is ignored
        when the label is NEI: the original writes an all-zero rationale vector
        for NEI regardless of what the annotation carries, and
        `ci_data` surfaces the two IRRELEVANT instances that do carry evidence
        so they are visible rather than silently discarded.
        """
        self.stats.n_seen += 1

        eos = self.tok.eos_token
        cited_text = eos.join(sentences)
        if title is not None:
            cited_text = title + eos + cited_text

        enc = self.tok(claim + eos + cited_text, truncation=False)
        input_ids = enc["input_ids"]
        if len(input_ids) > self.max_length:
            self.stats.n_dropped_overlong += 1
            return None

        label_code = self.label_lookup[label_name]
        if label_code != self.label_lookup["NOT ENOUGH INFO"]:
            groups = groups_from_flat(rationale_ids)
            rationale_sets = [0] * len(sentences)
            for gid, idxs in enumerate(groups, start=1):
                for i in idxs:
                    if i < len(rationale_sets):
                        rationale_sets[i] = gid
        else:
            # NEI: no sentence is evidence, by definition of the original code.
            rationale_sets = [0] * len(sentences)

        abstract_sent_idx = self._abstract_sent_idx(input_ids, title)
        if len(abstract_sent_idx) != len(sentences):
            # The original asserts here. We raise instead of silently dropping,
            # because here it means an input-construction bug, not a long doc.
            raise AssertionError(
                "abstract_sent_idx has %d entries for %d sentences"
                % (len(abstract_sent_idx), len(sentences))
            )

        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"],
            "global_attention_mask": self._global_attention_mask(input_ids),
            "abstract_sent_idx": abstract_sent_idx,
            "claim_sent_idx": input_ids.index(self.tok.eos_token_id),
            "label": label_code,
            "rationale": [1 if v else 0 for v in rationale_sets],
            "rationale_sets": rationale_sets,
        }


def collate(batch: List[Dict], pad_id: int, n_labels: int = 3) -> Dict[str, "object"]:
    """Pad a batch, exactly as the released `SciFactCollator.__call__`.

    Source of truth: `multivers/data_train.py:60-126`. The released collator pads
    each field to that field's OWN maximum length (its `_pad(xxs, pad_value)`
    helper), not to a shared token length. Concretely:

      - `input_ids` / `attention_mask` / `global_attention_mask` are padded to the
        longest token sequence, with `pad_token_id / 0 / 0` (data_train.py:100-104).
      - `abstract_sent_idx` is padded to the longest sentence list with **0**
        (data_train.py:73). The comment at data_train.py:64-66 states the reason:
        "Set missing values to 0 for `abstract_sent_idx` instead of -1 because
        it's going to be used as an input to `batched_index_select`". Position 0 is
        the BOS token, so a real `</s>` sentence index is always >= 1; both
        `ci_model.decode` and the released `decode` therefore use
        `abstract_sent_idx > 0` as the validity mask.
      - `rationale` and `rationale_sets` are padded to the longest sentence list
        with **-1** (data_train.py:75-76). Those pads must stay negative:
        `masked_binary_cross_entropy_with_logits` computes `mask = target > -1`
        (ci_model.py, multivers/model.py:33), so the -1 pad is what removes padded
        sentences from the per-row loss mean. `count_correct_rationales` likewise
        only counts gold groups with id > 0, so -1 pads are inert there.
    """
    import torch

    # Longformer fields share the token length; the per-sentence fields share a
    # (different) sentence count. The released code sizes these independently.
    n_tok = max(len(b["input_ids"]) for b in batch)
    n_sent = max(len(b["rationale"]) for b in batch)

    out = {
        "input_ids": torch.full((len(batch), n_tok), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros((len(batch), n_tok), dtype=torch.long),
        "global_attention_mask": torch.zeros((len(batch), n_tok), dtype=torch.long),
        "abstract_sent_idx": torch.zeros((len(batch), n_sent), dtype=torch.long),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "rationale": torch.full((len(batch), n_sent), -1.0, dtype=torch.float),
        "rationale_sets": torch.full((len(batch), n_sent), -1, dtype=torch.long),
        "claim_sent_idx": torch.tensor([b["claim_sent_idx"] for b in batch], dtype=torch.long),
        "n_sents": [len(b["rationale"]) for b in batch],
    }
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        out["input_ids"][i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        out["attention_mask"][i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        out["global_attention_mask"][i, :L] = torch.tensor(b["global_attention_mask"], dtype=torch.long)
        s = len(b["rationale"])
        out["abstract_sent_idx"][i, :s] = torch.tensor(b["abstract_sent_idx"], dtype=torch.long)
        out["rationale"][i, :s] = torch.tensor(b["rationale"], dtype=torch.float)
        out["rationale_sets"][i, :s] = torch.tensor(b["rationale_sets"], dtype=torch.long)
    return out


if __name__ == "__main__":
    # Needs the server venv; run as
    #   uv run --python 3.12 --with torch --with transformers \
    #       python ci_input.py
    import os

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "allenai/longformer-large-4096",
        use_fast=True,
        cache_dir=os.environ.get("CI_HF_CACHE"),
    )
    f = Featurizer(tok, {"NOT_ACCURATE": 0, "NOT ENOUGH INFO": 1, "ACCURATE": 2})

    ex = f.encode(
        claim="Loss of p53 promotes tumour growth.",
        sentences=["We studied mice.", "p53 was deleted in half.", "Tumours grew faster."],
        label_name="ACCURATE",
        rationale_ids=[0, 1, 0],
    )
    assert ex is not None
    n = len(ex["input_ids"])
    print("tokens:", n, "sent idx:", ex["abstract_sent_idx"], "claim idx:", ex["claim_sent_idx"])
    print("rationale:", ex["rationale"], "sets:", ex["rationale_sets"])
    print("global attention tokens:", sum(ex["global_attention_mask"]))
    assert ex["abstract_sent_idx"] == sorted(ex["abstract_sent_idx"])
    assert len(ex["abstract_sent_idx"]) == 3

    # NEI must zero the rationale even when the annotation carries evidence.
    nei = f.encode("x", ["a", "b"], "NOT ENOUGH INFO", [1, 0])
    assert nei["rationale"] == [0, 0] and nei["rationale_sets"] == [0, 0]

    batch = collate([ex, nei], pad_id=tok.pad_token_id)
    print("batch:", {k: tuple(v.shape) for k, v in batch.items() if hasattr(v, "shape")})
    print("SELFTEST OK")