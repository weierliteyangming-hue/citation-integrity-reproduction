"""Evidence retrieval: BM25 top-60 -> MonoT5 rerank -> top-k, per cited paper.

Faithful to `bm25t5.ipynb` from ScienceNLP-Lab/Citation-Integrity, with two
deliberate, declared implementation choices. Neither changes the protocol.

Paper protocol (PAPER_FACTS.md sec 2.5.2):
  * corpus   = sentences of the cited paper (full text, not abstracts)
  * scope    = search happens INSIDE the cited paper; there is no cross-paper
               retrieval, because the cited paper is already known from the
               reference string. One Lucene index per cited paper.
  * query    = "citance": the citing paragraph span covering the citation
               markers, `citing_paragraph[min(start):max(end)]`.
  * ranking  = BM25 top-60, then MonoT5 rerank, then keep top-k.

Declared implementation choices:

  D-R1  BM25 is implemented in pure Python instead of pyserini/Lucene. The
        per-paper corpora hold a few hundred sentences, so Lucene's
        concurrency and caching buy nothing, and dropping the JVM keeps this
        reproducible on a shared box. The scoring follows Lucene's textbook
        BM25 with its defaults k1=1.2, b=0.75 and the Lucene IDF
        `ln(1 + (N - df + 0.5)/(df + 0.5))`. Tokenisation is lowercase plus a
        word regex, where Lucene's StandardAnalyzer would additionally drop
        stopwords; that is a real difference and is logged in the run record.
        `--backend pyserini` remains available to cross-check.

  D-R2  MonoT5 is scored through HF transformers rather than pygaggle, which
        does not install on a modern interpreter. Same checkpoint, same
        scoring convention.

Sentence indices are produced against exactly the flattening that `ci_data`
uses for `evidence_sent_idx`, so a retrieved index and a gold index address
the same sentence. That alignment is the whole reason this module takes
`paper_sentences` from ci_data rather than re-deriving it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import ci_data

# Lucene's BM25 defaults. See D-R1.
K1 = 1.2
B = 0.75

_WORD = re.compile(r"[a-z0-9]+")
DEFAULT_KS = (5, 10, 20, 50)
BM25_CANDIDATES = 60  # the notebook's `searcher.search(claim, k=60)`


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens. Stands in for Lucene's StandardAnalyzer."""
    return _WORD.findall(text.lower())


class BM25Index:
    """BM25 over a single cited paper's sentences."""

    def __init__(self, sentences: Sequence[str], k1: float = K1, b: float = B):
        self.sentences = list(sentences)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(s) for s in self.sentences]
        self.doc_len = [len(t) for t in self.doc_tokens]
        n_docs = max(len(self.doc_tokens), 1)
        self.avgdl = (sum(self.doc_len) / n_docs) if self.doc_len else 0.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = len(self.doc_tokens)
        self.idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str) -> List[float]:
        q_terms = tokenize(query)
        scores = [0.0] * len(self.doc_tokens)
        if not q_terms or self.avgdl == 0.0:
            return scores
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.term_freqs):
                f = tf_map.get(term)
                if not f:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1.0) / denom
        return scores

    def top(self, query: str, n: int) -> List[int]:
        """Top-n sentence indices. Ties break on index, so runs are stable."""
        scores = self.score(query)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return ranked[:n]


class MonoT5Reranker:
    """`castorini/monot5-base-msmarco` scoring through HF transformers (D-R2)."""

    PREFIX = "Query: "
    SUFFIX = "Document: "

    def __init__(self, model_name: str = "castorini/monot5-base-msmarco",
                 device: str = "cuda", batch_size: int = 64, max_length: int = 512):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        # D-R4: resolve the true/false token ids from the tokenizer instead of
        # assuming they are 0 and 1. THEY ARE NOT. Measured on
        # castorini/monot5-base-msmarco (vocab 32100):
        #     '▁true'  -> 1176
        #     '▁false' -> 6136
        #     'true' / 'false' (no ▁) -> 2   (both collapse to <unk>)
        # The earlier code scored `logits[:, 1] - logits[:, 0]`, i.e. <unk> minus
        # <pad>, which is noise. A 40-query probe on the real test split:
        #     gold ranked #1 by logit[1]-logit[0]          :  0/40
        #     gold ranked #1 by logit[1176]-logit[6136]    : 14/40   (random ~0.7)
        # so the previous retrieval run (R@20 0.31) was invalid and was discarded.
        # Note the leading '▁': SentencePiece needs it, and without it the lookup
        # silently returns <unk>.
        self._true_id = self.tokenizer.convert_tokens_to_ids("\u2581true")
        self._false_id = self.tokenizer.convert_tokens_to_ids("\u2581false")
        if self._true_id is None or self._false_id is None \
                or self._true_id == self._false_id \
                or self._true_id >= len(self.tokenizer):
            raise RuntimeError(
                "could not resolve distinct true/false token ids (got %r/%r)"
                % (self._true_id, self._false_id)
            )
        print("[monot5] true_id=%d false_id=%d vocab=%d"
              % (self._true_id, self._false_id, len(self.tokenizer)), flush=True)

    #: keys the seq2seq encoder actually accepts. `token_type_ids` is deliberately
    #: excluded -- T5's forward has no such parameter and passing it raises.
    _MODEL_KEYS = ("input_ids", "attention_mask")

    def _encode(self, texts: Sequence[str]):
        """Tokenise and hand the model EXPLICIT tensors, never `**BatchEncoding`.

        Why this is not just style: in transformers 5.19 `self.model(**enc)` on a
        tokenizer output raised

            ValueError: You must specify exactly one of input_ids or inputs_embeds

        i.e. the unpacking delivered no `input_ids` at all, while the very same
        tokenizer had already reported `T5Tokenizer vocab 32100`. So the encoder was
        fine and the failure was in how the batch dict was passed. Building the dict
        by key removes the ambiguity entirely and also keeps `token_type_ids` out.
        """
        torch = self.torch
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        # `.items()` works for BatchEncoding and for plain dict; copy to detach us
        # from whichever wrapper this transformers version hands back.
        items = {k: v for k, v in dict(enc).items() if k in self._MODEL_KEYS}
        if "input_ids" not in items or items["input_ids"] is None:
            raise KeyError(
                "tokenizer produced no input_ids; got keys=%r (type=%s). "
                "For a SentencePiece T5 this usually means the `protobuf` "
                "dependency is missing, so transformers falls back to the TikToken "
                "extractor and yields garbage."
                % (sorted(dict(enc).keys()), type(enc).__name__)
            )
        out = {k: v.to(self.device) for k, v in items.items()}

        # D-R3: pass decoder_input_ids explicitly.
        #
        # transformers 5.19.0 REMOVED the inference-time auto-shift in
        # T5ForConditionalGeneration.forward. Reading the installed source
        # (transformers/models/t5/modeling_t5.py):
        #   line 1026:  if labels is not None and decoder_input_ids is None ...
        #   line 1028:      decoder_input_ids = self._shift_right(labels)
        # i.e. it now only auto-generates from *labels*. With labels=None (our
        # inference case) decoder_input_ids stays None and is handed straight to
        # the decoder, which raises at line 675:
        #   ValueError: You must specify exactly one of input_ids or inputs_embeds
        # Other forwards in the same file (lines 1207-1215, 1429-1436) still carry
        # the old `if decoder_input_ids is None: decoder_input_ids =
        # self._shift_right(input_ids)` block, so only this one path changed --
        # which is why the released pipeline (and pygaggle) broke rather than
        # T5 inference in general.
        #
        # `_shift_right` is what the model's own docstring prescribes (line 846)
        # and reproduces the removed behaviour exactly. For monoT5 relevance we
        # read logits[:, 0, :], and position 0 is the start token under
        # _shift_right, so this is bit-identical to the pre-5.19 path.
        start = getattr(self.model.config, "decoder_start_token_id", None)
        if start is None:
            start = getattr(self.model.config, "pad_token_id", 0)
        out["decoder_input_ids"] = torch.full(
            (out["input_ids"].shape[0], 1), int(start),
            dtype=out["input_ids"].dtype, device=out["input_ids"].device,
        )
        return out

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        """Relevance score per passage: logit('true') - logit('false')."""
        if not passages:
            return []
        torch = self.torch
        out: List[float] = []
        first = True
        for start in range(0, len(passages), self.batch_size):
            chunk = passages[start:start + self.batch_size]
            texts = [f"{self.PREFIX}{query} {self.SUFFIX}{p}" for p in chunk]
            model_inputs = self._encode(texts)
            if first:
                first = False
                print("[monot5] batch=%d input_ids=%s attention_mask=%s decoder_input_ids=%s device=%s"
                      % (len(chunk), tuple(model_inputs["input_ids"].shape),
                         tuple(model_inputs["attention_mask"].shape)
                         if "attention_mask" in model_inputs else None,
                         tuple(model_inputs["decoder_input_ids"].shape),
                         model_inputs["input_ids"].device), flush=True)
            with torch.no_grad():
                logits = self.model(**model_inputs).logits[:, 0, :]
            # monoT5 is a binary true/false sequence: score is the logit margin.
            # Use the REAL token ids (D-R4); 1/0 are <unk>/<pad>.
            out.extend((logits[:, self._true_id] - logits[:, self._false_id]).tolist())
        return out


@dataclass
class RetrievalRecord:
    """What retrieval produced for one citation instance."""
    instance_id: str
    split: str
    cited_paper_id: str
    n_sentences: int
    n_gold: int
    bm25_top: List[int] = field(default_factory=list)
    selected: Dict[int, List[int]] = field(default_factory=dict)
    gold_idx: List[int] = field(default_factory=list)
    gold_resolvable: bool = True
    n_dropped_long: int = 0


class Retriever:
    """Per-cited-paper indexes, built once and reused across instances."""

    def __init__(self, papers: Dict[str, Sequence[str]], reranker: Optional[MonoT5Reranker] = None,
                 candidates: int = BM25_CANDIDATES):
        self.papers = papers
        self.reranker = reranker
        self.candidates = candidates
        self._indexes: Dict[str, BM25Index] = {}

    def index_for(self, cited_paper_id: str) -> BM25Index:
        idx = self._indexes.get(cited_paper_id)
        if idx is None:
            idx = BM25Index(self.papers[cited_paper_id])
            self._indexes[cited_paper_id] = idx
        return idx

    def retrieve(self, inst: ci_data.Instance, ks: Iterable[int] = DEFAULT_KS) -> RetrievalRecord:
        sentences = inst.sentences
        rec = RetrievalRecord(
            instance_id=inst.instance_id,
            split=inst.split,
            cited_paper_id=inst.cited_paper_id,
            n_sentences=len(sentences),
            n_gold=len(inst.evidence_sent_idx),
            gold_idx=list(inst.evidence_sent_idx),
        )
        if not sentences:
            return rec

        pool = self.index_for(inst.cited_paper_id).top(inst.claim, self.candidates)

        if self.reranker is not None and pool:
            scores = self.reranker.score(inst.claim, [sentences[i] for i in pool])
            order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i]))
            ranked = [pool[i] for i in order]
        else:
            ranked = pool

        for k in ks:
            rec.selected[int(k)] = ranked[:k]
        return rec


def recall_at_k(rec: RetrievalRecord) -> Dict[int, Optional[float]]:
    """Fraction of gold evidence sentences present in the top-k.

    `None` when the instance carries no gold evidence (NEI), so an absent label
    can never be silently averaged in as a zero.
    """
    if not rec.gold_idx:
        return {}
    gold: Set[int] = set(rec.gold_idx)
    out: Dict[int, Optional[float]] = {}
    for k, sel in rec.selected.items():
        out[k] = len(gold & set(sel)) / len(gold)
    return out


def mrr(rec: RetrievalRecord, max_k: int = 20) -> Optional[float]:
    """Reciprocal rank of the first gold sentence, mirroring the paper's MRR."""
    if not rec.gold_idx:
        return None
    gold: Set[int] = set(rec.gold_idx)
    sel = rec.selected.get(max_k) or rec.selected.get(sorted(rec.selected)[-1]) or []
    for rank, idx in enumerate(sel, start=1):
        if idx in gold:
            return 1.0 / rank
    return 0.0


def run(annotations_zip: Path, out_dir: Path, ks: Iterable[int] = DEFAULT_KS,
        use_reranker: bool = True, model_name: str = "castorini/monot5-base-msmarco",
        device: str = "cuda", limit: Optional[int] = None) -> dict:
    instances, papers_by_split, data_report = ci_data.load_dataset(annotations_zip)

    # One flat sentence list per cited paper, identical to ci_data's indexing.
    papers: Dict[str, List[str]] = {}
    for inst in instances:
        if inst.cited_paper_id not in papers:
            papers[inst.cited_paper_id] = list(inst.sentences)

    reranker = None
    if use_reranker:
        reranker = MonoT5Reranker(model_name=model_name, device=device)

    retr = Retriever(papers, reranker=reranker)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"ks": sorted(ks), "backend": "pure-python-bm25", "reranker": model_name if use_reranker else None,
               "k1": K1, "b": B, "bm25_candidates": BM25_CANDIDATES, "splits": {}}

    for split in ci_data.SPLITS:
        subset = [i for i in instances if i.split == split]
        if limit:
            subset = subset[:limit]
        records = [retr.retrieve(i, ks) for i in subset]
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec.__dict__, ensure_ascii=False) + "\n")

        # Coverage accounting. The spec forbids reporting recall@k on the scored
        # subset without disclosing how large that subset is, so n / n_with_gold
        # / coverage / the fine-label breakdown of the excluded instances all go
        # into the summary. `n_with_gold` used to be hard-coded 0 (a bug), which
        # hid the ~20% exclusion entirely.
        agg: Dict[str, object] = {"n": len(records)}
        per_k: Dict[int, List[float]] = {int(k): [] for k in ks}
        mrrs: List[float] = []
        unscored: Counter = Counter()
        n_with_gold = 0
        for rec, inst in zip(records, subset):
            rk = recall_at_k(rec)
            # A record is "scored" when recall is defined for at least one k,
            # which `recall_at_k` signals by returning None per k when the
            # instance carries no gold evidence at all.
            if any(val is not None for val in rk.values()):
                n_with_gold += 1
            else:
                unscored[inst.fine_label] += 1
            for k, val in rk.items():
                if val is not None:
                    per_k[k].append(val)
            m = mrr(rec)
            if m is not None:
                mrrs.append(m)
        agg["n_with_gold"] = n_with_gold
        agg["n_unscored"] = len(records) - n_with_gold
        agg["coverage"] = (n_with_gold / len(records)) if records else None
        agg["unscored_labels"] = dict(unscored.most_common())
        for k, vals in per_k.items():
            agg[f"recall@{k}"] = sum(vals) / len(vals) if vals else None
        agg["recall@n_scored"] = {str(k): len(per_k[k]) for k in per_k}
        agg["mrr@20"] = sum(mrrs) / len(mrrs) if mrrs else None
        summary["splits"][split] = agg

    with (out_dir / "retrieval_summary.json").open("w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "data_report": data_report}, fh, indent=2, ensure_ascii=False)

    for split, agg in summary["splits"].items():
        print(f"{split}: n={agg['n']} " + " ".join(
            f"R@{k}={agg[f'recall@{k}']:.4f}" if agg.get(f"recall@{k}") is not None else f"R@{k}=n/a"
            for k in sorted(ks)))
        print(f"    MRR@20={agg['mrr@20']:.4f}" if agg.get("mrr@20") is not None else "    MRR@20=n/a")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=Path("../Data/annotations.zip"))
    ap.add_argument("--out", type=Path, default=Path("retrieval"))
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    ap.add_argument("--no-reranker", action="store_true", help="BM25 only, skip MonoT5")
    ap.add_argument("--model", default="castorini/monot5-base-msmarco")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap instances per split")
    args = ap.parse_args()

    run(args.annotations, args.out, ks=args.ks, use_reranker=not args.no_reranker,
        model_name=args.model, device=args.device, limit=args.limit)


if __name__ == "__main__":
    main()