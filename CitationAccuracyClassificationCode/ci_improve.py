"""Improvement: constraint-aware evidence reranking.

The paper's own diagnosis (PAPER_FACTS.md sec 4.2/4.3) is that retrieval, not
classification, is the bottleneck: top-20 recall sits near 0.55, and handing the
verifier the gold evidence is worth +14 and +23 points. Its suggested remedy is
"train a dense retriever using the annotated evidence sentences".

This module takes the other branch the spec names: reduce the cases where
retrieval returns topically-relevant text but misses the sentence that actually
carries the claim. A MonoT5 score is a topical match; the failure mode we care
about is a sentence that is on-topic yet drops a number, a unit, a negation or a
condition. Those are exactly the distinctions the course spec flags as worth
detecting ("遗漏数值/条件限定").

So the reranker adds a second, interpretable signal: does the candidate actually
carry the claim's constraints? The score becomes a weighted blend, and the
weights are swept rather than guessed.

    score = (1 - w) * normalized_rank_score + w * constraint_coverage

Constraint extraction is deliberately shallow and rule-based. A learned
extractor would confound "does the signal help" with "is the extractor good",
which is the failure mode the spec warns about when it asks that gains not be
attributed to method novelty when they may come from model capability.

Reporting discipline: `evaluate_against_gold` returns coverage alongside recall
so an improvement can never be bought by scoring fewer instances.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import ci_data
from ci_retrieve import BM25Index, MonoT5Reranker, Retriever, tokenize

# A number, optionally with a unit or a percent sign. Kept permissive on
# purpose: the point is to notice that SOME quantity is asserted, not to parse
# the quantity correctly.
_NUMBER = re.compile(
    r"(?<![A-Za-z])(\d+(?:[.,]\d+)?)\s*(%|percent|per cent|"
    r"mg|kg|µg|ng|mm|cm|ml|l|µl|mmol|mol|µmol|nm|pg|hz|khz|mhz|ghz|"
    r"years?|months?|days?|weeks?|hours?|minutes?|seconds?|"
    r"fold|times|patients?|subjects?|participants?|samples?|cases?)",
    re.IGNORECASE,
)

# Cues that invert or limit a claim. A candidate carrying the negation of a
# negated claim is evidence *against* support, so presence is scored as a
# signal in its own right rather than as topic overlap.
_NEGATION = re.compile(
    r"\b(no|not|never|without|lack(?:s|ing)?|absence of|fail(?:s|ed)? to|"
    r"did not|didn't|does not|doesn't|was not|were not|cannot|can't)\b",
    re.IGNORECASE,
)

_COMPARATIVE = re.compile(
    r"\b(more|less|greater|higher|lower|larger|smaller|fewer|"
    r"superior|inferior|better|worse|similar|comparable|significant(?:ly)?|"
    r"increase[sd]?|decrease[sd]?|reduc(?:ed|tion)|improv(?:ed|ement))\b",
    re.IGNORECASE,
)

_CONDITIONAL = re.compile(
    r"\b(if|when|unless|only if|provided that|as long as|in case of|"
    r"subgroup|subset of|under|within)\b",
    re.IGNORECASE,
)


@dataclass
class Constraints:
    """Constraints asserted by a citation context."""
    numbers: Set[str] = field(default_factory=set)
    negation: bool = False
    comparative: bool = False
    conditional: bool = False

    @property
    def any(self) -> bool:
        return bool(self.numbers) or self.negation or self.comparative or self.conditional

    def describe(self) -> str:
        bits = []
        if self.numbers:
            bits.append(f"numbers={sorted(self.numbers)}")
        for flag in ("negation", "comparative", "conditional"):
            if getattr(self, flag):
                bits.append(flag)
        return ",".join(bits) or "none"


def extract_constraints(claim: str) -> Constraints:
    """Pull constraints out of a citation context.

    `no association` and `no significant association` yield the same
    {"no"} set, so a negated claim cannot be satisfied by a merely
    topically-similar sentence that lacks the negation.
    """
    nums = {f"{m.group(1).rstrip('.')}{m.group(2).lower()}" for m in _NUMBER.finditer(claim)}
    return Constraints(
        numbers=nums,
        negation=bool(_NEGATION.search(claim)),
        comparative=bool(_COMPARATIVE.search(claim)),
        conditional=bool(_CONDITIONAL.search(claim)),
    )


def constraint_coverage(cons: Constraints, sentence: str) -> float:
    """Fraction of the claim's constraints the candidate carries, in [0, 1].

    Numbers are matched on the normalised "value unit" key so that "30%" in the
    claim can only be satisfied by "30%"-like text, not by the bare digits
    appearing in an unrelated table row. The three cue flags are one unit each,
    so a claim with no constraints scores 0.0 rather than dividing by zero.
    """
    total = len(cons.numbers) + 3
    if total == 0:
        return 0.0
    if total == 3 and not cons.any:
        return 0.0

    low = sentence.lower()
    hit = 0

    if cons.numbers:
        for key in cons.numbers:
            # key is "<value><unit>", e.g. "30%" or "12mg"; split it back apart.
            m = re.match(r"^([0-9]+(?:[.,][0-9]+)?)(.*)$", key)
            if not m:
                continue
            val, unit = m.group(1), m.group(2)
            pattern = re.escape(val) + r"\s*" + (re.escape(unit) if unit else r"\b")
            if re.search(pattern, low):
                hit += 1

    if cons.negation and _NEGATION.search(sentence):
        hit += 1
    if cons.comparative and _COMPARATIVE.search(sentence):
        hit += 1
    if cons.conditional and _CONDITIONAL.search(sentence):
        hit += 1

    return hit / total


def normalize_scores(scores: Sequence[float]) -> List[float]:
    """Min-max to [0, 1]. A degenerate range collapses to all-ones, leaving
    the blend entirely to the constraint term rather than amplifying noise."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def _score_split(instances, retr, log_every=200, cache_path=None):
    """One BM25 pass and one MonoT5 pass per instance.

    Relevance and constraint coverage depend only on the claim and the fixed
    candidate pool, never on the blend weight. Computing them once and reusing
    them across the sweep turns four MonoT5 passes over the same passages into
    one. That is the difference between a ten-minute check and an hour of
    shared GPU, and it guarantees every weight saw identical relevance scores.
    """
    if cache_path is not None and Path(cache_path).exists():
        blob = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        cache = {k: (v[0], v[1], v[2]) for k, v in blob.items()}
        missing = [i.instance_id for i in instances if i.instance_id not in cache]
        if missing:
            raise SystemExit("score cache %s is missing %d instances, e.g. %s"
                             % (cache_path, len(missing), missing[:3]))
        print("    [score] reusing cache %s (%d instances)"
              % (cache_path, len(cache)), flush=True)
        return cache

    cache = {}
    total = len(instances)
    for n, inst in enumerate(instances, 1):
        pool = retr.index_for(inst.cited_paper_id).top(inst.claim, retr.candidates)
        if pool:
            raw = retr.reranker.score(inst.claim, [inst.sentences[i] for i in pool])
            rel = normalize_scores(raw)
            cons = extract_constraints(inst.claim)
            cov = [constraint_coverage(cons, inst.sentences[i]) for i in pool]
        else:
            rel, cov = [], []
        cache[inst.instance_id] = (pool, rel, cov)
        if log_every and n % log_every == 0:
            print("    [score] %d/%d instances" % (n, total), flush=True)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(
            json.dumps({k: [v[0], v[1], v[2]] for k, v in cache.items()}),
            encoding="utf-8")
        print("    [score] wrote cache %s" % cache_path, flush=True)
    return cache


def _order(pool, rel, cov, weight, k):
    """Blend and rank. weight=0 reproduces the MonoT5 ordering exactly.

    Min-max normalisation is monotone and the tie-break is the same
    (-score, index) pair the retrieval module uses, so w=0.0 must reproduce the
    archived retrieval numbers. That makes it a built-in control: if it does
    not match, this script is wrong.
    """
    if not pool:
        return []
    if weight == 0.0:
        blended = list(rel)
    else:
        blended = [(1.0 - weight) * r + weight * c for r, c in zip(rel, cov)]
    order = sorted(range(len(pool)), key=lambda i: (-blended[i], pool[i]))
    return [pool[i] for i in order][:k]


def evaluate_against_gold(instances, selections, ks):
    """Recall@k plus coverage, so a gain cannot come from scoring fewer items."""
    per_k = {int(k): [] for k in ks}
    scored = 0
    for inst in instances:
        gold = set(inst.evidence_sent_idx)
        if not gold:
            continue
        scored += 1
        sel = selections.get(inst.instance_id, [])
        for k in per_k:
            per_k[k].append(len(gold & set(sel[:k])) / len(gold))
    n_total = len(instances)
    return {
        "n_total": n_total,
        "n_scored": scored,
        "coverage": scored / n_total if n_total else None,
        "recall": {str(k): (sum(v) / len(v) if v else None) for k, v in per_k.items()},
    }


def _mrr(instances, selections, k):
    values = []
    for inst in instances:
        gold = set(inst.evidence_sent_idx)
        if not gold:
            continue
        sel = selections.get(inst.instance_id, [])[:k]
        rank = next((i + 1 for i, s in enumerate(sel) if s in gold), None)
        values.append(1.0 / rank if rank else 0.0)
    return sum(values) / len(values) if values else None


def run(annotations_zip, out_dir, weights=(0.0, 0.15, 0.3, 0.5),
        ks=(5, 10, 20), model_name="castorini/monot5-base-msmarco",
        device="cuda", limit=None, cache_path=None):
    """Sweep the blend weight on Dev, keep Test for the report.

    Dev fixes the weight; Test is read only after it is fixed. Reporting the
    weight that maximises Test would make the number a fitted quantity.
    """
    instances, _, _ = ci_data.load_dataset(annotations_zip)
    papers = {}
    for inst in instances:
        papers.setdefault(inst.cited_paper_id, list(inst.sentences))

    base = MonoT5Reranker(model_name=model_name, device=device)
    retr = Retriever(papers, reranker=base)

    dev = [i for i in instances if i.split == "Dev"]
    test = [i for i in instances if i.split == "Test"]
    if limit:
        dev, test = dev[:limit], test[:limit]

    print("--- scoring %d instances once, then sweeping %d weights ---"
          % (len(dev) + len(test), len(weights)), flush=True)
    cache = _score_split(dev + test, retr, cache_path=cache_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"weights": list(weights), "ks": sorted(ks), "model": model_name,
              "scored_once": True, "n_dev": len(dev), "n_test": len(test)}

    top_k = max(ks)
    for split, subset in (("Dev", dev), ("Test", test)):
        split_report = {}
        for w in weights:
            selections = {}
            for inst in subset:
                pool, rel, cov = cache[inst.instance_id]
                selections[inst.instance_id] = _order(pool, rel, cov, w, top_k)
            ev = evaluate_against_gold(subset, selections, ks)
            ev["weight"] = w
            ev["mrr@20"] = _mrr(subset, selections, 20)
            split_report["w=%s" % w] = ev
        report[split] = split_report
        print("--- %s ---" % split, flush=True)
        for key, ev in split_report.items():
            # recall is keyed by str(k); "%d" raised TypeError here and the
            # crash landed before json.dump, discarding the whole scoring pass.
            rec = " ".join("R@%s=%.4f" % (k, v)
                           for k, v in sorted(ev["recall"].items(),
                                              key=lambda kv: int(kv[0]))
                           if v is not None)
            print("  %s: coverage=%.4f MRR=%.4f %s"
                  % (key, ev["coverage"], ev["mrr@20"], rec), flush=True)

    with (out_dir / "improvement_sweep.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return report


def emit_selections(annotations_zip, out_path, weight, k=20,
                    model_name="castorini/monot5-base-msmarco", device="cuda",
                    cache_path=None):
    """Write {instance_id: [sentence indices]} for ci_train.py --retrieval.

    Every instance must be present and non-empty: the training driver reads
    with .get(..., []), so a missing key silently trains on nothing.
    """
    instances, _, _ = ci_data.load_dataset(annotations_zip)
    papers = {}
    for inst in instances:
        papers.setdefault(inst.cited_paper_id, list(inst.sentences))
    base = MonoT5Reranker(model_name=model_name, device=device)
    retr = Retriever(papers, reranker=base)
    print("--- emitting w=%s k=%d for %d instances ---"
          % (weight, k, len(instances)), flush=True)
    cache = _score_split(instances, retr, cache_path=cache_path)
    out = {}
    for inst in instances:
        pool, rel, cov = cache[inst.instance_id]
        out[inst.instance_id] = _order(pool, rel, cov, weight, k)
    missing = [i.instance_id for i in instances if i.instance_id not in out]
    if missing:
        raise SystemExit("refusing to write: %d missing, e.g. %s"
                         % (len(missing), missing[:3]))
    empty = [key for key, val in out.items() if not val][:3]
    if empty:
        raise SystemExit("refusing to write: empty selection for %s" % empty)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote %s (%d instances, k=%d)" % (out_path, len(out), k), flush=True)
    return len(out)


def _selftest() -> None:
    """Pin the behaviours that are easy to get subtly wrong.

    The two that matter for the writeup: a bare number must not be satisfied by
    the same digits in unrelated text, and a negated claim must not be satisfied
    by a sentence that omits the negation.
    """
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    # 1. Number + unit must be matched jointly, not the bare digits.
    c = extract_constraints("In 30% of patients, treatment reduced mortality.")
    check("extracts 30%", "30%" in c.numbers, str(c.numbers))
    check("flags comparative", c.comparative)
    hit = constraint_coverage(c, "Mortality fell in 30% of the treated cohort.")
    miss = constraint_coverage(c, "Mortality fell in 12% of the treated cohort.")
    check("matching number scores higher", hit > miss, f"{hit:.3f} vs {miss:.3f}")
    check("wrong number is not a match", miss < hit)

    # 2. Negation is a first-class constraint, not topic overlap.
    c2 = extract_constraints("There was no significant difference between the groups.")
    check("flags negation", c2.negation)
    neg = constraint_coverage(c2, "No significant difference between groups was observed.")
    pos = constraint_coverage(c2, "The groups differed significantly in outcome.")
    check("negation rewarded", neg > pos, f"{neg:.3f} vs {pos:.3f}")

    # 3. A claim with no constraints must score 0.0, not divide by zero.
    c3 = extract_constraints("We describe the cohort in detail.")
    check("no constraints -> 0.0", constraint_coverage(c3, "Anything at all.") == 0.0)
    check("no constraints -> .any False", c3.any is False)

    # 4. Conditional cues.
    c4 = extract_constraints("The effect was larger in the subgroup of patients with X.")
    check("flags conditional", c4.conditional)
    check("conditional rewarded",
          constraint_coverage(c4, "In the subgroup of patients with X the effect was larger.")
          > constraint_coverage(c4, "The effect was larger."))

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if failed:
        raise SystemExit(f"{len(failed)} of {len(checks)} constraint self-tests FAILED")
    print("CONSTRAINT SELFTEST PASSED")
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=Path("../Data/annotations.zip"))
    ap.add_argument("--out", type=Path, default=Path("improvement"))
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.15, 0.3, 0.5])
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--model", default="castorini/monot5-base-msmarco")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="run constraint unit checks, no torch needed")
    ap.add_argument("--emit-weight", type=float, default=None,
                    help="instead of sweeping, write training selections at this weight")
    ap.add_argument("--emit-out", type=Path, default=Path("retrieval_improved_k20.json"))
    ap.add_argument("--emit-k", type=int, default=20)
    ap.add_argument("--cache", type=Path, default=None,
                    help="reuse/save the per-instance score cache")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    if args.emit_weight is not None:
        emit_selections(args.annotations, args.emit_out, args.emit_weight,
                        args.emit_k, model_name=args.model, device=args.device,
                        cache_path=args.cache)
        return
    run(args.annotations, args.out, weights=args.weights, ks=args.ks,
        model_name=args.model, device=args.device, limit=args.limit,
        cache_path=args.cache)


if __name__ == "__main__":
    main()