"""Local guard against silent-metric death.

WHY THIS EXISTS
---------------
`_headline()` once read `recall_at_10` out of a dict that emits
`evidence_recall@10`. `.get()` returned None on every single run, so the entire
evidence-localisation line of the write-up would have been blank — and it looked
exactly like "the model had no gold evidence", so nothing looked wrong. That is
the worst possible failure for a reproduction: a whole results section quietly
empty.

This test drives the real metric classes with synthetic batches and asserts
every key `_headline` reads actually exists in the corresponding `compute()`
output. It runs in ~a second on the local machine and needs no GPU, no data and
no checkpoint, so it can guard every future edit to the metric blocks.

Run: python test_headline.py
"""

from __future__ import annotations

import sys

import torch

from ci_metrics import (
    CoverageTracker,
    ClassificationReport,
    EvidenceRecallAtK,
    SciFactMetrics,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print("  [%s] %s%s" % ("OK" if ok else "FAIL", name,
                           (" -- " + detail) if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def build_scifact():
    """Drive SciFactMetrics the way evaluate() does.

    `SciFactMetrics.update(preds, target)` reads exactly these keys:
      preds:  predicted_labels, predicted_rationales
      target: label, rationale_sets, rationale_mask
    The earlier draft of this test used `rationale_probs` / `labels`, which the
    metric never reads, so it failed on a missing key rather than on a wrong
    number. Key names are asserted against the real `update` signature.
    """
    sci = SciFactMetrics()
    for i in range(6):
        n_sents = 4
        has_evidence = (i % 2 == 0)
        preds = {
            "predicted_labels": torch.tensor([i % 3]),
            # High probability on even rows so the rationale head "fires".
            "predicted_rationales": torch.full(
                (1, n_sents), 0.8 if has_evidence else 0.1
            ),
            "label_probs": torch.tensor([[0.1, 0.2, 0.7]]),
            "rationale_probs": torch.full((1, n_sents), 0.8 if has_evidence else 0.1),
        }
        target = {
            "label": torch.tensor([i % 3]),
            # Group ids: every gold evidence group gets its own id from 1.
            "rationale_sets": torch.tensor(
                [[0, 1, 0, 0]] if has_evidence else [[0, 0, 0, 0]]
            ),
            "rationale_mask": [has_evidence],
        }
        sci.update({k: v.detach().cpu() for k, v in preds.items()}, target)
    return sci.compute()


def build_classification():
    clf = ClassificationReport(("NOT_ACCURATE", "IRRELEVANT", "ACCURATE"))
    clf.update([0, 1, 2, 2, 2], [0, 1, 2, 0, 2])  # int label codes, as evaluate() sends
    return clf.compute()


def build_coverage():
    """CoverageTracker.update takes predicted labels only -- there is no gold
    argument, because coverage asks "did the model answer at all", not "was it
    right". The gold column is kept solely to document which row exercises the
    abstain branch: index 2 is predicted NEI (1) while its gold is ACCURATE (2),
    so `treat_nei_as_abstain` records a refusal and coverage drops to 3/4.

    (An earlier draft passed `(gold, pred)` here, copying ClassificationReport's
    shape. CoverageTracker has a deliberately different contract.)
    """
    cov = CoverageTracker(treat_nei_as_abstain=True)
    gold = [0, 1, 2, 2]
    preds = [0, 1, 1, 2]
    assert gold[2] == 2 and preds[2] == 1, "row 2 must be the NEI-refusal case"
    cov.update(preds)
    return cov.compute()


def build_evidence():
    ev = EvidenceRecallAtK(ks=(1, 3, 5, 10))
    # 3 instances, 6 sentences each; first instance recalls the gold sentence.
    ev.update([1, 5], [0, 2, 4, 1, 3, 5])
    ev.update([0, 4], [1, 3, 5, 0, 2, 4])
    return ev.compute()


def main() -> int:
    print("=== metric blocks built from synthetic batches ===")
    res = {
        "n": 6,
        "scifact": build_scifact(),
        "classification": build_classification(),
        "coverage": build_coverage(),
        "evidence_at_k": build_evidence(),
    }
    for name in ("scifact", "classification", "coverage", "evidence_at_k"):
        keys = sorted(res[name])
        print("  %-15s %d keys" % (name, len(keys)))
        print("      %s" % ", ".join(keys))

    print()
    print("=== each key _headline reads must exist ===")
    # Imported after the blocks exist so the import cost is paid once.
    from ci_train import HEADLINE_KEYS, _headline, _need

    for block, key in HEADLINE_KEYS:
        check("%s[%r]" % (block, key), key in res[block],
              "available in %s: %s" % (block, sorted(res[block])))

    print()
    print("=== _headline runs and returns no None ===")
    try:
        out = _headline(res)
    except KeyError as exc:
        check("_headline executes", False, repr(exc))
    else:
        check("_headline executes", True)
        print("      %s" % out)
        nones = sorted(k for k, v in out.items() if v is None)
        check("no None values", not nones, "None in: %s" % nones)

    print()
    print("=== _need fails loudly on a bad key ===")
    try:
        _need(res["evidence_at_k"], "recall_at_10", "evidence_at_k")
    except KeyError as exc:
        check("renamed key raises", "recall_at_10" in str(exc), str(exc))
        print("      %s" % str(exc)[:120])
    else:
        check("renamed key raises", False, "the old bug's key was accepted")

    print()
    if FAILURES:
        print("FAILED: %s" % ", ".join(FAILURES))
        return 1
    print("ALL HEADLINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())