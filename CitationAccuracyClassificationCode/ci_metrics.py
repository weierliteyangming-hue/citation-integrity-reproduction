"""
Faithful port of `multivers/metrics.py` (SciFact metrics) with pytorch_lightning
removed, plus a separate extended-analysis block required by the course spec.

WHY A PORT
----------
The released `multivers/metrics.py` subclasses `pytorch_lightning.metrics.Metric`.
pytorch-lightning 1.2.1 (pinned in `requirements.txt`) cannot be installed alongside
a torch build that supports sm_86 (Ampere). `SciFactMetrics` here keeps the exact
accumulator names, update() semantics and compute() arithmetic of the original so
the reported numbers remain comparable to the paper.

DEVIATIONS FROM THE ORIGINAL (all behavioural, none affecting results)
---------------------------------------------------------------------
1. `pl.metrics.Metric` -> plain accumulator class with `.reset()`.
   No `dist_reduce_fx`; this port is single-process only (the released
   `train_target.py` is single-GPU anyway, citing a known DDP bug).
2. Accumulator tensors are held on CPU as int64. The originals were bool/int
   tensors; the sums are identical.
3. `max_value_of_dtype`-style guards omitted; not present in the original path.

EVERYTHING ELSE IS BYTE-LOGIC FAITHFUL, including the two easy-to-get-wrong parts:
  - `NEI = 1`, `MAX_ABSTRACT_SENTS = 3`: abstract-level rationale credit only ever
    considers the first 3 predicted sentences.
  - `count_correct_rationales` is all-or-nothing: a gold rationale group earns
    credit only if *every* sentence in the group was predicted.
"""

from typing import Dict, List, Optional, Union

import torch

NEI = 1
MAX_ABSTRACT_SENTS = 3

# Integer encoding of the 3-way task. Must match `ci_model.decode` and the
# paper's `label_lookup`.
NOT_ACCURATE = 0
NEI_LABEL = 1
ACCURATE = 2

LABEL_LOOKUP = {0: "NOT_ACCURATE", 1: "NEI", 2: "ACCURATE"}


def safe_divide(num, denom):
    if denom == 0:
        return denom
    return num / denom


def compute_f1(relevant, retrieved, correct, prefix: str) -> Dict[str, float]:
    precision = safe_divide(correct, retrieved)
    recall = safe_divide(correct, relevant)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    return {
        f"{prefix}_precision": float(precision),
        f"{prefix}_recall": float(recall),
        f"{prefix}_f1": float(f1),
    }


def has_correct_rationale_abstract(pred, gold) -> int:
    """
    Check if at least one correct rationale was predicted - for abstract
    evaluation. We only keep the first 3 predicted sentences for this.
    """
    pred_ix = pred.nonzero(as_tuple=True)[0][:MAX_ABSTRACT_SENTS]
    pred_allowed = torch.zeros_like(pred)
    pred_allowed[pred_ix] = 1
    return int(count_correct_rationales(pred_allowed, gold) > 0)


def count_correct_rationales(pred, gold) -> int:
    """
    Given vectors of predicted and gold rationales, count the number of correct
    predictions. A prediction is only correct if the whole gold set is ID'd.

    Gold rationale groups are encoded as distinct positive integers in `gold`;
    `0` means "not a gold rationale". Distinct ids = distinct groups.
    """
    correct_predictions = 0

    gold_ids = gold.unique().tolist()
    gold_ids = [entry for entry in gold_ids if entry > 0]
    for gold_id in gold_ids:
        ix = gold == gold_id  # Indices of this gold rationale set.
        this_pred = pred[ix]
        # If the model predicted all the sentences in this gold rationale set,
        # give it credit for them.
        if torch.all(this_pred.bool()):
            correct_predictions += len(this_pred)

    return correct_predictions


class SciFactMetrics:
    """
    Abstract and sentence-level metrics from the SciFact paper, as used by
    MultiVerS. Faithful port of the released implementation.
    """

    _NAMES = [
        "correct_label",
        "total_label",
        "relevant_abstract_label",
        "retrieved_abstract_label",
        "correct_abstract_label",
        "relevant_abstract_rationalized",
        "retrieved_abstract_rationalized",
        "correct_abstract_rationalized",
        "relevant_sentence",
        "retrieved_sentence_nei",
        "retrieved_sentence",
        "correct_sentence_nei",
        "correct_sentence",
        "correct_sentence_labeled",
    ]

    def __init__(self):
        self.reset()

    def reset(self):
        for name in self._NAMES:
            setattr(self, name, torch.zeros((), dtype=torch.int64))

    def update(self, preds, target):
        pred_labs = preds["predicted_labels"]
        gold_labs = target["label"]
        pred_rats = preds["predicted_rationales"]
        gold_rats = target["rationale_sets"]
        rationale_mask = target["rationale_mask"]

        # Label accuracy.
        self.correct_label += torch.sum(pred_labs == gold_labs)
        self.total_label += len(gold_labs)

        zipped = zip(pred_labs, gold_labs, pred_rats, gold_rats, rationale_mask)
        for pred_lab, gold_lab, pred_rat, gold_rat, rat_mask in zipped:

            # Abstract-level label.
            relevant_abstract = gold_lab != NEI
            retrieved_abstract = pred_lab != NEI
            correct_label = relevant_abstract & (gold_lab == pred_lab)

            self.relevant_abstract_label += relevant_abstract
            self.retrieved_abstract_label += retrieved_abstract
            self.correct_abstract_label += correct_label

            # Rationalized scores. Can only do this if the doc has rationale
            # annotations.
            if rat_mask:
                has_correct_rat_abstract = has_correct_rationale_abstract(
                    pred_rat, gold_rat
                )
                correct_abstract_rat = correct_label * has_correct_rat_abstract

                self.relevant_abstract_rationalized += relevant_abstract
                self.retrieved_abstract_rationalized += retrieved_abstract
                self.correct_abstract_rationalized += correct_abstract_rat

                # Sentence level. Only do this if we have rationale annotations.
                retrieved_sentence_nei = torch.sum(pred_rat > 0)
                n_correct_rat = count_correct_rationales(pred_rat, gold_rat)

                self.relevant_sentence += torch.sum(gold_rat > 0)
                self.retrieved_sentence_nei += retrieved_sentence_nei
                self.retrieved_sentence += retrieved_sentence_nei * retrieved_abstract
                self.correct_sentence_nei += n_correct_rat
                self.correct_sentence += n_correct_rat * retrieved_abstract
                self.correct_sentence_labeled += n_correct_rat * correct_label

    def compute(self) -> Dict[str, float]:
        res = {}
        res.update({"label_accuracy": float(self.correct_label / self.total_label)})
        res.update(
            compute_f1(
                self.relevant_abstract_label,
                self.retrieved_abstract_label,
                self.correct_abstract_label,
                "abstract_label_only",
            )
        )
        res.update(
            compute_f1(
                self.relevant_abstract_rationalized,
                self.retrieved_abstract_rationalized,
                self.correct_abstract_rationalized,
                "abstract_rationalized",
            )
        )
        res.update(
            compute_f1(
                self.relevant_sentence,
                self.retrieved_sentence_nei,
                self.correct_sentence_nei,
                "sentence_nei",
            )
        )
        res.update(
            compute_f1(
                self.relevant_sentence,
                self.retrieved_sentence,
                self.correct_sentence,
                "sentence_selection",
            )
        )
        res.update(
            compute_f1(
                self.relevant_sentence,
                self.retrieved_sentence,
                self.correct_sentence_labeled,
                "sentence_label",
            )
        )
        return res

    def counts(self) -> Dict[str, int]:
        """Raw accumulator counts, so denominator choices stay auditable."""
        return {name: int(getattr(self, name)) for name in self._NAMES}


# ---------------------------------------------------------------------------
# Extended analysis required by the course spec
# ---------------------------------------------------------------------------
# The spec asks for per-class P/R/F1, a confusion matrix, and an explicit
# abstain/undetermined rate reported ALONGSIDE coverage of answered samples --
# never accuracy on the answered subset alone. The classes below are added by us;
# they are clearly separated from the faithful port above and use the dataset's
# own 9-class fine taxonomy as the primary axis.


class ClassificationReport:
    """
    Confusion matrix + per-class P/R/F1 + macro-F1 over an arbitrary label set.

    Deliberately not a scikit-learn dependency: keeps the environment minimal and
    makes the confusion-matrix orientation explicit, which matters because the
    spec fixes the positive class ("Recall = detection rate" in the
    bibliographic task; here the positive/support class is ACCURATE).
    """

    def __init__(self, class_names: List[str], positive: Optional[str] = None):
        self.class_names = list(class_names)
        self.positive = positive
        self.n = len(self.class_names)
        self.index = {name: i for i, name in enumerate(self.class_names)}
        self.confusion = torch.zeros((self.n, self.n), dtype=torch.int64)

    def _code(self, label: Union[int, str], role: str) -> int:
        """Resolve a label to a column index.

        Labels arrive as integer codes everywhere else in this codebase
        (`NOT_ACCURATE, IRRELEVANT, ACCURATE = 0, 1, 2`, and `SciFactMetrics`
        works in codes), while `class_names` is only a display mapping. Accepting
        both keeps the call sites honest instead of forcing one representation.
        """
        if isinstance(label, bool):
            raise TypeError(f"{role} label {label!r} is a bool, not a label")
        if isinstance(label, int):
            if not 0 <= label < self.n:
                raise KeyError(f"{role} label code {label} outside 0..{self.n - 1}")
            return label
        if label not in self.index:
            raise KeyError(f"{role} label {label!r} not in class_names")
        return self.index[label]

    def update(self, gold: List[Union[int, str]], pred: List[Union[int, str]]):
        for g, p in zip(gold, pred):
            gi, pi = self._code(g, "gold"), self._code(p, "pred")
            # row = gold, col = pred
            self.confusion[gi, pi] += 1

    def reset(self):
        self.confusion.zero_()

    def compute(self) -> Dict[str, object]:
        conf = self.confusion
        support = conf.sum(dim=1)
        predicted = conf.sum(dim=0)

        per_class = {}
        f1s = []
        for i, name in enumerate(self.class_names):
            tp = int(conf[i, i])
            fp = int(conf[:, i].sum()) - tp
            fn = int(conf[i, :].sum()) - tp
            p = safe_divide(tp, tp + fp)
            r = safe_divide(tp, tp + fn)
            f1 = safe_divide(2 * p * r, p + r)
            per_class[name] = {
                "support": int(support[i]),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1),
            }
            if support[i] > 0:
                f1s.append(float(f1))

        total = int(conf.sum())
        correct = int(conf.diagonal().sum())
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

        out = {
            "accuracy": safe_divide(correct, total),
            "macro_f1": macro_f1,
            "n": total,
            "per_class": per_class,
            "confusion_matrix": conf.tolist(),
            "class_names": self.class_names,
        }

        if self.positive is not None and self.positive in self.index:
            i = self.index[self.positive]
            tp = int(conf[i, i])
            fp = int(conf[:, i].sum()) - tp
            fn = int(conf[i, :].sum()) - tp
            out["positive_class"] = {
                "name": self.positive,
                "precision": float(safe_divide(tp, tp + fp)),
                "recall": float(safe_divide(tp, tp + fn)),
                "support": int(support[i]),
            }
        return out


class CoverageTracker:
    """
    Tracks answered vs abstained/undetermined so the spec's coverage
    requirement is never violated: a reported accuracy must always travel with
    its coverage.

    `NEI` is MultiVerS's structural escape hatch -- the model declares "this
    citation instance carries no checkable evidence" -- so NEI predictions are
    counted as *not answered* by default, which is the honest reading.
    """

    def __init__(self, treat_nei_as_abstain: bool = True):
        self.treat_nei_as_abstain = treat_nei_as_abstain
        self.total = 0
        self.answered = 0
        self.abstained = 0
        self.abstain_by_reason: Dict[str, int] = {}

    def update(self, predicted_labels, *, abstain_reasons: Optional[List[str]] = None):
        for i, lab in enumerate(predicted_labels):
            lab = int(lab)
            self.total += 1
            reason = None
            if abstain_reasons is not None and abstain_reasons[i] is not None:
                reason = abstain_reasons[i]
            elif self.treat_nei_as_abstain and lab == NEI:
                reason = "predicted_nei"
            if reason is None:
                self.answered += 1
            else:
                self.abstained += 1
                self.abstain_by_reason[reason] = self.abstain_by_reason.get(reason, 0) + 1

    def compute(self) -> Dict[str, object]:
        return {
            "total": self.total,
            "answered": self.answered,
            "abstained": self.abstained,
            "abstain_rate": float(safe_divide(self.abstained, self.total)),
            "coverage": float(safe_divide(self.answered, self.total)),
            "abstain_by_reason": dict(self.abstain_by_reason),
        }


class EvidenceRecallAtK:
    """
    Evidence Recall@k in the sense the spec requires: of the gold evidence
    sentences for an instance, what fraction appear in the model's top-k
    predicted sentences.

    This is deliberately NOT the same quantity as SciFactMetrics'
    `sentence_selection_recall`: that one is all-or-nothing per rationale GROUP,
    whereas this one is per-SENTENCE. Both are reported; conflating them would be
    a reporting error.
    """

    def __init__(self, ks: List[int] = (1, 3, 5, 10)):
        self.ks = sorted(ks)
        self.hits = {k: 0 for k in self.ks}
        self.gold_total = 0
        self.n_instances = 0

    def update(self, gold_sentence_idx: List[int], ranked_pred_idx: List[int]):
        """`ranked_pred_idx` is the model's sentences ordered best-first."""
        gold = {int(g) for g in gold_sentence_idx if int(g) >= 0}
        if not gold:
            # No evaluable evidence: excluded, and counted separately by the caller.
            return
        self.n_instances += 1
        self.gold_total += len(gold)
        for k in self.ks:
            top = {int(i) for i in ranked_pred_idx[:k]}
            self.hits[k] += len(gold & top)

    def compute(self) -> Dict[str, object]:
        return {
            f"evidence_recall@{k}": float(safe_divide(self.hits[k], self.gold_total))
            for k in self.ks
        } | {
            "gold_sentences": self.gold_total,
            "instances_with_gold": self.n_instances,
        }