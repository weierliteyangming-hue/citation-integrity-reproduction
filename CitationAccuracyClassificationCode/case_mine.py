"""Mine >=10 representative case analyses from the reproduction runs.

Emits a COMPACT digest only — full text is truncated hard, because the goal is
to pick which cases to write up, not to read all 606 predictions into context.
"""
import json, os, re, sys, collections

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "..", "..", "results")
ANN = os.path.join(BASE, "..", "Data", "annotations.zip")

sys.path.insert(0, BASE)
from ci_data import load_dataset, FINE_LABELS, LABEL_3WAY, CLASS_NAMES  # noqa

RUN = "abl_rationale1"
EP = 5
CUT = 260  # chars, hard


def cut(s, n=CUT):
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[:n] + " […]"


instances = load_dataset(ANN)[0]
by_id = {i.instance_id: i for i in instances}
CODE = {"NOT_ACCURATE": 0, "IRRELEVANT": 1, "ACCURATE": 2}
def conf(p):
    return p["label_probs"][CODE[p["pred_label"]]] or 0.0

preds = [json.loads(l) for l in open(
    os.path.join(RESULTS, RUN, "preds_test_ep%d.jsonl" % EP), encoding="utf-8")]
pred_by_id = {p["instance_id"]: p for p in preds}
print("loaded %d instances, %d preds (test split only)" % (len(instances), len(preds)))

out = collections.OrderedDict()

# ---------------------------------------------------------------- evidence miss
# gold evidence sentence NOT among the retrieved candidates the model saw.
miss = []
for p in preds:
    gold = [i for i in p["gold_evidence_idx"] if i > 0]
    if not gold:
        continue
    hit = [g for g in gold if g in set(p["selected"])]
    if not hit and p["gold_label"] != p["pred_label"]:
        miss.append((len(gold) - len(hit), p))
miss.sort(key=lambda t: -t[0])
out["A. 证据遗漏：检索未把全部金标证据送进候选，且判错"] = [p for _, p in miss[:6]]

# --------------------------------------------------- NOT_ACCURATE -> ACCURATE
# the dangerous direction: an inaccurate citation called accurate, at high
# confidence. Report the most confident ones.
danger = [p for p in preds if p["gold_label"] == "NOT_ACCURATE" and p["pred_label"] == "ACCURATE"]
danger.sort(key=lambda p: -conf(p))
out["B. 支持误判：金标 NOT_ACCURATE 被高置信判成 ACCURATE"] = danger[:6]

# ------------------------------------------------- ACCURATE -> NOT_ACCURATE
false_alarm = [p for p in preds if p["gold_label"] == "ACCURATE" and p["pred_label"] == "NOT_ACCURATE"]
false_alarm.sort(key=lambda p: -conf(p))
out["C. 支持误判：金标 ACCURATE 被误报成 NOT_ACCURATE"] = false_alarm[:4]

# ------------------------------------------------------- IRRELEVANT missed
# NEI is the weakest class in every configuration (recall .12-.24).
nei = [p for p in preds if p["gold_label"] == "IRRELEVANT"]
nei.sort(key=lambda p: (CODE[p["pred_label"]], -conf(p)))
out["D. 最弱类：金标 IRRELEVANT/NEI 的判错（test 支持仅 50）"] = nei[:6]

# ------------------------------------------- numeric / condition omission
NUM = re.compile(r"\d")
HEDGE = re.compile(
    r"\b(only|at most|no more than|may|might|suggest|appear|could|in vitro|"
    r"mice|mouse|preliminary|above|below|up to|requires?|limited to|not |except)\b",
    re.I)
nco = []
for p in preds:
    if p["gold_label"] != "NOT_ACCURATE":
        continue
    inst = by_id[p["instance_id"]]
    ev = " ".join(inst.evidence_texts) or " ".join(
        inst.sentences[i] for i in p["gold_evidence_idx"] if 0 < i < len(inst.sentences))
    nums_gold = set(NUM.findall(ev))
    nums_claim = set(NUM.findall(p["claim"]))
    if not nums_gold & nums_claim:
        continue
    if HEDGE.search(ev[:1200]) and inst.fine_label in (
            "NOT_SUBSTANTIATE", "OVERSIMPLIFY", "MISQUOTE", "CONTRADICT"):
        nco.append(p)
nco.sort(key=lambda p: -conf(p))
out["E. 数值/条件遗漏：金标证据含数字且带保留语或限定条件"] = nco[:6]

# ------------------------------------------------------- parse degradation
bare, structural = [], []
for i in instances:
    if i.split != "Test":
        continue
    if i.marker_span_text.strip().isdigit() and not i.evidence_seg_idx:
        bare.append(i)
    if any(s in ("structural", "miss") for s in i.loc_strategies):
        structural.append(i)
out["F. 解析退化：内联标记只是上标数字，且无证据段可解析"] = bare[:3]
out["G. 解析退化：证据段锚到标题/图注碎片，无法定位到句子"] = structural[:3]

# ------------------------------------------------------------------- print
def show(seq):
    for p in seq:
        inst = by_id[p["instance_id"]]
        gold = [i for i in p["gold_evidence_idx"] if i > 0]
        ev = inst.evidence_texts or [
            inst.sentences[i] for i in p["gold_evidence_idx"] if 0 < i < len(inst.sentences)]
        pl = p["pred_label"]
        print("  [%s %s] marker=%r fine=%s gold=%s pred=%s conf=%.3f" % (
            inst.split, inst.instance_id, inst.marker_span_text[:22],
            inst.fine_label, p["gold_label"], pl, conf(p)))
        print("    claim : %s" % cut(p["claim"]))
        print("    gold-ev (sentence idx %s, in selected=%s): %s" % (
            gold, [g in set(p["selected"]) for g in gold], cut(" ".join(ev))))
        print("    ranked top3 sent idx: %s   n_sent seen=%d/%d" % (
            p["ranked_pred_idx"][:3], p["n_sentences_seen"], len(inst.sentences)))


def show_inst(seq):
    for tup in seq:
        i = tup[0] if isinstance(tup, tuple) else tup
        print("  [%s %s] cited=%s citing=%s" % (
            i.split, i.instance_id, i.cited_paper_id, i.citing_paper_id))
        print("    marker=%r  label=%s" % (i.marker_span_text[:60], i.fine_label))
        print("    claim : %s" % cut(i.claim))
        print("    evseg : %s   loc=%s" % (cut(" ".join(i.evidence_texts)), i.loc_strategies))


for name, seq in out.items():
    print("\n" + "=" * 78)
    print(name)
    print("=" * 78)
    if seq and isinstance(seq[0], dict):
        show(seq)
    else:
        show_inst(seq)

with open(os.path.join(BASE, "case_digest.txt"), "w", encoding="utf-8") as fh:
    fh.write("case digest regenerated\n")
print("\ncategories:", {k: len(v) for k, v in out.items()})