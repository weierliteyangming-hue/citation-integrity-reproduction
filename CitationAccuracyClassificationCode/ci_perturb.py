"""MPU-4：扰动数据生成器（P4）。

从"金标 ACCURATE（被支持）"的实例出发，只在**证据句**上施加扰动，使该证据
不再支持原 claim，得到一个标签确定翻转的 hard negative。

三条设计原则（决定这份数据能不能用）：

1. **只扰动共享锚点。** claim 与证据句必须共享数值 / 方向极性 / 人群-疾病词，
   且只改证据一侧。这样"不再支持"由构造保证，不依赖人的判断。

2. **不做表层错配。** 单纯改一个数字（claim 说 5.2%、证据改成 8.7%）会被
   字符串比对直接识破，模型学到的是捷径而不是数值推理，且在真实测试集上
   不迁移——这正是我们一直在反对的"假改进"。因此数值类扰动只在
   **证据句内部做关系扰动**：交换两个同单位数值（方向反转，两个数都还在）、
   或改变被减数使声称的百分比对不上（claim 的 40% 还在，证据的两个数也还在，
   但算出来不是 40%）。

3. **算子按可验证性排序**：num_pair_swap / num_arith（能算出矛盾）
   > dir_polarity（方向反了）> qual_swap（人群被换）> neg_insert（启发式，
   单独统计，不计入主集）。

用法：
  python ci_perturb.py --annotations ../Data/annotations.zip \
      --preds-dir ../../results/baseline_topk20 --splits Dev,Test \
      --out-dir ../../perturb
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ci_data  # noqa: E402

# ---------------- 方向极性 ----------------

UP_WORDS = [
    "increase", "increased", "increases", "increasing", "rise", "rises", "rose",
    "rising", "higher", "high", "greater", "gain", "gains", "gained",
    "improve", "improves", "improved", "improvement", "elevate", "elevated",
    "superior", "beneficial", "benefit", "more", "longer", "larger", "excess",
]
DOWN_WORDS = [
    "decrease", "decreased", "decreases", "decreasing", "decline", "declined",
    "declines", "declining", "fall", "falls", "fell", "falling", "lower", "low",
    "lowered", "less", "fewer", "reduce", "reduces", "reduced", "reduction",
    "drop", "drops", "dropped", "worsen", "worsened", "deterioration",
    "inferior", "harmful", "shorter", "smaller", "deficit",
]
UP, DOWN = set(UP_WORDS), set(DOWN_WORDS)
ANTONYM = {
    "increase": "decrease", "increased": "decreased", "increases": "decreases",
    "increasing": "decreasing", "rise": "fall", "rises": "falls",
    "rose": "fell", "rising": "falling", "higher": "lower", "high": "low",
    "greater": "smaller", "gain": "loss", "gains": "losses", "gained": "lost",
    "improve": "worsen", "improves": "worsens", "improved": "worsened",
    "improvement": "deterioration", "elevate": "lower", "elevated": "lowered",
    "superior": "inferior", "beneficial": "harmful", "benefit": "harm",
    "more": "less", "longer": "shorter", "larger": "smaller",
    "excess": "deficit", "decrease": "increase", "decreased": "increased",
    "decreases": "increases", "decreasing": "increasing", "decline": "rise",
    "declined": "rose", "declines": "rises", "declining": "rising",
    "fall": "rise", "falls": "rises", "fell": "rose", "falling": "rising",
    "lower": "higher", "low": "high", "lowered": "raised", "less": "more",
    "fewer": "more", "reduce": "increase", "reduces": "increases",
    "reduced": "increased", "reduction": "increase", "drop": "increase",
    "drops": "increases", "dropped": "increased", "worsen": "improve",
    "worsened": "improved", "deterioration": "improvement",
    "inferior": "superior", "harmful": "beneficial", "shorter": "longer",
    "smaller": "larger", "deficit": "excess",
}

# 人群 / 疾病 / 年龄替换对：换一侧即意味着研究人群不同 ⇒ 不再支持
SCOPE_SWAPS = {
    "type 2 diabetes": "type 1 diabetes",
    "type 1 diabetes": "type 2 diabetes",
    "breast cancer": "lung cancer",
    "lung cancer": "breast cancer",
    "prostate cancer": "colon cancer",
    "colorectal cancer": "gastric cancer",
    "hypertension": "hypotension",
    "obesity": "underweight",
    "overweight": "underweight",
    "covid-19": "influenza",
    "sars-cov-2": "influenza A",
    "alzheimer": "parkinson",
    "parkinson": "alzheimer",
    "depression": "anxiety",
    "anxiety": "depression",
    "stroke": "myocardial infarction",
    "myocardial infarction": "stroke",
    "asthma": "chronic obstructive pulmonary disease",
    "chronic obstructive pulmonary disease": "asthma",
    "sepsis": "pneumonia",
    "pneumonia": "sepsis",
    "children": "elderly adults",
    "pediatric": "geriatric",
    "adolescents": "older adults",
    "older adults": "adolescents",
    "elderly": "young adults",
    "young adults": "elderly",
    "men": "women",
    "women": "men",
    "male": "female",
    "female": "male",
    "boys": "girls",
    "girls": "boys",
}

CLAIM_PCT_RES = [
    re.compile(r"(?:increas\w*|decreas\w*|reduc\w*|ris\w*|rose|drop\w*|declin\w*)"
               r"[^.]{0,40}?by\s+(\d+(?:\.\d+)?)\s*%", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:increase|decrease|reduction|rise|drop|decline)",
               re.I),
]

NUM_RE = re.compile(
    r"(?<![\w.\-−])(\d+(?:\.\d+)?)\s*(%|percent|mg|g|kg|ml|mmhg|years?|fold|days?)?",
    re.I)
AUX_BE = r"(is|are|was|were|been|being)"
AUX_HAVE = r"(has|have|had)"
AUX_MOD = r"(can|could|may|might|must|should|would|will)"
VERB3 = r"(suggests?|shows?|indicates?|demonstrates?|finds?|reports?|reveals?)"
VERB_PAST = r"(suggested|showed|indicated|demonstrated|found|reported|revealed)"


# ---------------- 数值抽取（排除标识符） ----------------

def _plausible(text: str, m) -> bool:
    """拒绝 293T、HIV-1、p53、IL-6 这类标识符里的数字。"""
    s, e = m.start(), m.end()
    if s > 0 and text[s - 1] in "-−_/":
        return False
    if e < len(text) and text[e].isalpha():
        return False
    if s > 0 and text[s - 1].isalpha():
        return False
    # 参考文献编号 / 括号内编号：两侧紧邻方括号或圆括号
    if s > 0 and text[s - 1] == "[":
        return False
    if e < len(text) and text[e] in "])":
        return False
    if s > 0 and text[s - 1] in ",;[" and e < len(text) and text[e] == "]":
        return False
    core = re.sub(r"[^\d.]", "", m.group(0))
    if core.startswith("0") and len(core) > 1 and "." not in core:
        return False
    return True


def find_nums(text: str):
    """返回 [(start, end, value, unit_key, raw_text)]。"""
    out = []
    for m in NUM_RE.finditer(text):
        if not _plausible(text, m):
            continue
        core = re.sub(r"[^\d.]", "", m.group(0))
        try:
            v = float(core)
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        unit = {"percent": "%", "year": "years", "day": "days"}.get(unit, unit)
        raw = m.group(0).rstrip()
        out.append((m.start(), m.start() + len(raw), v, unit, raw))
    return out


def _decimals(raw: str) -> int:
    core = re.sub(r"[^\d.]", "", raw)
    return min(2, len(core.split(".")[1])) if "." in core else 0


def _fmt(v: float, dec: int) -> str:
    return ("%." + str(dec) + "f") % v


def _replace_spans(text: str, edits):
    """edits = [(start, end, new_str)]，从右到左替换，保证偏移不串。"""
    out = text
    for s, e, new in sorted(edits, key=lambda t: -t[0]):
        out = out[:s] + new + out[e:]
    return out


# ---------------- 算子 ----------------

def _substantive(num):
    """真实比较里的数值：带单位，或者是小数。纯整数多半是编号或计数。"""
    raw, unit = num[4], num[3]
    return bool(unit) or ("." in re.sub(r"[^\d.]", "", raw))


def num_pair_swap(claim, sent):
    """证据句里两个同单位数值互换 ⇒ 方向反转，而两个数都还在句子里。

    不做"改掉一个数"的版本：那样字符串比对就能识破。
    只取实质数值（有单位或小数）且彼此相距 200 字符以内的一对，取最靠前的一对，
    否则会命中参考文献编号。
    """
    nums = [n for n in find_nums(sent) if _substantive(n)]
    if len(nums) < 2:
        return None
    # claim 里必须含有这一对中的至少一个数——否则交换不影响 claim 是否被支持，
    # 例如把两个 p 值互换而 claim 根本没提 p 值，那样的负例是假的。
    cvals = [n[2] for n in find_nums(claim)]
    for i in range(len(nums) - 1):
        a, b = nums[i], nums[i + 1]
        if a[3] != b[3] or a[4] == b[4]:
            continue
        if b[0] - a[1] > 200:
            continue
        if not any(abs(cv - x[2]) < 1e-9 for x in (a, b) for cv in cvals):
            continue
        new = _replace_spans(sent, [(a[0], a[1], b[4]), (b[0], b[1], a[4])])
        return new, {"op": "num_pair_swap", "unit": a[3] or "(none)",
                     "pair": [a[4], b[4]], "gap": b[0] - a[1]}
    return None


def claim_pct(claim: str):
    for rx in CLAIM_PCT_RES:
        m = rx.search(claim)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def num_arith(claim, sent):
    """claim 声称变化 p%；证据句两个数 a→b 的实测变化与 p 相符才算真支持，
    再把 b 改掉使实测变化偏离 p 达 20 个百分点。两个数都保留在句子里。"""
    p = claim_pct(claim)
    if p is None:
        return None
    nums = find_nums(sent)
    if len(nums) < 2:
        return None
    subs = [n for n in nums if _substantive(n)]
    if len(subs) < 2:
        return None
    a, b = subs[-2], subs[-1]
    if a[2] <= 0 or a[3] != b[3]:
        return None
    actual = (b[2] - a[2]) / a[2] * 100.0
    if abs(abs(actual) - p) > 5.0:
        return None
    sign = 1.0 if actual >= 0 else -1.0
    new_b = a[2] * (1 + sign * (p + 20.0) / 100.0)
    if new_b <= 0:
        new_b = a[2] * (1 - sign * (p + 20.0) / 100.0)
    if new_b <= 0:
        return None
    dec = _decimals(b[4])
    new = _replace_spans(sent, [(b[0], b[1], _fmt(new_b, dec) + (b[3] or ""))])
    return new, {"op": "num_arith", "claimed_pct": p,
                 "actual_pct": round(actual, 2),
                 "b_old": b[4], "b_new": _fmt(new_b, dec)}


def _polarity(text: str):
    """返回 (pos_hits, neg_hits)，元素是 (start, end, word)。"""
    pos, neg = [], []
    for m in re.finditer(r"\b([A-Za-z]+)\b", text):
        w = m.group(1).lower()
        if w in UP:
            pos.append((m.start(), m.end(), w))
        elif w in DOWN:
            neg.append((m.start(), m.end(), w))
    return pos, neg


def dir_polarity(claim, sent):
    """claim 与证据句的方向极性相同 ⇒ 把证据句的那个词换成反义，构成矛盾。"""
    cpos, cneg = _polarity(claim)
    spos, sneg = _polarity(sent)
    if cpos and spos:
        s0, s1, w = spos[0]
        new_w = ANTONYM.get(w, "decreased")
        return (_replace_spans(sent, [(s0, s1, new_w)]),
                {"op": "dir_polarity", "pol": "UP", "old": w, "new": new_w})
    if cneg and sneg:
        s0, s1, w = sneg[0]
        new_w = ANTONYM.get(w, "increased")
        return (_replace_spans(sent, [(s0, s1, new_w)]),
                {"op": "dir_polarity", "pol": "DOWN", "old": w, "new": new_w})
    return None


def qual_swap(claim, sent):
    """人群/疾病词在 claim 与证据句中各只出现一次，才换（避免多处提及时语义混乱）。"""
    cl, sl = claim.lower(), sent.lower()
    for term, repl in SCOPE_SWAPS.items():
        pat = r"\b%s\b" % re.escape(term)
        if len(re.findall(pat, cl)) != 1 or len(re.findall(pat, sl)) != 1:
            continue
        m = re.search(pat, sent, re.I)
        if not m:
            continue
        return (_replace_spans(sent, [(m.start(), m.end(), repl)]),
                {"op": "qual_swap", "old": term, "new": repl})
    return None


def neg_insert(claim, sent):
    """在证据句的谓语上插入否定。必须是合法英语，否则模型学的是语法噪声。"""
    cpos, cneg = _polarity(claim)
    if not (cpos or cneg):
        return None
    for rx, build in (
        (re.compile(r"\b%s\b" % AUX_BE, re.I), lambda w: w + " not"),
        (re.compile(r"\b%s\b" % AUX_HAVE, re.I), lambda w: w + " not"),
        (re.compile(r"\b%s\b" % AUX_MOD, re.I), lambda w: w + " not"),
        (re.compile(r"\b(%s)\b" % VERB3, re.I),
         lambda w: "does not " + _strip_s(w)),
        (re.compile(r"\b(%s)\b" % VERB_PAST, re.I),
         lambda w: "did not " + w),
    ):
        for m in rx.finditer(sent):
            if m.start() < 6:
                continue
            rep = build(m.group(0))
            return (_replace_spans(sent, [(m.start(), m.end(), rep)]),
                    {"op": "neg_insert", "old": m.group(0), "new": rep})
    return None


def _strip_s(w: str) -> str:
    return w[:-1] if w.lower().endswith("s") else w


# 顺序即优先级：前面的可由构造验证，越靠前越可信
OPS = [
    ("num_pair_swap", num_pair_swap),
    ("num_arith", num_arith),
    ("dir_polarity", dir_polarity),
    ("qual_swap", qual_swap),
    ("neg_insert", neg_insert),
]

# 启发式算子：单独统计，默认不并入主集
HEURISTIC = {"neg_insert"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--splits", default="Dev,Test")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--include-heuristic", action="store_true",
                    help="把 neg_insert 也写入主集（默认只写入 *_heur.jsonl）")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    instances, _p, _r = ci_data.load_dataset(args.annotations)
    by_split = defaultdict(dict)
    for inst in instances:
        by_split[inst.split][inst.instance_id] = inst
    print("[load] %s" % {k: len(v) for k, v in by_split.items()}, flush=True)

    all_stats = {"splits": {}, "totals": Counter()}

    for split in [s.strip() for s in args.splits.split(",")]:
        pool = by_split.get(split, {})
        preds = {}
        pth = os.path.join(args.preds_dir, "preds_%s_ep5.jsonl" % split.lower())
        with open(pth, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                preds[r["instance_id"]] = r

        main_rows, heur_rows = [], []
        s = {"n_instances": len(pool), "n_accurate": 0, "n_no_anchor": 0,
             "n_gold_missing": 0, "by_op": Counter()}

        for iid, inst in pool.items():
            if str(inst.label_3way).upper() not in ("ACCURATE", "2"):
                continue
            s["n_accurate"] += 1
            gold = [j for j in inst.evidence_sent_idx
                    if 0 <= j < len(inst.sentences)]
            if not gold:
                s["n_gold_missing"] += 1
                continue

            hit = None
            for j in gold:
                for name, fn in OPS:
                    try:
                        r = fn(inst.claim, inst.sentences[j])
                    except Exception:
                        r = None
                    if r:
                        hit = (j, name, r[0], r[1])
                        break
                if hit:
                    break
            if not hit:
                s["n_no_anchor"] += 1
                continue

            j, name, sent_new, edit = hit
            selected = list(preds.get(iid, {}).get("selected", []))
            sents = list(inst.sentences)
            sents[j] = sent_new
            if j in selected:
                sel, injected = selected, False
            else:
                sel = (selected[:-1] + [j]) if selected else [j]
                injected = True

            row = {
                "instance_id": iid + "::p1",
                "base_instance_id": iid,
                "split": split,
                "claim": inst.claim,
                "sentences": sents,
                "selected": sel,
                "label": "NOT_ACCURATE",
                "base_label": "ACCURATE",
                "evidence_idx": [j],
                "operator": name,
                "edit": {"sent_idx": j, **edit, "before": inst.sentences[j],
                         "after": sent_new},
                "injected": injected,
            }
            if name in HEURISTIC and not args.include_heuristic:
                heur_rows.append(row)
            else:
                main_rows.append(row)
                s["by_op"][name] += 1

        for rows, suffix in ((main_rows, ""), (heur_rows, "_heur")):
            out = os.path.join(args.out_dir,
                               "perturbed_%s%s.jsonl" % (split.lower(), suffix))
            with open(out, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        s["by_op"] = dict(s["by_op"])
        s["n_main"] = len(main_rows)
        s["n_heuristic"] = len(heur_rows)
        s["coverage_of_accurate"] = len(main_rows) / max(1, s["n_accurate"])
        s["injected"] = sum(1 for r in main_rows if r["injected"])
        all_stats["splits"][split] = s
        print("[%s] accurate=%d -> main=%d (%.1f%%), heuristic=%d  ops=%s"
              % (split, s["n_accurate"], len(main_rows),
                 100.0 * s["coverage_of_accurate"], len(heur_rows), s["by_op"]),
              flush=True)
        print("      no_anchor=%d gold_missing=%d injected=%d"
              % (s["n_no_anchor"], s["n_gold_missing"], s["injected"]), flush=True)

    all_stats["totals"] = {k: v for k, v in all_stats["totals"].items()}
    with open(os.path.join(args.out_dir, "perturb_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(all_stats, f, ensure_ascii=False, indent=2)
    print("[done] %s/perturb_stats.json" % args.out_dir, flush=True)


if __name__ == "__main__":
    main()
