"""生成「不改支持关系」的对照编辑（null edit），用于给 MPU-4 的翻转率定基线。

动机：把证据句改成不再支持后，模型有 98.5% 仍判 ACCURATE。但这个数字单独看
没有意义——任何一次编辑都可能让模型抖动。必须知道：**一次保持了支持关系的
编辑，会让模型翻车的概率是多少？**

如果 null edit 的翻车率 ≈ 支持破坏编辑的翻车率，说明模型根本分不清「改了但意思
没变」与「改得意思反了」——这是一个比「模型不敏感」更锋利、也更难反驳的结论。

设计：复用 perturbed_{split}.jsonl 的实例集合（保证分母一致，可直接配对比较），
对**同一条金标证据句**施加一个保义编辑：
  null_numfmt   5.2%  → 5.20%        （补零，值不变）
  null_ci       (95% CI → (95% confidence interval
  null_syn      increased → rose 等   （安全同义词表）
每条只施加一个，按优先级取第一个可行的。

输出 schema 与 perturbed_*.jsonl 完全一致，label 仍为 ACCURATE，
故可直接喂给 ci_eval_perturb.py（其 flip 定义为「扰动侧判 NOT_ACCURATE」，
对 null edit 而言这个数就是编辑噪声率）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ci_data  # noqa: E402

SYN = [
    # 只保留"名词 / 介词 / 过去式动词"的替换，且语法位置不随上下文变化
    ("patients", "subjects"), ("participants", "subjects"),
    ("individuals", "persons"), ("cases", "instances"),
    ("study", "trial"), ("studies", "trials"),
    ("results", "findings"), ("result", "finding"),
    ("levels", "concentrations"), ("level", "concentration"),
    ("group", "cohort"), ("groups", "cohorts"),
    ("analysis", "assessment"), ("analyses", "assessments"),
    ("methods", "approaches"), ("method", "approach"),
    ("samples", "specimens"), ("sample", "specimen"),
    ("therapy", "treatment"), ("treatment", "therapy"),
    ("outcomes", "results"), ("outcome", "result"),
    ("effect", "impact"), ("effects", "impacts"),
    ("purpose", "aim"),
    ("disease", "condition"), ("diseases", "conditions"),
    ("common", "frequent"), ("large", "substantial"), ("small", "modest"),
    ("during", "throughout"), ("after", "following"), ("before", "prior to"),
    ("because", "since"), ("although", "though"), ("among", "in"),
    # 过去式动词，论元结构兼容
    ("showed", "demonstrated"), ("reported", "described"),
    ("observed", "noted"), ("found", "identified"), ("used", "employed"),
    ("evaluated", "assessed"),
    ("examined", "investigated"), ("performed", "conducted"),
]

US_PREF = [("prior to", "before"), ("throughout", "during")]

WORDNUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
           7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
           12: "twelve", 15: "fifteen", 20: "twenty", 30: "thirty",
           40: "forty", 50: "fifty", 100: "one hundred"}

DEC_RE = re.compile(r"(?<![\w.])(\d+\.\d)(?![\d])")
CI_RE = re.compile(r"\(\s*95%\s*CI\b")
PCT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
INT_RE = re.compile(r"(?<![\w.\-])(\d{1,3})(?![\d.])")


def _case(src, dst):
    """保持首字母大小写，防止句首替换后小写开头。"""
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _apply(sent):
    """返回 (new_sent, op, before, after) 或 None。"""
    m = CI_RE.search(sent)
    if m:
        return (sent[:m.start()] + "(95% confidence interval" + sent[m.end():],
                "null_ci", m.group(0), "(95% confidence interval")

    m = PCT_RE.search(sent)
    if m:
        old = m.group(0)
        return (sent[:m.start()] + "%s percent" % m.group(1) + sent[m.end():],
                "null_pctword", old, "%s percent" % m.group(1))

    low = sent.lower()
    for old, new in SYN:
        i = low.find(old)
        while i >= 0:
            lb = i == 0 or not sent[i - 1].isalnum()
            rb = i + len(old) >= len(sent) or not sent[i + len(old)].isalnum()
            if lb and rb:
                rep = _case(sent[i:i + len(old)], new)
                return (sent[:i] + rep + sent[i + len(old):],
                        "null_syn", sent[i:i + len(old)], rep)
            i = low.find(old, i + 1)

    m = DEC_RE.search(sent)
    if m:
        old = m.group(1)
        return (sent[:m.start()] + old + "0" + sent[m.end():],
                "null_numfmt", old, old + "0")

    for m in INT_RE.finditer(sent):
        v = int(m.group(1))
        if v in WORDNUM:
            return (sent[:m.start()] + WORDNUM[v] + sent[m.end():],
                    "null_numword", m.group(1), WORDNUM[v])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--perturbed-in", required=True,
                    help="扰动 jsonl（只取实例集合与其 selected）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args()

    instances, _p, _r = ci_data.load_dataset(args.annotations)
    by_id = {i.instance_id: i for i in instances}

    rows = [json.loads(l) for l in open(args.perturbed_in, encoding="utf-8")]
    out, n_fail = [], 0
    from collections import Counter
    cnt = Counter()

    for r in rows:
        base = by_id[r["base_instance_id"]]
        ev = list(base.evidence_sent_idx)
        if not ev:
            n_fail += 1
            continue
        ev = ev[0]
        got = _apply(base.sentences[ev])
        if got is None:
            n_fail += 1
            continue
        new_sent, op, before, after = got

        sel = list(r["selected"])
        pos = {o: j for j, o in enumerate(sel)}
        if ev in pos:
            epos = pos[ev]
            injected = False
        else:
            sel[-1] = ev
            epos = len(sel) - 1
            injected = True

        sents = list(base.sentences)
        sents[ev] = new_sent

        out.append({
            "instance_id": "%s::n1" % base.instance_id,
            "base_instance_id": base.instance_id,
            "split": args.split,
            "claim": base.claim,
            "sentences": sents,
            "selected": sel,
            "label": "ACCURATE",
            "base_label": "ACCURATE",
            "evidence_idx": epos if isinstance(epos, list) else [epos],
            "operator": op,
            "edit": {"sent_idx": ev, "op": op, "before": before, "after": after},
            "injected": injected,
        })
        cnt[op] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[null] %s: %d/%d 可施加（%d 无法施加）  ops=%s"
          % (args.split, len(out), len(rows), n_fail, dict(cnt)), flush=True)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
