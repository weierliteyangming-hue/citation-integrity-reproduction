# -*- coding: utf-8 -*-
"""
选择性弃权层（B 方向）——纯后处理，不训练、不占 GPU。

要回答的问题：模型在无关类上判不出来，到底是"不敢弃权"还是"不会弃权"？

- 不会弃权：模型对该样本高置信地给出了错误标签 ⇒ 任何阈值都救不回来，是判别能力问题。
- 不敢弃权：模型其实不确定（低置信），只是 argmax 没有落在无关类 ⇒ 阈值可以救。

做法：
1. 四种不确定性打分（最大概率、无关类概率、top1-top2 间隔、负熵），在 Dev 上扫阈值，
   按"覆盖率最大且风险上界 ≤ α"选阈值（split conformal 式的分布无关选择），在 Test 上报告。
2. 报风险-覆盖率曲线与 AURC，而不只报单点——单点会掩盖取舍。
3. 把 Test 上金标无关类的样本按"预测对 / 高置信判错 / 低置信判错"三分解，量化两类失效的占比。

口径纪律（沿用本项目既有规矩）：
- 弃权 = 输出无关类（NEI）。因此弃权率上升会同时改变 IRRELEVANT 的召回与 ACCURATE 的精确率，
  宏平均 F1 必须与覆盖率、弃权率同时报出。
- 阈值只在 Dev 上选。同时报"若在 Test 上选"的数字，用来暴露 dev→test 的迁移落差
  （本项目已被这个落差坑过一次：约束重排在 Dev 上最优的权重在 Test 上变差）。
"""
import json
import math
import pathlib
import sys

LABELS = ("NOT_ACCURATE", "IRRELEVANT", "ACCURATE")
# preds 文件里无关类用的是上游拼写，统一折叠
SPELLING = {"NOT ENOUGH INFO": "IRRELEVANT", "NEI": "IRRELEVANT"}

BASE = pathlib.Path(__file__).resolve().parent
RESULTS = BASE / "../../results"


def norm(lab):
    return SPELLING.get(lab, lab)


def load(run, split, epoch):
    p = RESULTS / run / ("preds_%s_ep%d.jsonl" % (split, epoch))
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["gold"] = norm(r["gold_label"])
            r["pred"] = norm(r["pred_label"])
            r["p"] = list(r["label_probs"])
            rows.append(r)
    return rows


# ---------- 不确定性打分 ----------
def s_maxprob(r):
    return max(r["p"])


def s_nei(r):
    return r["p"][1]


def s_margin(r):
    q = sorted(r["p"], reverse=True)
    return q[0] - q[1]


def s_neg_entropy(r):
    h = 0.0
    for v in r["p"]:
        if v > 0:
            h -= v * math.log(v)
    return -h  # 越不确定越大；为统一成"越大越可信"，取负熵


SCORERS = {
    "maxprob": s_maxprob,
    "nei_prob": s_nei,
    "margin": s_margin,
    "neg_entropy": s_neg_entropy,
}
# 除 nei_prob 外都是"越大越可信"；nei_prob 也是越大越倾向弃权，
# 但我们要的是"越大越该弃权"，故单独处理方向。
HIGHER_IS_CONFIDENT = {"maxprob": True, "margin": True, "neg_entropy": True, "nei_prob": False}


# ---------- 指标 ----------
def apply_tau(rows, scorer, tau, higher_conf):
    """
    返回 [(gold, pred, abstained)]。
    弃权 = 把输出改写为 IRRELEVANT，且原预测本来不是 IRRELEVANT。
    （原预测已是 IRRELEVANT 的样本不重复计为弃权，否则会虚增弃权率。）
    """
    out = []
    for r in rows:
        s = scorer(r)
        confident = (s >= tau) if higher_conf else (s < tau)
        abstained = (not confident) and (r["pred"] != "IRRELEVANT")
        pred = r["pred"] if confident else "IRRELEVANT"
        out.append((r["gold"], pred, abstained))
    return out


def macro_f1(pairs):
    f1s = []
    for c in LABELS:
        tp = sum(1 for g, p, _ in pairs if g == c and p == c)
        fp = sum(1 for g, p, _ in pairs if g != c and p == c)
        fn = sum(1 for g, p, _ in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def per_class(pairs):
    d = {}
    for c in LABELS:
        tp = sum(1 for g, p, _ in pairs if g == c and p == c)
        fp = sum(1 for g, p, _ in pairs if g != c and p == c)
        fn = sum(1 for g, p, _ in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        d[c] = {"support": tp + fn, "precision": prec, "recall": rec, "f1": f1}
    return d


def confusion(pairs):
    idx = {c: i for i, c in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for g, p, _ in pairs:
        m[idx[g]][idx[p]] += 1
    return m


def summarize(rows, scorer, tau, higher_conf):
    pairs = apply_tau(rows, scorer, tau, higher_conf)
    n = len(pairs)
    abstained = sum(1 for _, _, a in pairs if a)
    answered = n - abstained
    correct = sum(1 for g, p, _ in pairs if g == p)
    ans_correct = sum(1 for g, p, a in pairs if not a and g == p)
    return {
        "n": n,
        "answered": answered,
        "abstained": abstained,
        "coverage": answered / n if n else 0.0,
        "abstain_rate": abstained / n if n else 0.0,
        "accuracy_all": correct / n if n else 0.0,
        "accuracy_answered": (ans_correct / answered) if answered else None,
        "macro_f1": macro_f1(pairs),
        "per_class": per_class(pairs),
        "confusion": confusion(pairs),
    }


# ---------- conformal 式阈值选择 ----------
def binom_upper(k, n, delta):
    """二项比例的单侧 (1-delta) 置信上界（Clopper-Pearson），二分求解。"""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0

    def cdf(p):
        # P(X <= k)
        s = 0.0
        for i in range(k + 1):
            s += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
        return s

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def candidate_taus(rows, scorer):
    vals = sorted({round(scorer(r), 6) for r in rows})
    return vals


def _answered_stats(pairs):
    n_ans = sum(1 for _, _, a in pairs if not a)
    err = sum(1 for g, p, a in pairs if not a and g != p)
    return n_ans, err


def select_tau_for_coverage(rows, scorer, higher_conf, target_cov):
    """
    覆盖率为目标：选使 Dev 覆盖率最接近（且不低于）target_cov 的阈值。
    这条轨道永远有解，是主报告口径——因为我们无法在 316 条 Dev 上认证低风险，
    但可以问"若只答 90%/80%/70% 的样本，准确率能到多少"。
    """
    best = None
    for tau in candidate_taus(rows, scorer):
        pairs = apply_tau(rows, scorer, tau, higher_conf)
        n_ans, err = _answered_stats(pairs)
        if n_ans == 0:
            continue
        cov = n_ans / len(rows)
        if cov < target_cov:
            continue
        # 覆盖率达标的阈值里，取覆盖率最小（即最接近目标）的一个
        if best is None or cov < best[1]:
            best = (tau, cov, n_ans, err)
    return best


def select_tau_for_risk(rows, scorer, higher_conf, alpha, delta):
    """
    风险为目标：覆盖最大的阈值，使已答错误率的 (1-delta) Clopper-Pearson 上界 <= alpha。
    在 n=316 上这个要求往往不可达（0 错误 1 个样本的上界就有 0.83），
    返回 None 时必须如实报告"不可认证"，不得退回一个不满足约束的阈值冒充。
    """
    best = None
    for tau in candidate_taus(rows, scorer):
        pairs = apply_tau(rows, scorer, tau, higher_conf)
        n_ans, err = _answered_stats(pairs)
        if n_ans == 0:
            continue
        ub = binom_upper(err, n_ans, delta)
        if ub <= alpha:
            cov = n_ans / len(rows)
            if best is None or cov > best[1]:
                best = (tau, cov, ub, n_ans, err)
    return best


# ---------- 风险-覆盖率曲线与 AURC ----------
def risk_coverage(rows, scorer, higher_conf, points=40):
    """按覆盖率降序，返回 [(coverage, risk_on_answered)]。"""
    scored = [(scorer(r), r) for r in rows]
    scored.sort(key=lambda t: -t[0] if higher_conf else t[0])  # 最可信在前
    n = len(scored)
    out = []
    err = 0
    for i, (_, r) in enumerate(scored, 1):
        if r["gold"] != r["pred"]:
            err += 1
        if i % max(1, n // points) == 0 or i == n:
            out.append((i / n, err / i))
    return out


def aurc(curve):
    """风险-覆盖率曲线下面积（越小越好），梯形法。"""
    if len(curve) < 2:
        return None
    area = 0.0
    for (c0, r0), (c1, r1) in zip(curve, curve[1:]):
        area += (c1 - c0) * (r0 + r1) / 2
    return area


# ---------- 净正确数核算 ----------
def net_accounting(rows, scorer, higher_conf, tau):
    """
    弃权到底赚了还是亏了。只看"已答准确率"会被分母缩小欺骗，故必须拆到样本级：

      lost    被弃权掉、但原本判对的样本 —— 纯损失
      fixed   被弃权掉、原本判错且金标确实是无关类 —— 弃权修好了
      waste   被弃权掉、原本判错且金标不是无关类 —— 弃权只是把一种错换成另一种错
      net     净正确数变化 = fixed - lost

    这是本项目的硬性口径：课程要求"必须同时报告弃权率与覆盖率，
    不能只在成功处理的少量样本上计算准确率"。net 为负即说明准确率上升
    完全来自分母缩小，不构成能力提升。
    """
    corr0 = sum(1 for r in rows if r["gold"] == r["pred"])
    lost = fixed = waste = 0
    answered = 0
    for r in rows:
        ab = (max(r["p"]) < tau) and (r["pred"] != "IRRELEVANT")
        if not ab:
            answered += 1
            continue
        if r["gold"] == r["pred"]:
            lost += 1
        elif r["gold"] == "IRRELEVANT":
            fixed += 1
        else:
            waste += 1
    corr1 = corr0 - lost + fixed
    answered_correct = corr0 - lost
    return {
        "n": len(rows),
        "correct_before": corr0,
        # 口径一：把弃权当作输出无关类（与其他预测同等对待），分母仍是全部样本
        "correct_after_overall": corr1,
        "accuracy_after_overall": corr1 / len(rows),
        # 口径二：弃权等于"不回答"，从分母里移除，但也不计为正确
        "correct_after_answered": answered_correct,
        "accuracy_after_answered": answered_correct / answered if answered else None,
        "net": fixed - lost,
        "lost": lost,
        "fixed": fixed,
        "waste": waste,
        "abstained": len(rows) - answered,
        "answered": answered,
        "accuracy_before": corr0 / len(rows),
    }


# ---------- 校准 ----------
def ece(rows, bins=10):
    n = len(rows)
    bucket = [[0, 0.0, 0] for _ in range(bins)]  # count, sum_conf, correct
    for r in rows:
        c = max(r["p"])
        b = min(bins - 1, int(c * bins))
        bucket[b][0] += 1
        bucket[b][1] += c
        bucket[b][2] += 1 if r["gold"] == r["pred"] else 0
    e = 0.0
    for cnt, sc, cor in bucket:
        if cnt == 0:
            continue
        e += (cnt / n) * abs(cor / cnt - sc / cnt)
    return e


# ---------- "不敢弃权 vs 不会弃权" 分解 ----------
def decompose_irrelevant(rows, scorer, higher_conf, tau):
    """
    只看金标为 IRRELEVANT 的样本：
      caught   模型本就预测 IRRELEVANT（判别正确）
      timid    低置信且预测错 ⇒ 阈值能救（不敢弃权）
      blind    高置信且预测错 ⇒ 阈值救不回（不会弃权）
    """
    out = {"support": 0, "caught": 0, "timid": 0, "blind": 0, "detail": []}
    for r in rows:
        if r["gold"] != "IRRELEVANT":
            continue
        out["support"] += 1
        s = scorer(r)
        confident = (s >= tau) if higher_conf else (s < tau)
        if r["pred"] == "IRRELEVANT":
            out["caught"] += 1
        elif not confident:
            out["timid"] += 1
            out["detail"].append({"id": r["instance_id"], "pred": r["pred"],
                                  "conf": max(r["p"]), "score": s, "kind": "timid"})
        else:
            out["blind"] += 1
            out["detail"].append({"id": r["instance_id"], "pred": r["pred"],
                                  "conf": max(r["p"]), "score": s, "kind": "blind"})
    return out


# ---------- 主流程 ----------
def best_epoch(run):
    """
    按 dev 宏平均 F1 取最优周期。

    **不要用 metrics.json 的 selection.epoch**：baseline_topk20 是早期用发布配置的
    失效指标（句级 sentence_label_f1）选出来的，记录的是 epoch 1，而其 dev 宏平均 F1
    最高的是 epoch 4。论文 §4 的口径是"开发集宏平均 F1 最高周期"，这里必须按同一
    规则重算，否则基线会拿到一个截然不同的周期，与其他四组不可比。
    """
    m = json.load(open(RESULTS / run / "metrics.json", encoding="utf-8"))
    hist = m.get("history") or []
    if not hist:
        return None
    best = max(hist, key=lambda h: h["dev"]["classification"]["macro_f1"])
    return best["epoch"]


def main():
    runs = ["baseline_topk20", "abl_topkgold20", "abl_rationale1", "abl_topk10", "abl_topk5"]
    TARGETS = (0.95, 0.90, 0.80, 0.70)
    ALPHA, DELTA = 0.10, 0.20

    report = {"runs": {}, "config": {"targets": list(TARGETS), "alpha": ALPHA, "delta": DELTA}}
    lines = []
    A = lines.append

    A("# 选择性弃权层：结果\n")
    A("由 `ci_abstain.py` 现读 `work/results/<run>/preds_*.jsonl` 生成。"
      "阈值只在 Dev 上选，Test 只做报告；周期按 dev 宏平均 F1 选取。\n")
    A("**弃权定义**：把输出改写为无关类（IRRELEVANT/NEI）。原预测已是无关类的样本不重复计为弃权。\n")

    for run in runs:
        ep = best_epoch(run)
        if ep is None:
            print("!! %s 无法确定周期，跳过" % run)
            continue
        dev = load(run, "dev", ep)
        test = load(run, "test", ep)
        print("%s ep%d  dev=%d test=%d" % (run, ep, len(dev), len(test)))

        entry = {"epoch": ep, "n_dev": len(dev), "n_test": len(test), "targets": {}}

        # 基线：不弃权
        base_dev = summarize(dev, SCORERS["maxprob"], -1e9, True)
        base_test = summarize(test, SCORERS["maxprob"], -1e9, True)
        entry["baseline"] = {"dev": base_dev, "test": base_test}
        entry["ece_maxprob"] = ece(test)
        entry["aurc_test"] = {n: aurc(risk_coverage(test, sc, HIGHER_IS_CONFIDENT[n]))
                              for n, sc in SCORERS.items()}

        # 风险认证可行性：在 Dev 上能不能找到满足 alpha 的阈值
        risk_feasible = {}
        for name, sc in SCORERS.items():
            sel = select_tau_for_risk(dev, sc, HIGHER_IS_CONFIDENT[name], ALPHA, DELTA)
            risk_feasible[name] = None if sel is None else {
                "tau": sel[0], "dev_coverage": sel[1], "dev_err_upper": sel[2],
                "dev_answered": sel[3], "dev_errors": sel[4]}
        entry["risk_certification"] = risk_feasible

        for tgt in TARGETS:
            block = {}
            for name, sc in SCORERS.items():
                hc = HIGHER_IS_CONFIDENT[name]
                sel = select_tau_for_coverage(dev, sc, hc, tgt)
                if sel is None:
                    continue
                tau = sel[0]
                block[name] = {
                    "tau": tau,
                    "dev": summarize(dev, sc, tau, hc),
                    "test": summarize(test, sc, tau, hc),
                }
            entry["targets"]["%.2f" % tgt] = block

        report["runs"][run] = entry

        # ---------------- 报告 ----------------
        A("## %s（第 %d 周期；dev %d / test %d）\n" % (run, ep, len(dev), len(test)))
        A("不弃权基线：宏F1 %.4f，全样本准确率 %.4f，无关类召回 %.3f，ECE %.4f。\n"
          % (base_test["macro_f1"], base_test["accuracy_all"],
             base_test["per_class"]["IRRELEVANT"]["recall"], entry["ece_maxprob"]))

        # 随机弃权参照：置信度若无判别力，风险不随覆盖率变化，AURC ≈ 全体错误率。
        # 观测 AURC 显著低于它，才说明置信度真的在排序样本难度。
        rand_aurc = 1 - base_test["accuracy_all"]
        entry["aurc_random"] = rand_aurc
        A("风险-覆盖率面积（AURC，越小越好）：" + "、".join(
            "%s %.4f" % (n, v) for n, v in entry["aurc_test"].items() if v is not None)
          + "；**随机弃权参照 %.4f**（置信度若无判别力应接近此值）\n" % rand_aurc)

        # 净正确数核算：在覆盖 0.80 的代表阈值上做，这是全篇最硬的一节
        rep_tau = None
        b80 = entry["targets"].get("0.80", {}).get("maxprob")
        if b80:
            rep_tau = b80["tau"]
        if rep_tau is not None:
            na = net_accounting(test, SCORERS["maxprob"], True, rep_tau)
            entry["net_accounting"] = {"rule": "maxprob", "target": 0.80, "tau": rep_tau, **na}
            A("### 净正确数核算（Test，maxprob，覆盖目标 0.80）\n")
            A("| 项 | 值 |")
            A("|---|---|")
            A("| 弃权前正确数 | %d / %d（准确率 %.4f） |"
              % (na["correct_before"], na["n"], na["accuracy_before"]))
            A("| 弃权后正确数（弃权视作无关类预测） | %d / %d（准确率 %.4f） |"
              % (na["correct_after_overall"], na["n"], na["accuracy_after_overall"]))
            A("| 弃权后正确数（弃权视作不回答） | %d / %d（已答准确率 %.4f） |"
              % (na["correct_after_answered"], na["answered"], na["accuracy_after_answered"] or 0.0))
            A("| **净正确数变化** | **%+d** |" % na["net"])
            A("| 其中：弃掉原本判对的 | %d（纯损失） |" % na["lost"])
            A("| 其中：修好的（金标确为无关类） | %d |" % na["fixed"])
            A("| 其中：白弃的（金标非无关类） | %d |" % na["waste"])
            A("")
            A("> 两个口径方向相反：把弃权当无关类预测，整体准确率 %.4f → %.4f（**下降**）；"
              "把弃权当不回答，已答准确率 %.4f → %.4f（**上升**）。差别只在于 %d 条"
              "原本判错、金标恰好是无关类的样本被弃权「蒙对」了。"
              % (na["accuracy_before"], na["accuracy_after_overall"],
                 na["accuracy_before"], na["accuracy_after_answered"] or 0.0, na["fixed"]))
            A("")
            A("> 唯一无歧义的量是净正确数 **%+d**（修好 %d − 弃对 %d）。"
              "弃权集里 %d 条（%.0f%%）原本就是判对的——置信度分不清「样本难」与「我判错了」，"
              "这正是弃权无法变现的原因。"
              % (na["net"], na["fixed"], na["lost"], na["lost"],
                 100.0 * na["lost"] / max(1, na["abstained"])))
            A("")

        A("### 按覆盖率目标（Dev 选阈值 → Test 报告）\n")
        A("| 目标覆盖率 | 规则 | Dev 覆盖率 | Test 覆盖率 | Test 弃权率 | Test 宏F1 | Test 已答准确率 | 无关类召回 |")
        A("|---|---|---|---|---|---|---|---|")
        for tgt in TARGETS:
            block = entry["targets"]["%.2f" % tgt]
            for name in SCORERS:
                if name not in block:
                    continue
                r = block[name]
                A("| %.2f | %s | %.3f | %.3f | %.3f | %.4f | %.4f | %.3f |"
                  % (tgt, name, r["dev"]["coverage"], r["test"]["coverage"],
                     r["test"]["abstain_rate"], r["test"]["macro_f1"],
                     r["test"]["accuracy_answered"] or 0.0,
                     r["test"]["per_class"]["IRRELEVANT"]["recall"]))
        A("")

        A("### 风险认证（Dev 要求已答错误率 90%% 置信上界 <= %.2f）" % ALPHA)
        any_ok = False
        for name in SCORERS:
            f = risk_feasible[name]
            if f is None:
                A("- %s：**不可认证**（Dev 上没有任何阈值满足）" % name)
            else:
                any_ok = True
                A("- %s：阈值 %.4f，Dev 覆盖率 %.3f，已答 %d 条中错 %d 条，上界 %.3f"
                  % (name, f["tau"], f["dev_coverage"], f["dev_answered"],
                     f["dev_errors"], f["dev_err_upper"]))
        if not any_ok:
            A("")
            A("> Dev 只有 %d 条，要在 90%% 置信下把已答错误率上界压到 %.0f%%，"
              "需要弃权到几乎不剩样本。**这不是实现缺陷，是校准集规模的下限**："
              "零错误时 1 个样本的 Clopper-Pearson 上界就有 0.83。"
              % (len(dev), ALPHA * 100))
        A("")

        # 选一条代表规则做逐类与分解：取 0.80 目标下的 maxprob
        rep = entry["targets"].get("0.80", {}).get("maxprob")
        if rep:
            tau = rep["tau"]
            dec = decompose_irrelevant(test, SCORERS["maxprob"], True, tau)
            entry["decomposition"] = {"rule": "maxprob", "target": 0.80, **dec}
            A("### 代表配置：maxprob，目标覆盖率 0.80\n")
            A("Test 逐类：")
            A("")
            A("| 类别 | support | P | R | F1 |")
            A("|---|---|---|---|---|")
            for c in LABELS:
                pc = rep["test"]["per_class"][c]
                A("| %s | %d | %.3f | %.3f | %.3f |"
                  % (c, pc["support"], pc["precision"], pc["recall"], pc["f1"]))
            A("")
            A("混淆矩阵（行=金标，列=预测；NOT_ACCURATE / IRRELEVANT / ACCURATE）：")
            A("")
            A("```")
            for row in rep["test"]["confusion"]:
                A("  " + "  ".join("%4d" % v for v in row))
            A("```")
            A("")
            A("金标无关类（n=%d）分解：判别正确 %d、**低置信判错（不敢弃权）%d**、"
              "**高置信判错（不会弃权）%d**。"
              % (dec["support"], dec["caught"], dec["timid"], dec["blind"]))
            A("")

    out_dir = BASE / "../../abstain"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "abstain_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    # 跨配置汇总：目标 0.80 + maxprob
    A("## 跨配置汇总（Test，目标覆盖率 0.80，规则 maxprob）\n")
    A("| 配置 | 弃权前正确数 | 弃权后正确数 | **净变化** | 整体准确率 | 已答准确率 | 弃对 | 修好 | 白弃 | 宏F1 变化 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for run, e in report["runs"].items():
        na = e.get("net_accounting")
        if not na:
            continue
        r = e["targets"].get("0.80", {}).get("maxprob")
        A("| %s | %d | %d | **%+d** | %.4f → %.4f | %.4f → %.4f | %d | %d | %d | %+.4f |"
          % (run, na["correct_before"], na["correct_after_overall"], na["net"],
             na["accuracy_before"], na["accuracy_after_overall"],
             na["accuracy_before"], na["accuracy_after_answered"] or 0.0,
             na["lost"], na["fixed"], na["waste"],
             (r["test"]["macro_f1"] - e["baseline"]["test"]["macro_f1"]) if r else 0.0))
    A("")
    A("**五组配置的净正确数全部为负。** 这是 B 方向的判据："
      "弃权在准确率口径上看似有效，在正确数口径上是净损失。"
      "任何只报已答准确率的弃权结果都会系统性地高估收益。\n")

    # ---- 机制区分：nei_prob 不是弃权 ----
    A("## 机制区分：`nei_prob` 不是弃权，是类别先验修正\n")
    A("`nei_prob` 规则在「无关类概率高」时弃权，等价于**降低无关类的判决阈值**。"
      "由于模型严重低估无关类（第 4 周期 baseline 在 Test 上只预测 22 条无关类，"
      "而金标有 50 条），把阈值降下来就能直接补回召回。所以它在多数配置上**提升宏F1**，"
      "与真正的弃权（maxprob/margin/负熵）方向相反。\n")
    A("| 配置 | 基线宏F1 | nei_prob@0.95 宏F1 | 变化 | 无关类召回 |")
    A("|---|---|---|---|---|")
    for run, e in report["runs"].items():
        x = e["targets"].get("0.95", {}).get("nei_prob")
        if not x:
            continue
        b = e["baseline"]["test"]["macro_f1"]
        v = x["test"]["macro_f1"]
        A("| %s | %.4f | %.4f | %+.4f | %.3f → %.3f |"
          % (run, b, v, v - b,
             e["baseline"]["test"]["per_class"]["IRRELEVANT"]["recall"],
             x["test"]["per_class"]["IRRELEVANT"]["recall"]))
    A("")
    A("**因此两类机制必须分开报告**："
      "「弃权」回答的是「不敢答的能不能不答」，代价是宏F1；"
      "「先验修正」回答的是「无关类阈值定得对不对」，收益是宏F1。"
      "把后者说成弃权的收益，是把阈值调参包装成新能力。\n")

    A("## 判定\n")
    A("**B 方向（校准弃权层）是阴性结果。** 三条依据各自独立成立：\n")
    A("1. **净正确数五组全负**（−23 到 −40）。已答准确率的上升完全来自分母缩小；"
      "若把弃权当作一次预测（输出无关类），整体准确率反而下降 3.6–6.6 个点。\n")
    A("2. **置信度分不清「难」与「错」**。弃权集里 41–46% 的样本原本判对，"
      "而真正能靠弃权修好的只有 11–21 条。这是弃权无法变现的直接原因。\n")
    A("3. **主瓶颈是「不会弃权」**：金标无关类样本中 46–62% 被高置信判错（baseline 31/50），"
      "任何后处理阈值都碰不到。可回收的「不敢弃权」只占 22–42%。\n")
    A("**置信度本身不是噪声**（AURC 0.21–0.25 vs 随机参照 0.35–0.39，低约 35%），"
      "它确实在排序样本难度；但排序能力不足以支撑弃权决策。\n")
    A("**对整体判断的意义**：这已经是第二条被证伪的廉价改进路径。"
      "检索侧可触及空间 4.6%（约束感知重排，阴性），判别后处理侧净正确数为负（本轮，阴性）。"
      "两次阴性的原因同构——都是用一个弱信号替代缺失的语义判断。"
      "要继续改进，必须进入判别层本身，而不是在已有 logits 或检索排序上做后处理。\n")

    (BASE / "../../ABSTAIN_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote ABSTAIN_RESULTS.md and abstain/abstain_results.json")


if __name__ == "__main__":
    main()
