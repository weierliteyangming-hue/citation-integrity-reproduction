"""ci_data.py — data pipeline for the Citation-Integrity reproduction.

Reconstructed from `Data/annotations.zip`, which is the authoritative dataset in
the released repository. `Data/{train,dev,test}.jsonl` are NOT used: they contain
only `{sentences, labels}` with no claim text, no id and no group key, and a probe
(`join_probe.py`) showed only 5 of 4261 train rows join to `claims-*.jsonl` on the
evidence-sentence-index hypothesis. They are a derived MultiVerS-format convenience
file, not a dataset.

Authoritative facts reproduced by the assertions in `__main__`:
  * 3063 citation instances, 3063 == 2141 Train + 316 Dev + 606 Test
  * 100 cited papers, split 70 Train / 10 Dev / 20 Test
  * zero cited papers appear in more than one split  (the leakage check the course
    spec demands: the split is by CITED paper, never random over instances)
  * 9 fine labels folding to 3: ACCURATE 1945 / NOT_ACCURATE 901 / IRRELEVANT 217

The 9 -> 3 mapping is NOT an analyst decision. It is stated verbatim in §2.5.3 of
Sarol et al., "Assessing citation integrity in biomedical publications: corpus
annotation and NLP models", Bioinformatics 2024;40(7):btae420 (PMC11231046). An
earlier reading of this pipeline wrongly mapped ETIQUETTE -> NEI and left the two
INDIRECT* labels unmapped; the paper's mapping is reproduced here and the folded
counts agree exactly with its Table 1.

Nine-class `fine_label` is kept as the primary label and `label_3way` is derived,
because the course spec requires preserving the dataset's own taxonomy rather than
inventing categories.

Usage:
    python ci_data.py <path-to-annotations.zip>      # runs all checks
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Label taxonomy
# --------------------------------------------------------------------------

#: The nine fine-grained annotation labels, verbatim as released.
FINE_LABELS = (
    "ACCURATE",
    "ETIQUETTE",
    "NOT_SUBSTANTIATE",
    "IRRELEVANT",
    "OVERSIMPLIFY",
    "CONTRADICT",
    "INDIRECT",
    "MISQUOTE",
    "INDIRECT_NOT_REVIEW",
)

#: 9 -> 3, from paper §2.5.3.  Values are MultiVerS label codes and must match
#: `SciFactDataset.label_lookup` in the original code:
#:     {"NOT_ACCURATE": 0, "NOT ENOUGH INFO": 1, "ACCURATE": 2}
NOT_ACCURATE, IRRELEVANT, ACCURATE = 0, 1, 2

LABEL_3WAY = {
    # Support
    "ACCURATE": ACCURATE,
    "INDIRECT": ACCURATE,
    "INDIRECT_NOT_REVIEW": ACCURATE,
    # Refute
    "ETIQUETTE": NOT_ACCURATE,
    "NOT_SUBSTANTIATE": NOT_ACCURATE,
    "OVERSIMPLIFY": NOT_ACCURATE,
    "CONTRADICT": NOT_ACCURATE,
    "MISQUOTE": NOT_ACCURATE,
    # Not enough information
    "IRRELEVANT": IRRELEVANT,
}

CLASS_NAMES = ("NOT_ACCURATE", "IRRELEVANT", "ACCURATE")

#: Verified fine-label counts, from the probe over annotations.zip.
EXPECTED_FINE = {
    "ACCURATE": 1863,
    "ETIQUETTE": 417,
    "NOT_SUBSTANTIATE": 243,
    "IRRELEVANT": 217,
    "OVERSIMPLIFY": 111,
    "CONTRADICT": 92,
    "INDIRECT": 48,
    "MISQUOTE": 38,
    "INDIRECT_NOT_REVIEW": 34,
}
EXPECTED_FINE_BY_SPLIT = {
    "Train": {
        "ACCURATE": 1308, "ETIQUETTE": 304, "NOT_SUBSTANTIATE": 189,
        "IRRELEVANT": 143, "OVERSIMPLIFY": 56, "CONTRADICT": 58,
        "INDIRECT": 35, "MISQUOTE": 23, "INDIRECT_NOT_REVIEW": 25,
    },
    "Dev": {
        "ACCURATE": 185, "ETIQUETTE": 40, "NOT_SUBSTANTIATE": 25,
        "IRRELEVANT": 24, "OVERSIMPLIFY": 8, "CONTRADICT": 22,
        "INDIRECT": 6, "MISQUOTE": 6, "INDIRECT_NOT_REVIEW": 0,
    },
    "Test": {
        "ACCURATE": 370, "ETIQUETTE": 73, "NOT_SUBSTANTIATE": 29,
        "IRRELEVANT": 50, "OVERSIMPLIFY": 47, "CONTRADICT": 12,
        "INDIRECT": 7, "MISQUOTE": 9, "INDIRECT_NOT_REVIEW": 9,
    },
}

EXPECTED_TOTAL = 3063
EXPECTED_BY_SPLIT = {"Train": 2141, "Dev": 316, "Test": 606}
EXPECTED_PAPERS_BY_SPLIT = {"Train": 70, "Dev": 10, "Test": 20}
EXPECTED_3WAY = {ACCURATE: 1945, NOT_ACCURATE: 901, IRRELEVANT: 217}

#: `evidence_segments` is paragraph- or section-level, so one segment can cover
#: several sentences. Probe `evloc_probe.py` over all 3872 segments.
EXPECTED_SEGMENTS = 3872
EXPECTED_LOC_EXACT = 3587       # 92.6 %
EXPECTED_LOC_CONTAINED = 195    # 5.0 %
EXPECTED_LOC_PREFIX = 59        # 1.5 % — segment is longer than the sentence it
                                # opens with, but the anchor is substantive
EXPECTED_LOC_STRUCTURAL = 28    # 0.7 % — the only anchor is a heading or caption
                                # fragment the released segmentation emitted as a
                                # standalone "sentence" ('##', 'Figure 1',
                                # '### Medical therapy for VTE'). Counted
                                # separately rather than scored as a success.
EXPECTED_LOC_MISS = 3           # 0.1 % — nothing anchors at all

#: STRUCTURAL + MISS is the share that cannot be localised to a sentence. The
#: paper independently notes it excluded evidence living in tables, figures and
#: supplementary material, so this is annotation granularity, not a pipeline bug.
#: NOTE: an earlier probe reported 71 prefix / 19 miss. Those numbers came from a
#: looser rule that anchored a 1281-character segment to the sentence '##'
#: (covering 0.2 % of it); 87 of its 89 matches covered under 90 % of the segment.
#: The rule was tightened to require a substantive anchor, which is why the
#: 89 degraded matches are now split 59 prefix / 28 structural / 3 miss.

SPLITS = ("Train", "Dev", "Test")


def _norm(text: str) -> str:
    """Whitespace-normalise for evidence matching. Case is preserved."""
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# Zip reading helpers
# --------------------------------------------------------------------------

def _is_junk(name: str) -> bool:
    """Filter `__MACOSX/` resource forks and metadata sidecars."""
    return name.startswith("__MACOSX/") or "/__MACOSX/" in name or name.endswith(".DS_Store")


def _read_single_json(zf: zipfile.ZipFile, name: str) -> dict:
    """Read one citation instance. These are single JSON *objects*, not JSON-lines."""
    return json.loads(zf.read(name).decode("utf-8"))


def _read_json_lines(zf: zipfile.ZipFile, name: str) -> List[dict]:
    """Read a references_* file. These are JSON-*lines*, one object per line;
    parsing them as a single JSON object raises `JSONDecodeError: Extra data`."""
    out = []
    for line in zf.read(name).decode("utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _load_paper_sentences(zf: zipfile.ZipFile, split: str) -> Dict[str, List[str]]:
    """{cited_paper_id: [sentence, ...]} from references_sentence/<ref_id>.json.

    Each file is JSON-lines `{par_id, sentences}`; sentences from all paragraphs
    are flattened in file order into a single list. This flattened list is the
    index space that every `evidence_sent_idx` refers to.
    """
    prefix = f"annotations/{split}/references_sentence/"
    papers: Dict[str, List[str]] = {}
    for name in sorted(zf.namelist()):
        if _is_junk(name) or not name.startswith(prefix) or not name.endswith(".json"):
            continue
        ref_id = name[len(prefix):-len(".json")]
        sents: List[str] = []
        for obj in _read_json_lines(zf, name):
            sents.extend(obj.get("sentences") or [])
        papers[ref_id] = sents
    return papers


# --------------------------------------------------------------------------
# Evidence localisation
# --------------------------------------------------------------------------

#: The released sentence segmentation emits markdown headings and figure
#: captions as standalone "sentences" — '##', '### Medical therapy for VTE',
#: 'Figure 1'. A `seg.startswith(sentence)` rule happily anchors a 1281-character
#: evidence segment to the sentence '##' (covering 0.2 % of it), which is
#: meaningless. Verified with `probe_prefix.py`: 87 of 89 prefix-rule matches
#: covered under 90 % of the segment. These are therefore counted as their own
#: category rather than being silently scored as localisation successes.
MIN_ANCHOR_CHARS = 20
MIN_ANCHOR_RATIO = 0.2


def _is_degenerate_anchor(sentence: str, segment: str) -> bool:
    return (
        len(sentence) < MIN_ANCHOR_CHARS
        or len(sentence) < MIN_ANCHOR_RATIO * len(segment)
    )


def locate_evidence(
    segment_text: str, sentences: Sequence[str]
) -> Tuple[List[int], str]:
    """Map one `evidence_segments` entry onto sentence indices.

    The released segments carry character offsets into the cited paper but no
    paragraph id or sentence index, so the mapping is textual. Four outcomes:

      exact       normalised segment equals a normalised sentence
      contained   the segment sits inside one sentence (section/paragraph spans)
      structural  the only anchors are headings/captions — see MIN_ANCHOR_CHARS
      miss        nothing anchors at all

    `structural` and `miss` together are the 0.5-2.3 % of segments that cannot be
    localised to a sentence. The paper independently notes it excluded evidence
    living in tables, figures and supplementary material, so this is annotation
    granularity rather than a pipeline defect.

    Returns (indices, strategy). `indices` may hold more than one entry when the
    segment covers several sentences.
    """
    seg = _norm(segment_text)
    if not seg:
        return [], "miss"
    norm_sents = [_norm(s) for s in sentences]

    for i, s in enumerate(norm_sents):
        if s == seg:
            return [i], "exact"

    hits = [i for i, s in enumerate(norm_sents) if s and seg in s]
    if hits:
        return hits, "contained"

    # Segment is longer than the sentence it opens with, i.e. a section- or
    # paragraph-level span. Only accept the anchor if it is substantive.
    hits = [i for i, s in enumerate(norm_sents)
            if s and seg.startswith(s) and not _is_degenerate_anchor(s, seg)]
    if hits:
        return hits, "prefix"

    weak = [i for i, s in enumerate(norm_sents)
            if s and seg.startswith(s) and _is_degenerate_anchor(s, seg)]
    if weak:
        return weak, "structural"

    return [], "miss"


# --------------------------------------------------------------------------
# Instance
# --------------------------------------------------------------------------

@dataclass
class Instance:
    """One citation instance.

    Sentence indices in `evidence_sent_idx`, `rationale_sets` and `rationale_ids`
    all index into `sentences`, which here is the cited paper's FULL flattened
    sentence list. Retrieval then selects a subset; call
    `remap_for_retrieval()` to get an Instance whose `sentences` is just the
    selected candidates and whose evidence indices point into that subset.
    """

    instance_id: str
    split: str
    cited_paper_id: str
    citing_paper_id: str
    #: citation context, i.e. the citing paragraph span holding the markers.
    #: Built exactly as the released notebook does it — min start to max end over
    #: every citation_context span in the file, newlines collapsed.
    claim: str
    #: the individual citation_context spans, verbatim
    raw_context: List[str]
    #: full citing paragraph, with inline citation markers left in place
    citing_paragraph: str
    fine_label: str
    label_3way: int
    #: evidence segment texts as released, one per released segment
    evidence_texts: List[str] = field(default_factory=list)
    #: sentence indices per released segment, one list per segment, into
    #: `sentences`. Empty list means the segment did not localise.
    evidence_seg_idx: List[List[int]] = field(default_factory=list)
    #: how each segment was located: exact | contained | prefix | miss.
    #: Parallel to `evidence_texts`, NOT to `evidence_sent_idx` — a `miss` has no
    #: indices, so these two lists have different lengths by design.
    loc_strategies: List[str] = field(default_factory=list)
    #: cited paper's full flattened sentence list
    sentences: List[str] = field(default_factory=list)

    # Raw text the inline citation marker resolved to. Usually a real reference
    # string, but sometimes a bare number (e.g. "72") because the citing paper
    # rendered the citation as a superscript. Those instances are parse
    # degradations in the source annotation itself, which is exactly the kind of
    # case the spec asks to be surfaced rather than smoothed over.
    marker_span_text: str = ""

    def __post_init__(self) -> None:
        #: Flattened, de-duplicated, ascending evidence sentence indices into
        #: `sentences`. Derived, not stored independently, so the two views can
        #: never disagree.
        seen = {i for idxs in self.evidence_seg_idx for i in idxs}
        self.evidence_sent_idx = sorted(seen)
        self.rationale_sets = _build_rationale_sets(self)
        # `has_rationale` tracks what the MODEL is shown, not what the annotation
        # says. The original `_tensorize` writes an all-zero rationale vector for
        # NEI unconditionally, and 2 of the 217 IRRELEVANT instances do carry an
        # evidence span in the annotation. Annotation truth stays visible in
        # `evidence_sent_idx`; this flag is False for those 2, which is why they
        # are excluded from any evidence metric.
        self.has_rationale = bool(self.rationale_sets)
        self.rationale_ids = _flat(self.rationale_sets, len(self.sentences))

    @property
    def rationale_mask(self) -> List[int]:
        """0/1 per sentence; 1 where the sentence is evidence."""
        return [1 if i else 0 for i in self.rationale_ids]

    def remap_for_retrieval(
        self, selected: Sequence[int]
    ) -> "Instance":
        """Restrict to the sentences retrieval kept, reindexing the evidence.

        `selected` must be indices into this instance's `sentences`, in the order
        they should be fed to the model (i.e. relevance order). The returned
        Instance has `sentences == [self.sentences[i] for i in selected]` and
        evidence indices pointing into that list. Evidence that retrieval missed
        is simply absent — which is the whole point: the fraction of instances
        whose gold evidence survives retrieval is the retrieval metric.
        """
        keep = list(selected)
        pos = {orig: new for new, orig in enumerate(keep)}

        # Remap per-segment indices into the retained subset. A segment whose
        # sentences retrieval all dropped becomes an empty list. The flat
        # evidence index, `has_rationale` and `rationale_sets` are then all
        # recomputed from this by __post_init__, so the two views of "which
        # sentences are evidence" cannot drift apart.
        seg_idx = [
            sorted({pos[i] for i in idxs if i in pos})
            for idxs in self.evidence_seg_idx
        ]

        return Instance(
            instance_id=self.instance_id,
            split=self.split,
            cited_paper_id=self.cited_paper_id,
            citing_paper_id=self.citing_paper_id,
            claim=self.claim,
            raw_context=list(self.raw_context),
            citing_paragraph=self.citing_paragraph,
            fine_label=self.fine_label,
            label_3way=self.label_3way,
            evidence_texts=list(self.evidence_texts),
            evidence_seg_idx=seg_idx,
            loc_strategies=list(self.loc_strategies),
            sentences=[self.sentences[i] for i in keep],
        )


def _build_rationale_sets(inst: "Instance") -> List[List[int]]:
    """Gold evidence groups as lists of sentence indices.

    NEI carries no evidence. For the other two classes the annotation gives
    `evidence_segments` in annotation order; segments that share an overlapping
    sentence match belong to the same visual evidence span, so they are merged
    into one group. That is what lets `SciFactMetrics.count_correct_rationales`
    score a group as all-or-nothing, matching the original protocol.
    """
    if inst.label_3way == IRRELEVANT or not inst.evidence_sent_idx:
        return []

    per_segment: List[List[int]] = []
    for idxs in inst.evidence_seg_idx:
        if idxs:
            per_segment.append(sorted(set(idxs)))

    groups: List[List[int]] = []
    for idxs in per_segment:
        for g in groups:
            if set(idxs) & set(g):
                g.extend(idxs)
                break
        else:
            groups.append(list(idxs))
    return [sorted(set(g)) for g in groups]


def _flat(groups: Sequence[Sequence[int]], n_sents: int) -> List[int]:
    """Flat int vector, one entry per sentence, each gold group a distinct id
    starting at 1, non-evidence 0. Length == n_sents. This is exactly the
    `rationale_sets` the original `_tensorize` builds; its 0/1 mask is just
    `> 0` on this vector."""
    out = [0] * n_sents
    for gid, g in enumerate(groups, start=1):
        for i in g:
            if 0 <= i < n_sents:
                out[i] = gid
    return out


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------

def load_dataset(
    annotations_zip: str,
) -> Tuple[List[Instance], Dict[str, List[str]], Dict]:
    """Build every instance from annotations.zip.

    Returns (instances, papers_by_split, report). `instances` is sorted by
    (split, cited_paper_id, instance_id) for determinism. `papers_by_split` maps
    split -> {cited_paper_id: [sentences]}.

    `report` carries the counts the course spec asks to be recorded: per-label
    counts, per-split counts, the leakage check, and the evidence-localisation
    breakdown.
    """
    zf = zipfile.ZipFile(annotations_zip)
    papers_by_split: Dict[str, Dict[str, List[str]]] = {}
    instances: List[Instance] = []

    for split in SPLITS:
        papers = _load_paper_sentences(zf, split)
        papers_by_split[split] = papers
        prefix = f"annotations/{split}/citations/"

        for name in sorted(zf.namelist()):
            if _is_junk(name) or not name.startswith(prefix) or not name.endswith(".json"):
                continue
            rest = name[len(prefix):]
            cited_paper_id, _, fname = rest.partition("/")
            citing_paper_id = fname[:-len(".json")].rsplit("_", 1)[0]
            data = _read_single_json(zf, name)

            raw_context = [c["text"] for c in data.get("citation_context", [])]
            paragraph = data.get("citing_paragraph") or ""
            claim = _extract_claim(paragraph, data.get("citation_context", []))

            sentences = papers.get(cited_paper_id, [])
            segs = data.get("evidence_segments") or []
            evidence_texts, seg_idx, strategies = [], [], []
            for seg in segs:
                idxs, strategy = locate_evidence(seg.get("text", ""), sentences)
                evidence_texts.append(seg.get("text", ""))
                seg_idx.append(idxs)
                strategies.append(strategy)

            fine = data["label"]
            marker = data.get("marker_span") or {}
            inst = Instance(
                instance_id=f"{split}/{cited_paper_id}/{fname}",
                split=split,
                cited_paper_id=cited_paper_id,
                citing_paper_id=citing_paper_id,
                claim=claim,
                raw_context=raw_context,
                citing_paragraph=paragraph,
                fine_label=fine,
                label_3way=LABEL_3WAY[fine],
                evidence_texts=evidence_texts,
                evidence_seg_idx=seg_idx,
                loc_strategies=strategies,
                sentences=sentences,
                marker_span_text=(marker.get("text") or "").strip(),
            )
            instances.append(inst)

    instances.sort(key=lambda x: (x.split, x.cited_paper_id, x.instance_id))

    return instances, papers_by_split, _build_report(instances, papers_by_split)


def _extract_claim(paragraph: str, spans: Sequence[dict]) -> str:
    """Reproduce the released notebook's citation-context extraction.

    `bm25t5.ipynb` does `citing_paragraph[min(start):max(end)]` across *all*
    spans in the file, then strips and collapses newlines. When a file holds
    several citation contexts the query therefore spans all of them — that is the
    "citance" query the paper reports.
    """
    if not paragraph or not spans:
        return ""
    start = min(s["start"] for s in spans)
    end = max(s["end"] for s in spans)
    return paragraph[start:end].strip().replace("\n", " ")


def _build_report(
    instances: Sequence[Instance], papers_by_split: Dict[str, Dict[str, List[str]]]
) -> Dict:
    fine = Counter(i.fine_label for i in instances)
    fine_split: Dict[str, Counter] = {s: Counter() for s in SPLITS}
    for i in instances:
        fine_split[i.split][i.fine_label] += 1
    three = Counter(i.label_3way for i in instances)
    by_split = Counter(i.split for i in instances)

    papers_per_split = {s: set(v) for s, v in papers_by_split.items()}
    overlap = set()
    seen: Dict[str, str] = {}
    for s in SPLITS:
        for p in papers_per_split[s]:
            if p in seen and seen[p] != s:
                overlap.add(p)
            seen[p] = s

    strategies = Counter()
    n_segments = 0
    for inst in instances:
        # loc_strategies is parallel to evidence_texts / evidence_seg_idx, one
        # entry per released segment. A segment whose text did not match any
        # sentence localises as "miss" and contributes no indices.
        for strategy, idxs in zip(inst.loc_strategies, inst.evidence_seg_idx):
            n_segments += 1
            strategies[strategy if (idxs and strategy != "miss") else "miss"] += 1

    return {
        "n_instances": len(instances),
        "by_split": dict(by_split),
        "fine_counts": dict(fine),
        "fine_by_split": {s: dict(c) for s, c in fine_split.items()},
        "three_way_counts": dict(three),
        "papers_by_split": {s: len(p) for s, p in papers_per_split.items()},
        "leaked_papers": sorted(overlap),
        "evidence_segments": n_segments,
        "loc_strategies": dict(strategies),
        "citing_papers": len({i.citing_paper_id for i in instances}),
    }


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def _check(name: str, got, want) -> bool:
    ok = got == want
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: got {got!r}, want {want!r}")
    return ok


def run_checks(annotations_zip: str) -> bool:
    print(f"loading {annotations_zip} ...", flush=True)
    instances, papers_by_split, report = load_dataset(annotations_zip)

    print("\n== counts ==")
    ok = True
    ok &= _check("total instances", report["n_instances"], EXPECTED_TOTAL)
    for s in SPLITS:
        ok &= _check(f"{s} instances", report["by_split"].get(s), EXPECTED_BY_SPLIT[s])
        ok &= _check(f"{s} cited papers", report["papers_by_split"].get(s),
                     EXPECTED_PAPERS_BY_SPLIT[s])

    print("\n== fine labels ==")
    for label, want in EXPECTED_FINE.items():
        ok &= _check(label, report["fine_counts"].get(label), want)
        for s in SPLITS:
            got = Counter(i.fine_label for i in instances if i.split == s).get(label, 0)
            ok &= _check(f"{s}/{label}", got, EXPECTED_FINE_BY_SPLIT[s].get(label, 0))

    print("\n== 3-way fold (paper §2.5.3) ==")
    for code, want in EXPECTED_3WAY.items():
        ok &= _check(CLASS_NAMES[code], report["three_way_counts"].get(code), want)
    ok &= _check("fold sums to total",
                 sum(report["three_way_counts"].values()), EXPECTED_TOTAL)

    print("\n== leakage: cited paper must not span splits ==")
    ok &= _check("leaked cited papers", report["leaked_papers"], [])

    print("\n== evidence localisation ==")
    ok &= _check("evidence_segments", report["evidence_segments"], EXPECTED_SEGMENTS)
    ls = report["loc_strategies"]
    ok &= _check("exact", ls.get("exact", 0), EXPECTED_LOC_EXACT)
    ok &= _check("contained", ls.get("contained", 0), EXPECTED_LOC_CONTAINED)
    ok &= _check("prefix", ls.get("prefix", 0), EXPECTED_LOC_PREFIX)
    ok &= _check("structural", ls.get("structural", 0), EXPECTED_LOC_STRUCTURAL)
    ok &= _check("miss", ls.get("miss", 0), EXPECTED_LOC_MISS)
    # Guard against a new strategy silently dropping out of the report: every
    # segment must be accounted for by exactly one of the five categories.
    accounted = sum(ls.get(k, 0) for k in
                    ("exact", "contained", "prefix", "structural", "miss"))
    ok &= _check("segments accounted for", accounted, EXPECTED_SEGMENTS)
    unlocalised = ls.get("structural", 0) + ls.get("miss", 0)
    print("  unlocalised (structural + miss): %d / %d = %.1f %%"
          % (unlocalised, EXPECTED_SEGMENTS,
             100.0 * unlocalised / EXPECTED_SEGMENTS))

    print("\n== integrity ==")
    ok &= _check("distinct citing papers", report["citing_papers"], 2068)
    bad = [i.instance_id for i in instances if len(i.rationale_ids) != len(i.sentences)]
    ok &= _check("rationale_ids length == len(sentences)", bad[:5], [])
    # 2 of the 217 IRRELEVANT instances carry an evidence span in the
    # annotation. The original `_tensorize` discards it (NEI => all-zero
    # rationale vector), so `has_rationale` must be False for every NEI instance
    # while the annotation evidence stays visible in `evidence_sent_idx`. This is
    # a recorded data quirk, not a failure, and it is why those 2 instances are
    # excluded from every evidence metric.
    nei_annot_ev = [i.instance_id for i in instances
                    if i.label_3way == IRRELEVANT and i.evidence_sent_idx]
    ok &= _check("NEI instances carrying annotation evidence", len(nei_annot_ev), 2)
    for iid in nei_annot_ev:
        print(f"         annotation evidence present but discarded for NEI: {iid}")
    nei_kept = [i.instance_id for i in instances
                if i.label_3way == IRRELEVANT and i.has_rationale]
    ok &= _check("NEI instances with model-visible rationale", nei_kept, [])

    print("\n== evidence-segment count vs paper ==")
    # annotations.zip holds 3872 paragraph/section-level segments; the paper
    # counts 3791 evidence *sentences*. Asserting equality is not safe without
    # pinning down the expansion rule, so both numbers are printed rather than
    # one being asserted silently.
    print(f"  evidence_segments in annotations.zip : {report['evidence_segments']}")
    print(f"  evidence sentences reported by paper : 3791")
    print("  difference is expected (segments are paragraph/section level)")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(0 if run_checks(sys.argv[1]) else 1)