"""Span-anchored clause grouping for citances.

Why grouping instead of atomization: MedSNIP (EMNLP'26) reports that atomic
decomposition shreds clinical structure -- a qualifier separated from its
assertion becomes a different assertion. DI-CC (2608.10627) reports the
complementary failure of generative decomposers: they silently substitute
their own parametric beliefs for the source, and self-consistency cannot
detect it (AUC 0.51). Both are avoided here by never rewriting: every atom is
returned as an explicit (start, end) offset pair into the original citance, so
`claim[s:e]` is the atom by construction.

The splitter therefore only cuts at boundaries that do not break a
subject-predicate group:
  * citation markers        `[<|cit|>]`, `(<|multi_cit|>;`, `<|other_cit|>]`
  * sentence terminators    `. ; ? !`
  * main-clause coordinators preceded by a comma  `, and|but|while|whereas|yet`
It deliberately does NOT split on bare commas, `and` inside a noun phrase, or
relative `which/that`, because those are exactly the structures whose halves
are not assertions.

This module is pure text; it has no torch dependency and is testable offline.
"""
from __future__ import annotations

import re
from typing import List, Tuple

__all__ = ["split_spans", "split_clauses", "strip_markers", "CLAUSE_MARKERS"]

# A citation marker in this corpus looks like `<|cit|>`, `<|multi_cit|>`,
# `<|other_cit|>` and is always wrapped in brackets/parens by the annotators.
MARKER_RE = re.compile(r"[\[(]?\s*<\|[a-z_]+\|>\s*[\])]?\s*[;,]?\s*\d*\s*")

# Splitters, in the order they are applied. Cuts land at a boundary; the
# character at the boundary belongs to neither side (whitespace/separator).
_SPLIT_RE = re.compile(
    r"(?<=[.;?!])\s+"                                              # sentence end
    r"|(?<=[.;?!])\s*(?=[A-Z])"                                    # sentence end, no space
    r"|,\s+(?=(?:and|but|while|whereas|yet|although|however)\b)"   # main-clause coord
)

_MAX_ATOMS = 4
_MIN_CHARS = 24


def strip_markers(text: str) -> str:
    """Remove citation markers and collapse the whitespace they leave behind."""
    out = MARKER_RE.sub(" ", text)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def _raw_intervals(text: str) -> List[Tuple[int, int]]:
    cuts = [0]
    for m in _SPLIT_RE.finditer(text):
        cuts.append(m.start())
    for m in MARKER_RE.finditer(text):
        cuts.append(m.end())
    cuts.append(len(text))
    cuts = sorted({c for c in cuts})

    spans: List[Tuple[int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        # trim whitespace only; never touch interior characters
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def split_spans(claim: str, min_chars: int = _MIN_CHARS,
                max_atoms: int = _MAX_ATOMS) -> List[Tuple[int, int]]:
    """Return (start, end) offsets of clause-group spans, in reading order.

    Merging always unions adjacent intervals, so the returned spans remain
    exact slices of `claim` -- this is the property the paper relies on and
    `test_split.py` asserts.
    """
    if not claim:
        return []
    spans = _raw_intervals(claim)

    # Merge spans too short to carry an assertion into their neighbour.
    merged: List[Tuple[int, int]] = []
    for a, b in spans:
        if merged and (b - a) < min_chars:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    # A merge can leave a short leading span; fix that in a second pass.
    out: List[Tuple[int, int]] = []
    for a, b in merged:
        if out and (b - a) < min_chars:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    # The very first span has no predecessor to absorb it, so union it
    # forward: a leading fragment like "in [<|cit|>]." is not an assertion.
    if len(out) > 1 and (out[0][1] - out[0][0]) < min_chars:
        out[1] = (out[0][0], out[1][1])
        del out[0]

    # Drop spans that carry no words (bare punctuation / a lone marker).
    kept: List[Tuple[int, int]] = []
    for a, b in out:
        if strip_markers(claim[a:b]).strip(" .,;:") == "":
            if kept:
                kept[-1] = (kept[-1][0], b)
            continue
        kept.append((a, b))

    if not kept and out:
        kept = [out[0]]

    # Budget: merge the cheapest adjacent pair until within `max_atoms`.
    while len(kept) > max_atoms:
        i = min(range(len(kept) - 1),
                key=lambda j: (kept[j][1] - kept[j][0]) + (kept[j + 1][1] - kept[j + 1][0]))
        kept[i] = (kept[i][0], kept[i + 1][1])
        del kept[i + 1]

    return kept


def split_clauses(claim: str, min_chars: int = _MIN_CHARS,
                  max_atoms: int = _MAX_ATOMS) -> List[str]:
    """Convenience wrapper returning the atom texts (still verbatim slices)."""
    return [claim[a:b] for a, b in split_spans(claim, min_chars, max_atoms)]


CLAUSE_MARKERS = {
    "negation": re.compile(r"\b(?:not|no|never|none|neither|without|lack(?:s|ed)?|fail(?:s|ed)?\s+to)\b", re.I),
    "comparative": re.compile(r"\b(?:higher|lower|greater|less|fewer|increased?|decreased?|reduced?|elevated?)\b", re.I),
    "number": re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|fold|mg|kg|ml|mm|cm|years?|months?|weeks?|days?|patients?|cases?)?\b", re.I),
    "condition": re.compile(r"\b(?:if|when|only|unless|among|in\s+patients?|in\s+those|with\s+the\s+exception)\b", re.I),
}
