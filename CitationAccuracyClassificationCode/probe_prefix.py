"""Inspect the evidence-localisation prefix rule: which sentences does
`seg.startswith(sentence)` match, and are any of those trivial?

The `expected prefix=71 / miss=19` constants came from probe `evloc_probe.py`,
whose rule set differed slightly from `locate_evidence`. This script shows the
16 disputed cases so the guard can be set from evidence rather than guessed.
"""
import re
import sys
from collections import Counter

from ci_data import (
    SPLITS,
    _is_junk,
    _load_paper_sentences,
    _norm,
    _read_single_json,
    locate_evidence,
)

import zipfile


def main(path):
    zf = zipfile.ZipFile(path)
    disputed = []
    lens = Counter()
    for split in SPLITS:
        papers = _load_paper_sentences(zf, split)
        prefix = f"annotations/{split}/citations/"
        for name in sorted(zf.namelist()):
            if _is_junk(name) or not name.startswith(prefix) or not name.endswith(".json"):
                continue
            cited, _, fname = name[len(prefix):].partition("/")
            sents = papers.get(cited, [])
            data = _read_single_json(zf, name)
            for seg in data.get("evidence_segments") or []:
                idxs, strategy = locate_evidence(seg.get("text", ""), sents)
                if strategy != "prefix":
                    continue
                seg = _norm(seg.get("text", ""))
                for i in idxs:
                    s = _norm(sents[i])
                    ratio = len(s) / max(len(seg), 1)
                    lens[round(ratio, 1)] += 1
                    disputed.append(
                        {
                            "id": f"{split}/{cited}/{fname}",
                            "n_sent": len(sents),
                            "seg_len": len(seg),
                            "sent_len": len(s),
                            "ratio": round(ratio, 3),
                            "seg": seg[:150],
                            "sent": s[:150],
                        }
                    )

    print(f"prefix-rule matches: {len(disputed)}")
    print("\nlen(sentence)/len(segment) histogram:")
    for k in sorted(lens):
        print(f"  {k}: {lens[k]}")

    short = [d for d in disputed if d["ratio"] < 0.9]
    print(f"\nmatches where sentence covers <90% of segment: {len(short)}")
    print("\n--- shortest 12 matches by absolute sentence length ---")
    for d in sorted(disputed, key=lambda x: x["sent_len"])[:12]:
        print(f"\n[{d['sent_len']:5d}/{d['seg_len']:5d} = {d['ratio']}] {d['id']}")
        print(f"  SEG : {d['seg']!r}")
        print(f"  SENT: {d['sent']!r}")


if __name__ == "__main__":
    main(sys.argv[1])