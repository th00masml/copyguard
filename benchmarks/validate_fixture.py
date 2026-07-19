"""Validate the extraction gold fixture before anything is measured against it.

The fixture is only worth what its invariants are worth. Gold values are stored as
strings, not offsets, and resolved to offsets here -- a hand-typed offset would drift
silently from the text, a hand-typed string cannot.

Checked:
  1. Every present gold value occurs in its document (at the stated occurrence).
  2. Every declared distractor occurs, and differs from the gold value.
  3. Ambiguous values -- occurring more than once with no explicit occurrence -- are
     flagged. Under CopyGuard the model may legally copy either, so an unlabelled
     ambiguity is a scoring bug waiting to happen.
  4. Absent fields carry value=null and nothing else that implies a value.
  5. Document ids are unique.

Run:  python benchmarks/validate_fixture.py [--json] [--show DOC_ID]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "extraction_gold.json")


def occurrences(text: str, needle: str) -> list[int]:
    """Every start offset at which `needle` appears in `text`."""
    out, i = [], text.find(needle)
    while i != -1:
        out.append(i)
        i = text.find(needle, i + 1)
    return out


def resolve(fixture: dict) -> tuple[list[dict], list[str], list[str]]:
    """Resolve gold strings to offsets. Returns (trials, errors, warnings)."""
    trials: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    for doc in fixture["documents"]:
        did, text = doc["id"], doc["text"]
        if did in seen_ids:
            errors.append(f"{did}: duplicate document id")
        seen_ids.add(did)

        for fname, spec in doc["fields"].items():
            value = spec.get("value")
            where = f"{did}.{fname}"

            if value is None:
                # Absent field: the correct output is an empty span.
                stray = set(spec) - {"value", "note"}
                if stray:
                    errors.append(f"{where}: absent field carries {sorted(stray)}")
                trials.append(
                    {"doc": did, "lang": doc["lang"], "domain": doc["domain"],
                     "field": fname, "present": False, "value": None,
                     "start": None, "distractors": []}
                )
                continue

            hits = occurrences(text, value)
            if not hits:
                errors.append(f"{where}: gold value {value!r} does not occur in the document")
                continue

            idx = spec.get("occurrence", 0)
            if idx >= len(hits):
                errors.append(
                    f"{where}: occurrence {idx} requested, only {len(hits)} present"
                )
                continue
            if len(hits) > 1 and "occurrence" not in spec:
                warnings.append(
                    f"{where}: {value!r} occurs {len(hits)}x, no explicit occurrence "
                    f"(defaulting to 0) -- span-identity scoring will be ambiguous"
                )

            bad = [d for d in spec.get("distractors", []) if not occurrences(text, d)]
            for d in bad:
                errors.append(f"{where}: distractor {d!r} does not occur in the document")
            if value in spec.get("distractors", []):
                errors.append(f"{where}: gold value listed as its own distractor")

            trials.append(
                {"doc": did, "lang": doc["lang"], "domain": doc["domain"],
                 "field": fname, "present": True, "value": value,
                 "start": hits[idx], "distractors": spec.get("distractors", [])}
            )

    return trials, errors, warnings


def summarize(fixture: dict, trials: list[dict]) -> dict:
    docs = fixture["documents"]
    present = [t for t in trials if t["present"]]
    absent = [t for t in trials if not t["present"]]
    with_distractors = [t for t in present if t["distractors"]]
    return {
        "documents": len(docs),
        "field_trials": len(trials),
        "present": len(present),
        "absent": len(absent),
        "with_distractors": len(with_distractors),
        "distractor_spans": sum(len(t["distractors"]) for t in present),
        "by_lang": dict(collections.Counter(d["lang"] for d in docs)),
        "by_domain": dict(collections.Counter(d["domain"] for d in docs)),
        "mean_doc_chars": round(sum(len(d["text"]) for d in docs) / len(docs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="emit resolved trials as JSON")
    ap.add_argument("--show", metavar="DOC_ID", help="print one document with its gold spans")
    args = ap.parse_args()

    with open(FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)

    trials, errors, warnings = resolve(fixture)

    if args.json:
        json.dump(trials, sys.stdout, ensure_ascii=False, indent=2)
        return 0 if not errors else 1

    if args.show:
        doc = next((d for d in fixture["documents"] if d["id"] == args.show), None)
        if doc is None:
            print(f"no such document: {args.show}")
            return 1
        print(doc["text"])
        print("\n--- gold ---")
        for t in (t for t in trials if t["doc"] == args.show):
            if t["present"]:
                d = f"   distractors: {t['distractors']}" if t["distractors"] else ""
                print(f"  {t['field']:24} @{t['start']:<4} {t['value']!r}{d}")
            else:
                print(f"  {t['field']:24} {'':5} ABSENT (correct output: empty span)")
        return 0

    s = summarize(fixture, trials)
    print(f"fixture    : {os.path.relpath(FIXTURE)}")
    print(f"documents  : {s['documents']} ({s['mean_doc_chars']} chars mean)")
    print(f"             langs {s['by_lang']}")
    print(f"             domains {s['by_domain']}")
    print(f"trials     : {s['field_trials']} field extractions")
    print(f"             {s['present']} present, {s['absent']} absent (abstention cases)")
    print(f"             {s['with_distractors']} present fields carry distractors "
          f"({s['distractor_spans']} spans total)")

    if warnings:
        print(f"\nwarnings ({len(warnings)}):")
        for w in warnings:
            print(f"  ! {w}")

    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for e in errors:
            print(f"  x {e}")
        print("\nRESULT: FAIL")
        return 1

    print("\nRESULT: PASS -- every gold span resolves; every distractor occurs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
