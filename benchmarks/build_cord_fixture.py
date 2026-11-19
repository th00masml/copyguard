"""Build an extraction fixture from CORD, a human-annotated receipt corpus.

Run:  python benchmarks/build_cord_fixture.py [--docs N] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

# Scalar fields worth extracting, as (gt_parse path, fixture name). Menu lines are
# excluded beyond the first item: a receipt carries a dozen of them and they would
# dominate the trial pool.
FIELDS = [
    (("total", "total_price"), "total_price"),
    (("sub_total", "subtotal_price"), "subtotal_price"),
    (("sub_total", "tax_price"), "tax_price"),
    (("total", "cashprice"), "cash_price"),
    (("total", "changeprice"), "change_price"),
    (("total", "menuqty_cnt"), "item_count"),
]


def render(gt: dict) -> str:
    """Document text: one line per annotated line, words space-joined."""
    return "\n".join(" ".join(w["text"] for w in ln.get("words", []))
                     for ln in gt.get("valid_line", []))


def dig(parse: dict, path: tuple):
    for key in path:
        if not isinstance(parse, dict) or key not in parse:
            return None
        parse = parse[key]
    return parse if isinstance(parse, str) else None


def prices(gt: dict) -> list[str]:
    """Every price-ish token in the document, for use as distractors."""
    out = []
    for ln in gt.get("valid_line", []):
        if "price" in (ln.get("category") or ""):
            t = " ".join(w["text"] for w in ln.get("words", []))
            if t:
                out.append(t)
    return out


def build(n_docs: int, absent_per_doc: int = 1, exclude: set[str] = frozenset()) -> dict:
    from datasets import load_dataset

    ds = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True)
    docs, skipped = [], collections.Counter()

    for i, sample in enumerate(itertools.islice(ds, n_docs * 3)):
        if len(docs) >= n_docs:
            break
        if f"cord-{i:04d}" in exclude:
            skipped["excluded"] += 1
            continue
        gt = json.loads(sample["ground_truth"])
        text = render(gt)
        parse = gt.get("gt_parse", {})
        if not text or not parse:
            skipped["empty"] += 1
            continue

        present, absent = {}, []
        for path, name in FIELDS:
            value = dig(parse, path)
            if value is None:
                absent.append(name)
            elif value in text:
                present[name] = value
            else:
                # Annotation is not a literal substring. Recorded rather than
                # silently dropped: a verbatim constraint cannot produce it at all.
                skipped["non_verbatim"] += 1

        if len(present) < 2 or not absent:
            skipped["too_few_fields"] += 1
            continue

        fields = {}
        pool = prices(gt)
        for name, value in present.items():
            others = sorted({p for p in pool if p != value and p in text})
            entry = {"value": value}
            if others:
                entry["distractors"] = others[:3]
            fields[name] = entry
        # Absent fields chosen deterministically. The default of one per document
        # reproduces the committed fixture; more raises the absent-field sample (PREREGISTRATION.md).
        for name in sorted(absent)[:absent_per_doc]:
            fields[name] = {"value": None}

        docs.append({
            "id": f"cord-{i:04d}",
            "lang": "en",
            "domain": "receipt",
            "text": text,
            "fields": fields,
        })

    return {
        "schema_version": 1,
        "provenance": {
            "origin": "CORD (naver-clova-ix/cord-v2), human-annotated receipts. "
                      "Document text is rendered from the annotated OCR lines; gold "
                      "values are taken from gt_parse and kept only where they occur "
                      "literally in that text.",
            "caveat": "Absent fields are genuine: the receipt carries no such line, so "
                      "gt_parse has no entry. Nothing is authored. Distractors are other "
                      "price lines from the same receipt.",
            "counts": dict(skipped),
            "license": "CC BY 4.0 (CORD); see DATA_LICENSES.md",
        },
        "documents": docs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=50)
    ap.add_argument("--absent-per-doc", type=int, default=1,
                    help="absent fields asked per receipt (default 1 = the committed fixture)")
    ap.add_argument("--exclude", help="drop receipts whose id occurs in this fixture")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "fixtures", "extraction_cord.json"))
    args = ap.parse_args()

    exclude = set()
    if args.exclude:
        with open(args.exclude, encoding="utf-8") as f:
            exclude = {d["id"] for d in json.load(f)["documents"]}
    fixture = build(args.docs, args.absent_per_doc, exclude)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, ensure_ascii=False, indent=2)

    n_present = sum(sum(1 for v in d["fields"].values() if v["value"]) for d in fixture["documents"])
    n_absent = sum(sum(1 for v in d["fields"].values() if not v["value"]) for d in fixture["documents"])
    print(f"documents : {len(fixture['documents'])}")
    print(f"trials    : {n_present + n_absent} ({n_present} present, {n_absent} absent)")
    print(f"skipped   : {fixture['provenance']['counts']}")
    print(f"written   : {os.path.relpath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
