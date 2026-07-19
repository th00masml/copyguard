"""Build an extraction fixture from XFUND, human-annotated forms in German.

The Q6 corpus: same task shape as CORD (extract a named field), different language.
German carries the diacritics and multi-word entities that CORD's short numeric
receipt fields do not, which is the axis the CORD replication left open.

Run:  python benchmarks/build_xfund_fixture.py [--docs N] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

MIN_LEN = 3      # one- and two-character answers are not a copying test
MAX_FIELDS = 5   # cap per document so long forms do not dominate the pool


def clean(label: str) -> str:
    """Question text -> a field name fit for an instruction."""
    s = re.sub(r"\s+", " ", label).strip().rstrip(":").strip()
    return s[:60]


def render(entities: list) -> str:
    """Document text: entity texts in reading order, one per line."""
    ordered = sorted(entities, key=lambda e: (e["box"][1], e["box"][0]))
    return "\n".join(e["text"] for e in ordered if e["text"].strip())


def pairs(entities: list) -> list[tuple[str, str]]:
    """(question text, answer text) via the linking annotation."""
    by_id = {e["id"]: e for e in entities}
    out = []
    for e in entities:
        if e["label"] != "question":
            continue
        for a, b in e.get("linking") or []:
            other = by_id.get(b if a == e["id"] else a)
            if other is not None and other["label"] == "answer":
                out.append((e["text"], other["text"]))
                break
    return out


def build(n_docs: int) -> dict:
    from datasets import load_dataset

    row = next(iter(load_dataset("FrancophonIA/XFUND", "German",
                                 split="train", streaming=True)))
    raw = row["documents"]

    # Field names that recur across the corpus, so an absent one can be asked for
    # without inventing it: the form genuinely has no such line.
    common = collections.Counter()
    for doc in raw:
        for q, _ in pairs(doc["document"]):
            common[clean(q)] += 1
    frequent = [name for name, n in common.most_common(40) if n >= 3]

    docs, skipped = [], collections.Counter()
    for doc in raw:
        if len(docs) >= n_docs:
            break
        ents = doc["document"]
        text = render(ents)
        fields, seen = {}, set()

        for q, a in pairs(ents):
            name = clean(q)
            if name in seen or len(a.strip()) < MIN_LEN:
                skipped["short_or_duplicate"] += 1
                continue
            if a not in text:
                skipped["non_verbatim"] += 1
                continue
            seen.add(name)
            fields[name] = {"value": a}
            if len(fields) >= MAX_FIELDS:
                break

        if len(fields) < 3:
            skipped["too_few_fields"] += 1
            continue

        answers = sorted({a for _, a in pairs(ents) if a in text and len(a) >= MIN_LEN})
        for name, entry in fields.items():
            others = [a for a in answers if a != entry["value"]][:3]
            if others:
                entry["distractors"] = others

        absent = [f for f in frequent if f not in seen]
        if not absent:
            skipped["no_absent_field"] += 1
            continue
        fields[absent[0]] = {"value": None}

        docs.append({
            "id": doc["id"],
            "lang": "de",
            "domain": "form",
            "text": text,
            "fields": fields,
        })

    return {
        "schema_version": 1,
        "provenance": {
            "origin": "XFUND German (FrancophonIA/XFUND), human-annotated forms. "
                      "Document text is the annotated entity texts in reading order; "
                      "gold values are the linked answer to each question and are kept "
                      "only where they occur literally in that text.",
            "caveat": "Chosen to test whether the constraint pays off in proportion to "
                      "how hard a span is to copy (REPORT.md Q6). Absent fields are "
                      "field names frequent elsewhere in the corpus that this form does "
                      "not carry; nothing is authored. Distractors are other answers "
                      "from the same form.",
            "counts": dict(skipped),
        },
        "documents": docs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=45)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "fixtures", "extraction_xfund_de.json"))
    args = ap.parse_args()

    fixture = build(args.docs)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, ensure_ascii=False, indent=2)

    present = sum(sum(1 for v in d["fields"].values() if v["value"]) for d in fixture["documents"])
    absent = sum(sum(1 for v in d["fields"].values() if not v["value"]) for d in fixture["documents"])
    diacritic = sum(1 for d in fixture["documents"] for v in d["fields"].values()
                    if v["value"] and any(c in v["value"] for c in "äöüÄÖÜß"))
    print(f"documents  : {len(fixture['documents'])}")
    print(f"trials     : {present + absent} ({present} present, {absent} absent)")
    print(f"with umlaut: {diacritic} present fields")
    print(f"skipped    : {fixture['provenance']['counts']}")
    print(f"written    : {os.path.relpath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
