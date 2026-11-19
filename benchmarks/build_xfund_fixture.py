"""Build an extraction fixture from XFUND, human-annotated forms in seven languages.

The Q6 corpus: same task shape as CORD (extract a named field), different language.
German carries the diacritics and multi-word entities that CORD's short numeric
receipt fields do not, which is the axis the CORD replication left open.

The defaults reproduce the committed German fixture. The other options exist for the
preregistered per-language run (PREREGISTRATION.md): every language, both splits, more
fields and more absent fields per form.

XFUND is CC BY-NC-SA 4.0 (github.com/doc-analysis/XFUND). A fixture built here contains
XFUND text and carries that licence, not the repository's MIT licence (DATA_LICENSES.md).

Run:  python benchmarks/build_xfund_fixture.py [--lang German] [--split train|validation|all]
                                               [--docs N] [--max-fields K] [--absent-per-doc K] [--out FILE]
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

LANGS = {"German": "de", "French": "fr", "Spanish": "es", "Italian": "it",
         "Portuguese": "pt", "Japanese": "ja", "Chinese": "zh"}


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


def load_ids(path: str | None) -> set[str]:
    """Document ids of an existing fixture, for --exclude."""
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        return {d["id"] for d in json.load(f)["documents"]}


def build(n_docs: int, lang: str = "German", split: str = "train",
          max_fields: int = MAX_FIELDS, absent_per_doc: int = 1,
          exclude: set[str] = frozenset()) -> dict:
    from datasets import load_dataset

    raw = []
    for sp in (("train", "validation") if split == "all" else (split,)):
        row = next(iter(load_dataset("FrancophonIA/XFUND", lang, split=sp, streaming=True)))
        # Ids restart per split, so with both splits they get the split as a prefix.
        # --exclude matches either form; a bare id only in train, the split the committed
        # German fixture was drawn from.
        for d in row["documents"]:
            if f"{sp}-{d['id']}" in exclude or (sp == "train" and d["id"] in exclude):
                continue
            raw.append(dict(d, id=d["id"] if split != "all" else f"{sp}-{d['id']}"))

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
            if len(fields) >= max_fields:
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
        for name in absent[:absent_per_doc]:
            fields[name] = {"value": None}

        docs.append({
            "id": doc["id"],
            "lang": LANGS[lang],
            "domain": "form",
            "text": text,
            "fields": fields,
        })

    return {
        "schema_version": 1,
        "provenance": {
            "origin": f"XFUND {lang} (FrancophonIA/XFUND{'' if split == 'train' else ', ' + split})"
                      ", human-annotated forms. "
                      "Document text is the annotated entity texts in reading order; "
                      "gold values are the linked answer to each question and are kept "
                      "only where they occur literally in that text.",
            "caveat": "Chosen to test whether the constraint pays off in proportion to "
                      "how hard a span is to copy (REPORT.md Q6). Absent fields are "
                      "field names frequent elsewhere in the corpus that this form does "
                      "not carry; nothing is authored. Distractors are other answers "
                      "from the same form.",
            "counts": dict(skipped),
            "license": "CC BY-NC-SA 4.0 (XFUND); see DATA_LICENSES.md",
        },
        "documents": docs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=sorted(LANGS), default="German")
    ap.add_argument("--split", choices=("train", "validation", "all"), default="train")
    ap.add_argument("--docs", type=int, default=45)
    ap.add_argument("--max-fields", type=int, default=MAX_FIELDS)
    ap.add_argument("--absent-per-doc", type=int, default=1)
    ap.add_argument("--exclude", help="drop documents whose id occurs in this fixture")
    ap.add_argument("--out", help="default: fixtures/extraction_xfund_<lang>.json")
    args = ap.parse_args()
    if not args.out:
        args.out = os.path.join(os.path.dirname(__file__), "fixtures",
                                f"extraction_xfund_{LANGS[args.lang]}.json")

    fixture = build(args.docs, args.lang, args.split, args.max_fields, args.absent_per_doc,
                    load_ids(args.exclude))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, ensure_ascii=False, indent=2)

    present = sum(sum(1 for v in d["fields"].values() if v["value"]) for d in fixture["documents"])
    absent = sum(sum(1 for v in d["fields"].values() if not v["value"]) for d in fixture["documents"])
    diacritic = sum(1 for d in fixture["documents"] for v in d["fields"].values()
                    if v["value"] and any(ord(c) > 127 for c in v["value"]))
    print(f"documents  : {len(fixture['documents'])}")
    print(f"trials     : {present + absent} ({present} present, {absent} absent)")
    print(f"non-ASCII  : {diacritic} present fields")
    print(f"skipped    : {fixture['provenance']['counts']}")
    print(f"written    : {os.path.relpath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
