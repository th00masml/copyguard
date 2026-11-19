"""The fixture builders' options, against a stand-in for `datasets.load_dataset`.

The real corpora come from the HuggingFace Hub; these tests check only the selection logic
the preregistered run depends on (PREREGISTRATION.md §3): defaults unchanged, --exclude,
--absent-per-doc, --split all.
"""

import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))


def fake_datasets(monkeypatch, loader):
    mod = types.ModuleType("datasets")
    mod.load_dataset = loader
    monkeypatch.setitem(sys.modules, "datasets", mod)


# --- XFUND -----------------------------------------------------------------------------

QUESTIONS = ["Name", "Straße", "Ort", "Datum", "Telefon"]


def form(doc_id, skip):
    """A form answering every question except `skip`, so that one is genuinely absent."""
    ents, n = [], 0
    for k, q in enumerate(QUESTIONS):
        if q == skip:
            continue
        qid, aid = n, n + 1
        ents.append({"id": qid, "label": "question", "text": f"{q}:", "box": [0, 10 * k, 5, 0],
                     "linking": [[qid, aid]]})
        ents.append({"id": aid, "label": "answer", "text": f"{q} von {doc_id} Müller",
                     "box": [10, 10 * k, 5, 0], "linking": [[qid, aid]]})
        n += 2
    return {"id": doc_id, "document": ents}


def xfund_loader(name, lang, split, streaming):
    assert name == "FrancophonIA/XFUND" and streaming
    tag = "train" if split == "train" else "val"
    docs = [form(f"de_{tag}_{i}", QUESTIONS[i % len(QUESTIONS)]) for i in range(6)]
    return iter([{"documents": docs}])


def test_xfund_defaults_keep_the_committed_shape(monkeypatch):
    fake_datasets(monkeypatch, xfund_loader)
    from build_xfund_fixture import build

    fx = build(4)
    docs = fx["documents"]
    assert [d["id"] for d in docs] == ["de_train_0", "de_train_1", "de_train_2", "de_train_3"]
    assert all(d["lang"] == "de" for d in docs)
    assert all(sum(v["value"] is None for v in d["fields"].values()) == 1 for d in docs)
    assert fx["provenance"]["origin"].startswith("XFUND German (FrancophonIA/XFUND), ")


def test_xfund_exclude_split_all_and_absent_per_doc(monkeypatch, tmp_path):
    fake_datasets(monkeypatch, xfund_loader)
    from build_xfund_fixture import build

    seen = tmp_path / "seen.json"
    seen.write_text(json.dumps({"documents": [{"id": "de_train_0"}, {"id": "de_train_1"}]}))
    from build_xfund_fixture import load_ids

    fx = build(100, split="all", absent_per_doc=2, exclude=load_ids(str(seen)))
    ids = [d["id"] for d in fx["documents"]]
    assert "train-de_train_0" not in ids and "train-de_train_1" not in ids
    assert "train-de_train_2" in ids and "validation-de_val_0" in ids  # bare ids exclude train only
    assert len(ids) == len(set(ids))
    # Each form lacks one question; "frequent" names that a form does not carry are absent.
    assert all(1 <= sum(v["value"] is None for v in d["fields"].values()) <= 2 for d in fx["documents"])


# --- CORD ------------------------------------------------------------------------------

def receipt(i):
    total, cash = f"{(i + 1) * 1000:,}", f"{(i + 2) * 1000:,}"
    lines = [{"category": "total.total_price", "words": [{"text": total}]},
             {"category": "total.cashprice", "words": [{"text": cash}]}]
    gt = {"valid_line": lines, "gt_parse": {"total": {"total_price": total, "cashprice": cash}}}
    return {"ground_truth": json.dumps(gt)}


def cord_loader(name, split, streaming):
    assert name == "naver-clova-ix/cord-v2" and split == "train" and streaming
    return iter(receipt(i) for i in range(30))


def test_cord_defaults_and_options(monkeypatch):
    fake_datasets(monkeypatch, cord_loader)
    from build_cord_fixture import build

    one = build(5)
    assert [d["id"] for d in one["documents"]] == [f"cord-{i:04d}" for i in range(5)]
    assert all(sum(v["value"] is None for v in d["fields"].values()) == 1 for d in one["documents"])

    more = build(5, absent_per_doc=3, exclude={"cord-0000", "cord-0002"})
    ids = [d["id"] for d in more["documents"]]
    assert "cord-0000" not in ids and "cord-0002" not in ids and len(ids) == 5
    assert all(sum(v["value"] is None for v in d["fields"].values()) == 3 for d in more["documents"])
    assert more["provenance"]["counts"]["excluded"] == 2
