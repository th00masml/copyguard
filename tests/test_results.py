"""Every number REPORT.md sections 4.3, 4.5 and 4.6 quote, pinned to the cached results files.

If a table in the report and a figure here disagree, the file wins and the report is wrong.
"""

import collections
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BENCH = os.path.join(ROOT, "benchmarks")
sys.path.insert(0, BENCH)

from analyze_lenient import analyse, is_placeholder  # noqa: E402


def load(name):
    with open(os.path.join(BENCH, name), encoding="utf-8") as f:
        data = json.load(f)
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in data["records"]:
        by[r["model"].split("Qwen2.5-")[1].split("-Instruct")[0]][r["arm"]][(r["doc"], r["field"])] = r
    return data, by


def fixture(name):
    with open(os.path.join(BENCH, "fixtures", name), encoding="utf-8") as f:
        return {d["id"]: d for d in json.load(f)["documents"]}


def classify(output, present, value, source):
    out = output.strip()
    if present:
        if out == "":
            return "abstained"
        return "exact" if out == value else ("misselected" if out in source else "hallucinated")
    if out == "":
        return "correct"
    return "spurious_grounded" if out in source else "spurious_invented"


def fixes_breaks(arms, hit):
    keys = [k for k, r in arms["prompted"].items() if r["present"]]
    p = {k for k in keys if hit(arms["prompted"][k])}
    c = {k for k in keys if hit(arms["constrained"][k])}
    return len(c - p), len(p - c)


@pytest.mark.parametrize("name,fx", [("results_mlx.json", "extraction_gold.json"),
                                     ("results_cord.json", "extraction_cord.json"),
                                     ("results_xfund_de.json", "extraction_xfund_de.json"),
                                     ("results_hf_1.5b.json", "extraction_gold.json")])
def test_records_are_consistent_with_their_fixture(name, fx):
    """Gold equals the fixture value, outcome equals the classifier, no cp852 mojibake,
    and every non-empty output of a masked arm is a substring of its document."""
    data, _ = load(name)
    docs = fixture(fx)
    for r in data["records"]:
        doc = docs[r["doc"]]
        value = doc["fields"][r["field"]]["value"]
        assert "├" not in r["output"] and "├" not in (r["gold"] or ""), (name, r["doc"], r["field"])
        if r["present"]:
            assert r["gold"] == value
        assert classify(r["output"], r["present"], value, doc["text"]) == r["outcome"]
        if r["arm"] in ("constrained", "constrained-tuned") and r["output"].strip():
            assert r["output"].strip() in doc["text"], (name, r["arm"], r["doc"], r["field"])


def test_section_4_3_ladder_and_abstention():
    _, by = load("results_mlx.json")
    strict = {m: fixes_breaks(by[m], lambda r: r["outcome"] == "exact") for m in by}
    assert strict == {"0.5B": (8, 0), "1.5B": (0, 0), "3B": (0, 0), "7B": (0, 0)}
    removed = {}
    for m, arms in by.items():
        was = [k for k, r in arms["prompted"].items() if r["present"] and r["outcome"] == "hallucinated"]
        removed[m] = collections.Counter(arms["constrained"][k]["outcome"] for k in was)
    assert removed["0.5B"] == {"exact": 8, "misselected": 28}
    assert removed["1.5B"] == {"misselected": 2} and removed["3B"] == {"misselected": 8}
    assert removed["7B"] == {"misselected": 2}
    absent = {a: collections.Counter(r["outcome"] for r in by["7B"][a].values() if not r["present"])
              for a in ("prompted", "abstain-tuned", "constrained", "constrained-tuned")}
    assert absent["prompted"]["spurious_invented"] == 28 and absent["prompted"]["correct"] == 0
    assert absent["abstain-tuned"]["correct"] == 18 and absent["abstain-tuned"]["spurious_invented"] == 7
    assert absent["constrained"]["correct"] == 11 and absent["constrained"]["spurious_invented"] == 0
    assert absent["constrained-tuned"]["correct"] == 24 and absent["constrained-tuned"]["spurious_invented"] == 0
    assert "abstain-tuned" not in by["0.5B"], "the tuned arms were run at 7B only"


def test_section_4_3_invented_outputs_are_mostly_the_word_nothing():
    _, by = load("results_mlx.json")
    fabricated = {}
    for m, arms in by.items():
        inv = [r["output"] for r in arms["prompted"].values() if not r["present"] and r["outcome"] == "spurious_invented"]
        fabricated[m] = sum(not is_placeholder(o) for o in inv)
        if m == "7B":
            assert len(inv) == 28 and all(o.strip().lower() == "nothing" for o in inv)
    assert fabricated == {"0.5B": 11, "1.5B": 5, "3B": 3, "7B": 0}
    tuned = [r["output"] for r in by["7B"]["abstain-tuned"].values() if not r["present"] and r["outcome"] == "spurious_invented"]
    assert len(tuned) == 7 and sum(o.strip() == "---" for o in tuned) == 6


def test_section_4_5_cord():
    _, by = load("results_cord.json")
    assert all(sorted(by[m]) == ["constrained", "naive", "prompted"] for m in by), "no tuned arm on CORD"
    assert {m: fixes_breaks(by[m], lambda r: r["outcome"] == "exact") for m in by} == \
        {"0.5B": (0, 0), "1.5B": (0, 0), "3B": (2, 0), "7B": (0, 0)}
    removed = {}
    for m, arms in by.items():
        was = [k for k, r in arms["prompted"].items() if r["present"] and r["outcome"] == "hallucinated"]
        removed[m] = (len(was), collections.Counter(arms["constrained"][k]["outcome"] for k in was))
    assert {m: n for m, (n, _) in removed.items()} == {"0.5B": 2, "1.5B": 1, "3B": 3, "7B": 8}
    assert removed["3B"][1] == {"exact": 2, "misselected": 1}
    assert removed["7B"][1] == {"misselected": 6, "abstained": 2}
    absent = {a: collections.Counter(r["outcome"] for r in by["7B"][a].values() if not r["present"])
              for a in ("prompted", "constrained")}
    assert sum(absent["prompted"].values()) == 50
    assert absent["prompted"]["correct"] == 0 and absent["prompted"]["spurious_invented"] == 12
    assert absent["constrained"]["correct"] == 1 and absent["constrained"]["spurious_invented"] == 0
    inv = [r["output"].strip().lower() for r in by["7B"]["prompted"].values()
           if not r["present"] and r["outcome"] == "spurious_invented"]
    assert inv.count("nothing") == 11


def test_section_4_6_xfund_strict_and_contains_gold():
    _, by = load("results_xfund_de.json")
    assert {m: fixes_breaks(by[m], lambda r: r["outcome"] == "exact") for m in by} == \
        {"0.5B": (7, 0), "1.5B": (2, 0), "3B": (1, 0), "7B": (4, 0)}
    assert {m: fixes_breaks(by[m], lambda r: bool(r["contains_gold"])) for m in by} == \
        {"0.5B": (5, 11), "1.5B": (3, 6), "3B": (2, 8), "7B": (4, 0)}
    was = [k for k, r in by["0.5B"]["prompted"].items() if r["present"] and r["outcome"] == "hallucinated"]
    became = collections.Counter(by["0.5B"]["constrained"][k]["outcome"] for k in was)
    assert len(was) == 86 and became == {"exact": 7, "misselected": 79}


def test_never_breaks_is_a_strict_scorer_property():
    for name in ("results_mlx.json", "results_cord.json", "results_xfund_de.json"):
        _, by = load(name)
        for m in by:
            assert fixes_breaks(by[m], lambda r: r["outcome"] == "exact")[1] == 0, (name, m)
    _, by = load("results_mlx.json")
    assert fixes_breaks(by["3B"], lambda r: bool(r["contains_gold"])) == (2, 1)


def test_analyze_lenient_agrees_with_the_report():
    res = analyse(os.path.join(BENCH, "results_xfund_de.json"))["models"]
    assert [res[m]["contains_gold_fixes_breaks"] for m in ("0.5B", "1.5B", "3B", "7B")] == \
        [(5, 11), (3, 6), (2, 8), (4, 0)]
    res = analyse(os.path.join(BENCH, "results_mlx.json"))["models"]
    assert [res[m]["absent"]["prompted"]["fabricated"] for m in ("0.5B", "1.5B", "3B", "7B")] == [11, 5, 3, 0]


def test_no_duplicate_results_file():
    assert not os.path.exists(os.path.join(BENCH, "results_extraction.json"))


def test_masked_generation_count_quoted_in_the_introduction():
    """REPORT.md §1 counts the masked generations whose verbatimness the first test checks."""
    counts = {}
    for name in ("results_mlx.json", "results_cord.json", "results_xfund_de.json", "results_hf_1.5b.json"):
        data, _ = load(name)
        masked = [r for r in data["records"] if r["arm"] in ("constrained", "constrained-tuned")]
        counts[name] = (len(masked), sum(1 for r in masked if r["output"].strip()))
    three = [counts[n] for n in ("results_mlx.json", "results_cord.json", "results_xfund_de.json")]
    assert (sum(c[0] for c in three), sum(c[1] for c in three)) == (2901, 2857)
    assert counts["results_hf_1.5b.json"] == (354, 354)
