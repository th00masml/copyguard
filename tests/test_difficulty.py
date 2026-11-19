"""PREREGISTRATION.md §1 quotes an exploratory split of the committed results; pin it."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "benchmarks")
sys.path.insert(0, BENCH)

from analyze_difficulty import analyse, binom_two_sided, features, fisher_two_sided, holm  # noqa: E402


def run(results, fixture):
    with open(os.path.join(BENCH, results), encoding="utf-8") as f:
        r = json.load(f)
    with open(os.path.join(BENCH, "fixtures", fixture), encoding="utf-8") as f:
        fx = json.load(f)
    return analyse(r, fx)


def cell(out, stratum):
    s = out[stratum]
    return s["n"], s["fixes"], s["breaks"]


def test_exploratory_split_quoted_in_the_preregistration():
    syn = run("results_mlx.json", "extraction_gold.json")["mlx-community/Qwen2.5-0.5B-Instruct-bf16"]
    assert cell(syn["strata"], "hard") == (43, 2, 0)
    assert cell(syn["strata"], "easy") == (104, 6, 0)
    assert syn["fisher_hard_vs_easy_p"] == 1.0
    assert cell(syn["strata"], "lang:pl") == (52, 6, 0)

    xf = run("results_xfund_de.json", "extraction_xfund_de.json")["mlx-community/Qwen2.5-0.5B-Instruct-bf16"]
    assert cell(xf["strata"], "hard") == (68, 5, 0)
    assert cell(xf["strata"], "easy") == (152, 2, 0)
    assert xf["fisher_hard_vs_easy_p"] == 0.0305

    cord = run("results_cord.json", "extraction_cord.json")["mlx-community/Qwen2.5-0.5B-Instruct-bf16"]
    assert cell(cord["strata"], "hard") == (0, 0, 0) and cell(cord["strata"], "easy") == (189, 0, 0)


def test_statistics():
    assert features("Müller")["hard"] and features("x" * 20)["hard"] and not features("A-4471")["hard"]
    assert binom_two_sided(0, 8) == 0.0078125           # §4.3: 8 fixes / 0 breaks
    assert round(binom_two_sided(2, 11), 3) == 0.065     # 7B absent fields, 2 vs 9
    assert fisher_two_sided(1, 0, 0, 1) == 1.0
    assert holm({"a": 0.01, "b": 0.04, "c": 0.5}) == {"a": 0.03, "b": 0.08, "c": 0.5}
