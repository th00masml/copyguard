"""REPORT.md §4.7: CopyGuard against llguidance's substring primitive, mask for mask.

The pinned test reads the committed run and needs nothing installed. The live test reruns a
small version and skips without llguidance and tokenizers.
"""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "benchmarks")
sys.path.insert(0, BENCH)

# steps, steps with identical masks: the figures §4.7 quotes.
PINNED = {
    "extraction_gold.json": (2035, 1806),
    "extraction_cord.json": (1847, 1847),
    "extraction_xfund_de.json": (2042, 1607),
}


def test_committed_run_differs_only_by_byte_fragment_tokens():
    with open(os.path.join(BENCH, "results_llguidance.json"), encoding="utf-8") as f:
        res = json.load(f)
    assert res["tokenizer"]["byte_fragment_tokens"] == 139
    for name, (steps, equal) in PINNED.items():
        s = res["per_corpus"][name]
        assert (s["steps"], s["equal_steps"]) == (steps, equal), name
        assert s["cg_only_tokens"] == 0, name             # CopyGuard never admits what llguidance masks
        assert s["ll_only_non_fragment"] == 0, name       # every extra llguidance token is a byte fragment
        assert s["gold_unreachable_for_copyguard"] == 0, name
        assert s["gold_canonical_through_fragment"] == 0, name


def test_live_small_run_agrees():
    pytest.importorskip("llguidance")
    pytest.importorskip("tokenizers")
    import argparse

    from bench_llguidance import run

    res = run(argparse.Namespace(tokenizer_json=None, vocab_size=2000, walks=5, max_steps=6, seed=1))
    for name, s in res["per_corpus"].items():
        assert s["cg_only_tokens"] == 0, name
        assert s["ll_only_non_fragment"] == 0, name
