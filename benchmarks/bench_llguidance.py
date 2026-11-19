"""CopyGuard against llguidance's `substring_chars` primitive, mask for mask (REPORT.md §4.7).

Both are exact substring constraints, so under greedy decoding they produce the same output
whenever they allow the same token set at every state the decoder visits. This script checks
that directly instead of arguing it: it walks both matchers through the same token sequence
and compares the allowed sets at every step.

Two kinds of walk, on every document of the three committed fixtures:
  gold    the tokenizer's own encoding of each present gold value, fed token by token
  random  random walks over tokens both constraints allow (seeded)

At each step it records tokens only llguidance allows and tokens only CopyGuard allows.
The expected difference is one-sided: llguidance works on bytes, so a token holding part of
a multi-byte UTF-8 character is legal there and permanently masked here (REPORT.md §2.2).
A token CopyGuard allows and llguidance does not would be a soundness bug in one of them.

Tokenizer. With --tokenizer-json it uses that file (e.g. Qwen2.5's tokenizer.json; this is
the comparison REPORT.md §4.7 still lacks, because the environment that produced the committed
run could not reach the HuggingFace Hub). Without it, it trains a byte-level BPE tokenizer of
--vocab-size on the fixture texts, which is deterministic and exercises the byte-fragment case
harder than Qwen2.5 does, since a small vocabulary carries fewer precomposed diacritics.

Run:  pip install llguidance tokenizers
      python benchmarks/bench_llguidance.py                       # local BPE, writes results_llguidance.json
      python benchmarks/bench_llguidance.py --tokenizer-json path/to/tokenizer.json --out results_llguidance_qwen.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from copyguard.constraint import CopySpan, VocabTrie  # noqa: E402

FIXTURES = ["extraction_gold.json", "extraction_cord.json", "extraction_xfund_de.json"]
FRAGMENT = "�"
EOS = "<|endoftext|>"


def load_corpora() -> dict[str, list[dict]]:
    out = {}
    for name in FIXTURES:
        with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
            out[name] = json.load(f)["documents"]
    return out


def train_local_bpe(texts: list[str], vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def find_eos(tok) -> int:
    for s in (EOS, "<|im_end|>", "</s>", "<eos>"):
        i = tok.token_to_id(s)
        if i is not None:
            return i
    raise SystemExit("no EOS token found; pass a tokenizer with <|endoftext|>, <|im_end|>, </s> or <eos>")


def decoded_vocab(tok, eos: int) -> dict[int, str]:
    """Token id -> the literal string it emits in isolation, as CopyGuard sees it."""
    out = {}
    for i in range(tok.get_vocab_size(with_added_tokens=True)):
        if i == eos:
            continue
        s = tok.decode([i], skip_special_tokens=False)
        if s:
            out[i] = s
    return out


def bitmask_to_set(mask: bytes, n: int) -> set[int]:
    return {i for i in range(n) if mask[i >> 3] >> (i & 7) & 1}


def reachable(text: str, trie: VocabTrie, fragment_ids: set[int], decoded: dict[int, str]) -> bool:
    """Can `text` be spelled out of tokens CopyGuard admits at all (no byte-fragment tokens)?"""
    ok = [False] * (len(text) + 1)
    ok[0] = True
    for i in range(len(text)):
        if not ok[i]:
            continue
        for t in trie.matches(text, i):
            if t not in fragment_ids:
                ok[i + len(decoded[t])] = True
    return ok[len(text)]


class Pair:
    """Both matchers on one document, kept in lockstep."""

    def __init__(self, lltok, grammar_cache, trie, source, eos, n):
        import llguidance

        self.n = n
        self.eos = eos
        t0 = time.perf_counter()
        if source not in grammar_cache:
            grammar_cache[source] = "start: SPAN\nSPAN: %regex " + json.dumps({"substring_chars": source}) + "\n"
        self.ll = llguidance.LLMatcher(lltok, grammar_cache[source], log_level=0)
        self.ll_build_ms = (time.perf_counter() - t0) * 1000
        if self.ll.is_error():
            raise RuntimeError(self.ll.get_error())
        self.cg = CopySpan(source, trie)

    def masks(self, timings):
        t0 = time.perf_counter()
        bits = self.ll.compute_bitmask()
        t1 = time.perf_counter()
        cg = self.cg.allowed()
        t2 = time.perf_counter()
        timings["llguidance"].append((t1 - t0) * 1000)
        timings["copyguard"].append((t2 - t1) * 1000)
        ll = bitmask_to_set(bits, self.n)
        cg = set(cg)
        cg.add(self.eos)  # stop is never masked (§2.4)
        return ll, cg

    def accept(self, tid, piece):
        assert self.ll.consume_token(tid), self.ll.get_error()
        self.cg.accept(piece)


def run(args) -> dict:
    import llguidance
    import tokenizers

    corpora = load_corpora()
    texts = [d["text"] for name in FIXTURES for d in corpora[name]]

    if args.tokenizer_json:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer_json)
        tok_desc = {"kind": "file", "path": os.path.basename(args.tokenizer_json)}
    else:
        tok = train_local_bpe(texts, args.vocab_size)
        tok_desc = {"kind": "byte-level BPE trained on the 125 fixture documents", "vocab_size": args.vocab_size}

    eos = find_eos(tok)
    tok_json = tok.to_str()
    n = tok.get_vocab_size(with_added_tokens=True)
    lltok = llguidance.LLTokenizer(tok_json, n_vocab=n, eos_token=eos)
    decoded = decoded_vocab(tok, eos)
    trie = VocabTrie(decoded)
    fragment_ids = {t for t, s in decoded.items() if FRAGMENT in s}
    tok_desc.update(
        n_tokens=n,
        eos_id=eos,
        byte_fragment_tokens=len(fragment_ids),
        sha256=hashlib.sha256(tok_json.encode()).hexdigest()[:16],
    )

    rng = random.Random(args.seed)
    grammar_cache: dict[str, str] = {}
    timings = {"llguidance": [], "copyguard": []}
    build_ms = []
    per_corpus = {}

    def step_stats(pair, stats):
        ll, cg = pair.masks(timings)
        ll_only, cg_only = ll - cg, cg - ll
        stats["steps"] += 1
        stats["equal_steps"] += not ll_only and not cg_only
        stats["ll_only_tokens"] += len(ll_only)
        stats["ll_only_non_fragment"] += len(ll_only - fragment_ids)
        stats["cg_only_tokens"] += len(cg_only)
        if cg_only and len(stats["cg_only_examples"]) < 5:
            stats["cg_only_examples"].append(sorted(decoded.get(t, "<eos>") for t in cg_only)[:5])
        return ll & cg

    for name in FIXTURES:
        stats = dict(steps=0, equal_steps=0, ll_only_tokens=0, ll_only_non_fragment=0, cg_only_tokens=0,
                     cg_only_examples=[], gold_values=0, gold_canonical_through_fragment=0,
                     gold_unreachable_for_copyguard=0, random_walks=0)
        docs = corpora[name]
        for d in docs:
            for f in d["fields"].values():
                v = f.get("value")
                if not v:
                    continue
                stats["gold_values"] += 1
                if not reachable(v, trie, fragment_ids, decoded):
                    stats["gold_unreachable_for_copyguard"] += 1
                ids = tok.encode(v, add_special_tokens=False).ids
                if any(t in fragment_ids for t in ids):
                    # CopyGuard cannot follow this path by construction; count it, walk the rest.
                    stats["gold_canonical_through_fragment"] += 1
                    continue
                pair = Pair(lltok, grammar_cache, trie, d["text"], eos, n)
                build_ms.append(pair.ll_build_ms)
                for t in ids:
                    both = step_stats(pair, stats)
                    if t not in both:
                        raise AssertionError(f"gold token {decoded.get(t)!r} masked by a constraint in {d['id']}")
                    pair.accept(t, decoded[t])
                step_stats(pair, stats)
        for _ in range(args.walks):
            d = rng.choice(docs)
            pair = Pair(lltok, grammar_cache, trie, d["text"], eos, n)
            stats["random_walks"] += 1
            for _ in range(rng.randint(1, args.max_steps)):
                both = step_stats(pair, stats) - {eos}
                if not both:
                    break
                t = rng.choice(sorted(both))
                pair.accept(t, decoded[t])
        per_corpus[name] = stats

    def summary(xs):
        xs = sorted(xs)
        return {"mean_ms": round(statistics.fmean(xs), 4), "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 4), "n": len(xs)}

    return {
        "what": "allowed-token sets of CopyGuard and llguidance substring_chars, compared at every step",
        "seed": args.seed,
        "walks_per_corpus": args.walks,
        "max_steps": args.max_steps,
        "tokenizer": tok_desc,
        "versions": {
            "python": platform.python_version(),
            "llguidance": llguidance.get_version() if hasattr(llguidance, "get_version") else "?",
            "tokenizers": tokenizers.__version__,
        },
        "per_corpus": per_corpus,
        "latency": {
            "mask_llguidance": summary(timings["llguidance"]),
            "mask_copyguard": summary(timings["copyguard"]),
            "llguidance_matcher_build": summary(build_ms),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer-json", help="a HF tokenizers tokenizer.json; default trains a local BPE")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--walks", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results_llguidance.json"))
    args = ap.parse_args()
    res = run(args)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for name, s in res["per_corpus"].items():
        print(f"{name:28s} steps {s['steps']:5d}  equal {s['equal_steps']:5d}  "
              f"ll-only {s['ll_only_tokens']:6d} (non-fragment {s['ll_only_non_fragment']})  "
              f"cg-only {s['cg_only_tokens']}  gold unreachable {s['gold_unreachable_for_copyguard']}/{s['gold_values']}")
    print(json.dumps(res["latency"]))
    print(json.dumps(res["tokenizer"]))


if __name__ == "__main__":
    main()
