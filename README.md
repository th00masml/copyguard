# CopyGuard

**A decoding-time constraint that makes verbatim extraction a structural guarantee rather than a behaviour we hope for.**

When an LLM extracts a field from a document — a name, an invoice number, a diagnosis code — nothing stops it from producing a *plausible* answer instead of the *correct* one. `Käßmann` becomes `Kassmann`; `1.249,90 EUR` is silently renormalised to `1,249.90 EUR`; `Kowalski` becomes `Kowalskl`, a single-character corruption that survives spell-check.

The method is language-agnostic — it operates on the source string, not on any lexicon — and is evaluated here across English, German and Polish. Prompting ("copy exactly, do not paraphrase") reduces this but cannot rule it out, and post-hoc validation can only reject a bad answer after it has been generated.

CopyGuard removes the failure mode at its source. While a field marked `verbatim` is being decoded, the logit vector is masked down to exactly those tokens that keep the emitted text a literal substring of the source document. The model still decides *what* to copy and *when to stop*; it becomes structurally incapable of emitting anything the source does not contain.

```
source:  "Jan Kowalski, ul. Zielona 5"
emitted: "Kowal"
                 ↓  vocabulary masked to continuations of "Kowal" in the source
allowed: "ski"  "s"                    ← the only literal continuations
blocked: "Kowalskl"  "z"  "ki"  …      ← unreachable, not merely unlikely
```

## Why character-level, not token-level

The obvious implementation — build a trie over the *tokens* of the source document — does not work. Tokenization is context-dependent: `Kowalski` is segmented differently after a quotation mark than after a space, and byte-level BPE splits diacritics — the `ś` in `Wiśniewski`, the `ü` in `Müller` — across multiple tokens wherever the vocabulary has no precomposed token for them. A token-level trie built from one segmentation of the source will reject valid continuations that arise under another.

CopyGuard therefore matches on **decoded strings**. Every token id is mapped to the literal text it emits, and those strings are inserted into a character trie. Matching walks the trie against the raw source text, so tokenization boundaries stop mattering entirely. The cost is one vocabulary decode per model (cached) and a trie build measured in milliseconds.

## Results

Measured against the full 151,643-token Qwen2.5 vocabulary, on semi-structured documents in English, German and Polish. Reproduce with `python benchmarks/bench_constraint.py`.

| Property | Measurement |
|---|---|
| Correctness vs. brute-force reference | **0 mismatches / 658 decode steps** |
| Vocabulary surviving the mask (anchored span) | **2.1 tokens — 0.001%** of vocabulary |
| Vocabulary surviving at span start | 154 tokens — 0.10% |
| Masking latency per decode step | **0.005 ms** mean, 0.028 ms p95 |
| Trie build (one-off, amortized) | 109 ms |

The correctness figure is a *differential test*: `CopySpan` tracks candidate source offsets incrementally, and is checked at every step against a deliberately naive reference that rescans the source and tests all 151k tokens by direct string comparison. The selectivity figure is the one that carries the research claim — once a span is anchored, roughly two tokens in the entire vocabulary remain legal, so the constraint binds hard rather than nominally.

Masking cost is ~5µs against a forward pass measured in milliseconds, i.e. the constraint is effectively free relative to inference.

## Start here

The two notebooks are the fastest way in — both ship **with outputs already executed**, so
they can be read without running anything:

| Notebook | What it shows |
|---|---|
| [`notebooks/01_how_it_works.ipynb`](notebooks/01_how_it_works.ipynb) | The mechanism on a 13-token toy vocabulary — every step inspectable |
| [`notebooks/02_at_scale.ipynb`](notebooks/02_at_scale.ipynb) | The same against the real 151,643-token Qwen2.5 vocabulary: correctness, selectivity, cost |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # everything: tests, benchmarks, notebooks
```

Or install only what you need:

```bash
pip install -e .            # core constraint, zero dependencies
pip install -e ".[mlx]"     # + MLX logits-processor binding (Apple silicon)
pip install -e ".[hf]"      # + transformers binding (CUDA / CPU)
pip install -e ".[bench]"   # + benchmarks (needs a tokenizer)
pip install -e ".[dev]"     # + pytest
```

The core constraint is pure Python over strings and has **no dependencies**, so it ports to any inference stack that exposes a logits hook. Two bindings ship: `decoder.py` (MLX, Apple silicon) and `decoder_hf.py` (transformers, CUDA/CPU). Select with `--backend {mlx,hf}` in the extraction benchmark.

The two backends pass a logits processor different things — transformers sends the full `input_ids`, mlx_lm sends `[last prompt token] + generated-so-far` — so both bindings measure their baseline on the first call rather than deriving it from prompt length. **Results from the two are not interchangeable:** greedy decoding is deterministic within a backend, but CUDA and Metal kernels reduce in different orders and can flip a near-tied token, so a ladder re-run on the other backend must be regenerated rather than appended to.

## Usage

```python
from copyguard.constraint import VocabTrie, CopySpan

vocab = VocabTrie(decoded_vocab)          # {token_id: decoded_string}
span  = CopySpan("Jan Kowalski, ul. Zielona 5", vocab)

span.allowed()      # -> set of token ids that keep the span a literal substring
span.accept("Kow")  # advance state by the chosen token's string
span.text           # "Kow"
span.is_valid()     # True
```

End-to-end with MLX:

```python
from copyguard.decoder import copy_field, decoded_vocab
from copyguard.constraint import VocabTrie

decoded = decoded_vocab(tokenizer, "Qwen/Qwen2.5-0.5B-Instruct")
vocab   = VocabTrie(decoded)

name = copy_field(model, tokenizer, decoded, vocab,
                  source=document,
                  instruction="Extract the full name of the person.")
# `name` is guaranteed to occur verbatim in `document`
```

### Abstention

Stop tokens are never masked. The model can always end the field, so when the requested information is absent it can return empty rather than being forced to emit *something*. An empty span is treated as valid — it encodes "the model declined to copy", which is the honest answer for a missing field. This matters: a constraint that forced non-empty output would convert hallucination into a different error rather than eliminating it.

## Layout

```
copyguard/
  constraint.py   VocabTrie + CopySpan — the method, dependency-free
  vocab.py        decoded-vocabulary construction, backend-neutral
  decoder.py      MLX logits-processor binding (Apple silicon)
  decoder_hf.py   transformers binding (CUDA / CPU)
tests/
  test_constraint.py   8 tests  — trie matching, span state, abstention
  test_decoder.py      11 tests — masking, token replay, stop-token handling
  test_decoder_hf.py   9 tests  — the same contract under transformers
benchmarks/
  bench_constraint.py  differential correctness + selectivity/latency
  bench_extraction.py  end-to-end accuracy: naive vs prompted vs constrained
  validate_fixture.py  gold-span invariants; run before trusting any number
  fixtures/            30 annotated documents, 177 field extractions
notebooks/
  01_how_it_works.ipynb  the mechanism, on a toy vocabulary
  02_at_scale.ipynb      the same at 151k vocabulary scale
REPORT.md         technical report: method, evaluation, related work, limitations,
                  research plan
requirements.txt  pinned floors for tests, benchmarks and notebooks
```

Run the tests:

```bash
python -m pytest              # or: python tests/test_constraint.py
```

## Prior work

**This mechanism is not novel, and the report says so** ([`REPORT.md` §3](REPORT.md), written against primary sources).

Masking logits to the tokens that keep generation a contiguous substring of a per-request source document was published by DeepMind in 2022 — [GopherCite](https://arxiv.org/abs/2203.11147), Appendix J — and ships today as `guidance.substring()` and llguidance's `substring_chars`. The vocabulary-indexing machinery is standard: [Outlines](https://arxiv.org/abs/2307.09702) precomputes automaton-state→token-set indices, and [XGrammar](https://arxiv.org/abs/2411.15100) and llguidance both build tries over decoded vocabulary strings. llguidance's byte-level `TokTrie` plus pluggable recognizer is architecturally what `constraint.py` implements at character level — and byte-level is the better choice.

What is left is the application and the evaluation: the constraint applied per-field under an extraction schema, abstention as a first-class design element for absent fields, and the question of how the benefit scales with model size. **That evaluation is what this repository now contains** — no published one for this constraint on structured extraction turned up in the survey. Its findings are below and in [`REPORT.md` §4.3](REPORT.md); its limits are stated in §4.6 rather than buried.

## Status and limitations

This is a **research prototype**. What is and is not established:

- **Verified:** the constraint's correctness and cost, against a real 151k vocabulary, by differential testing (above).
- **Measured end-to-end** over 177 field extractions across the Qwen2.5 ladder (0.5B → 7B). Hallucination is 0% under constraint at every size. Exact-match benefit exists **only at 0.5B** (+5.4 points, 8 fixes / 0 breaks, p = 0.0078); at 1.5B, 3B and 7B there is not one discordant pair in 147 trials. See [`REPORT.md` §4.3](REPORT.md).
- **The value narrows to the guarantee.** At 7B the constraint buys nothing on accuracy, and on its own it is not even the best route to abstention: it reaches 36.7% where a hardened abstention prompt reaches **60.0%** unconstrained. What it uniquely provides is **0% invention** rather than merely less of it — the tuned prompt still fabricates 23.3% of absent fields.
- **Use both.** Prompt and constraint compose more than additively: **80.0% correct abstention at 0% invention**, above either alone, for about 2.8 points of present-field exact match. The cost is the prompt's, not the mask's (87.8% prompt-only vs 88.4% combined). This is the one configuration the report recommends.
- **Known limitation — substring, not span-identity, and it dominates.** The guarantee is that the output occurs *somewhere* in the source, not that it is the *right* occurrence. From 1.5B up, every hallucination the constraint removes becomes a misselection instead — it converts errors a downstream substring check would catch into errors it cannot.
- **Known limitation — no normalisation.** Fields that legitimately require reformatting (dates to ISO, currency parsing) cannot be produced under a verbatim constraint and must be handled as a separate post-processing stage.
- **Known limitation — byte-fragment tokens are unreachable.** Tokens holding part of a multi-byte UTF-8 character decode to U+FFFD in isolation and are permanently masked (0.96% of the Qwen2.5 vocabulary). This costs legal routes, never admitting illegal ones, so the guarantee holds. Inert for Latin-script text; may bind for scripts relying on byte fallback.
- **Known limitation — single field per span.** Structured multi-field output requires composing CopyGuard with a schema constraint; the interaction is not yet implemented.
- The MLX binding assumes the 1-D token array that `mlx_lm.generate_step` passes to logits processors. Batched decoding would need the replay logic revisited.

See `REPORT.md` for the full treatment.

## License

MIT
