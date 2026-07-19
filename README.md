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

## What the constraint costs

Measured against the full 151,643-token Qwen2.5 vocabulary. Reproduce with `python benchmarks/bench_constraint.py`.

| Property | Measurement |
|---|---|
| Correctness vs. brute-force reference | **0 mismatches / 658 decode steps** |
| Vocabulary surviving the mask (anchored span) | **2.1 tokens — 0.001%** of vocabulary |
| Vocabulary surviving at span start | 154 tokens — 0.10% |
| Masking latency per decode step | **0.005 ms** mean, 0.028 ms p95 |
| Trie build (one-off, amortized) | 109 ms |

The correctness figure is a *differential test*: `CopySpan` tracks candidate source offsets incrementally, and is checked at every step against a deliberately naive reference that rescans the source and tests all 151k tokens by direct string comparison. The selectivity figure is the one that carries the research claim — once a span is anchored, roughly two tokens in the entire vocabulary remain legal, so the constraint binds hard rather than nominally.

Masking cost is ~5µs against a forward pass measured in milliseconds, i.e. the constraint is effectively free relative to inference.

## What it buys, measured on three corpora

The mechanism is not novel (see [Prior work](#prior-work)); the evaluation is what this repository is for. Reproduce with `python benchmarks/bench_extraction.py` and `analyze_extraction.py`.

| Corpus | Material | 0.5B: Δ exact match | McNemar |
|---|---|---|---|
| synthetic, 30 docs | Polish/German, diacritics, long entities | +5.4 pts | 8 fixes / 0 breaks, **p = 0.0078** |
| [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2), 50 receipts | short English, numeric fields | **0.0** | 0 / 0 |
| [XFUND-de](https://huggingface.co/datasets/FrancophonIA/XFUND), 45 forms | German, umlauts, long values | +3.2 pts | 7 fixes / 0 breaks, **p = 0.0156** |

**The accuracy benefit is real but narrow.** It appears where copying is hard — diacritics, long multi-word values — and vanishes on short numeric English fields. It is significant only at 0.5B. The synthetic-corpus result alone would have overstated it; CORD alone would have missed it entirely.

**Three things hold on every corpus and every model size:**

- **Zero invented values.** The guarantee is structural, not statistical, and it never failed across three corpora, four model sizes and two masked arms.
- **Zero broken answers.** Across twelve corpus × size cells the constrained arm has never turned a correct answer wrong.
- **A cost that scales with difficulty.** The constraint converts hallucinations into *misselections* — real spans of the document, wrong ones. On German forms at 0.5B it removes 86 hallucinations: 7 become correct, **79 become misselections**. It removes exactly the errors a downstream substring check would have caught, and leaves the ones it cannot.

Whether that trade is worth taking depends on a question this repository does not answer: can anything downstream detect a fabricated value? If yes, prompting is probably enough. If not, the guarantee is the point.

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

What is left is the application and the evaluation: the constraint applied per-field under an extraction schema, abstention as a first-class design element for absent fields, and the question of how the benefit scales with model size. **That evaluation is what this repository now contains** — no published one for this constraint on structured extraction turned up in the survey. Its findings are below and in [`REPORT.md` §4.3](REPORT.md); its limits are stated in §4.7 rather than buried.

## Status and limitations

A **research prototype**, and the honest summary is that the evaluation is the contribution rather than the method.

**Established.** The constraint is correct and cheap (differential test, above). Under it the model cannot emit a value the document does not contain — verified on three corpora and four model sizes without exception. It never turns a correct answer wrong. Its accuracy benefit is confined to hard-to-copy material at small model sizes, and is measurable there.

**Not established.** That this is worth deploying. The benefit is narrow, the cost is a shift from detectable to undetectable errors, and no comparison against `guidance.substring()` — the shipping implementation of the same idea — was run.

**Known limitations:**

- **Substring, not span-identity, and this dominates.** The guarantee is that the output occurs *somewhere* in the source, not that it is the right occurrence. Misselection runs 49–76% of present fields on German forms. The constraint does not address it.
- **Abstention is corpus-dependent.** A hardened prompt plus the constraint reaches 80% correct abstention on the synthetic corpus and 16% on CORD, where the margin over the prompt alone is eight trials against seven. Do not rely on the synthetic figure.
- **No normalisation.** Fields that legitimately require reformatting — dates to ISO, currency parsing — cannot be produced under a verbatim constraint and need a separate stage.
- **Byte-fragment tokens are unreachable.** Tokens holding part of a multi-byte character decode to U+FFFD and are permanently masked (0.96% of the Qwen2.5 vocabulary). This removes legal routes, never admitting illegal ones, so the guarantee holds. A byte-level trie would dissolve it.
- **Single field per span.** Multi-field structured output needs composing with a schema constraint; llguidance already does this and this repository does not.
- **One model family.** Qwen2.5 throughout. Whether the size pattern is a property of scale or of this family is unresolved.
- **The CUDA binding has never run against CUDA.** Written and tested against the transformers contract, unverified on hardware.

**What the commit history shows**, and it is the part worth reading: a novelty claim retracted against primary sources, a binding bug that eight passing tests could not see, a control that refuted this repository's own headline finding, a failed replication reported rather than buried, and a post-hoc explanation that was then tested predictively and held.

See `REPORT.md` for the full treatment.

## License

MIT
