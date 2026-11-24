# CopyGuard

A decoding-time constraint that makes verbatim extraction structural instead of behavioural.

When an LLM extracts a field from a document (a name, an invoice number, a diagnosis code), nothing stops it from producing a plausible answer instead of the correct one. `Almeida` becomes `Almelda`. An invoice total is silently rounded. A date is normalised into a format that never appeared in the source. Prompting ("copy exactly, do not paraphrase") reduces this but cannot rule it out, and post-hoc validation can only reject a bad answer once it exists.

CopyGuard removes the failure mode at its source. While a field marked `verbatim` is being decoded, the logit vector is masked down to exactly those tokens that keep the emitted text a literal substring of the source document. The model still decides what to copy and when to stop. It becomes structurally incapable of emitting anything the source does not contain.

```
source:  "Sofia Almeida, 41 Grange Road"
emitted: "Alme"
                 vocabulary masked to continuations of "Alme" in the source
allowed: "ida"  "i"                     the only literal continuations
blocked: "Almelda"  "q"  "da"  ...      unreachable, not just unlikely
```

What this does and does not buy: the guarantee is structural, so the masked arm never emits a value absent from the source. It is not an accuracy method. Most errors it removes turn into misselections (a real substring, the wrong one), and the exact-match gain is confined to the smallest model on hard-to-copy text. Details in [`REPORT.md`](REPORT.md).

## Why character-level, not token-level

The obvious implementation, a trie over the tokens of the source document, does not work. Tokenization is context-dependent: `Almeida` is segmented differently after a quotation mark than after a space, and byte-level BPE splits diacritics (`ś`, `ü`) across multiple tokens. A token-level trie built from one segmentation of the source will reject valid continuations that arise under another.

CopyGuard therefore matches on decoded strings. Every token id is mapped to the literal text it emits, and those strings are inserted into a character trie. Matching walks the trie against the raw source text, so tokenization boundaries stop mattering. The cost is one vocabulary decode per model (cached) and a trie build measured in milliseconds.

## Results

Measured against the full 151,643-token Qwen2.5 vocabulary, on five semi-structured documents in English, German and Polish. The numbers are the executed outputs committed in `notebooks/02_at_scale.ipynb` (seed 0; 40 walks for correctness, 150 for selectivity); `python benchmarks/bench_constraint.py` re-runs the same checks with 150 walks for both.

| Property | Measurement |
| --- | --- |
| Correctness vs. brute-force reference | 0 mismatches / 171 decode steps |
| Vocabulary surviving the mask (anchored span) | 2.2 tokens mean, 0.001% of vocabulary (median 1, max 36) |
| Vocabulary surviving at span start | 145.6 tokens, 0.096% |
| Masking latency per decode step | 0.0046 ms mean, 0.0244 ms p95 |
| Trie build (one-off, amortised) | 98 ms |

The correctness figure is a differential test. `CopySpan` tracks candidate source offsets incrementally and is checked at every step against a deliberately naive reference that rescans the source and tests all 151k tokens by direct string comparison.

The selectivity figure is the one that carries the research claim. Once a span is anchored, roughly two tokens in the entire vocabulary remain legal, so the constraint binds hard and not just nominally.

Masking cost is around 5µs against a forward pass measured in milliseconds, so the constraint is effectively free relative to inference.

## Start here

The two notebooks are the fastest way in. Both ship with outputs already executed, so they can be read without running anything.

| Notebook | What it shows |
| --- | --- |
| [`notebooks/01_how_it_works.ipynb`](notebooks/01_how_it_works.ipynb) | The mechanism on a 13-token toy vocabulary, every step inspectable |
| [`notebooks/02_at_scale.ipynb`](notebooks/02_at_scale.ipynb) | The same against the real 151,643-token Qwen2.5 vocabulary: correctness, selectivity, cost |

## Install

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # everything: tests, benchmarks, notebooks
```

Or install only what you need:

```
pip install -e .            # core constraint, zero dependencies
pip install -e ".[mlx]"     # + MLX logits-processor binding (Apple silicon)
pip install -e ".[bench]"   # + benchmarks (needs a tokenizer)
pip install -e ".[dev]"     # + pytest
```

The core constraint is pure Python over strings and has no dependencies, so it ports to any inference stack that exposes a logits hook (vLLM, HF `transformers`, llama.cpp). Only the binding in `decoder.py` is MLX-specific.

## Usage

```python
from copyguard.constraint import VocabTrie, CopySpan

vocab = VocabTrie(decoded_vocab)          # {token_id: decoded_string}
span  = CopySpan("Sofia Almeida, 41 Grange Road", vocab)

span.allowed()      # -> set of token ids that keep the span a literal substring
span.accept("Alm")  # advance state by the chosen token's string
span.text           # "Alm"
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

Stop tokens are never masked. The model can always end the field, so when the requested information is absent it can return empty instead of being forced to emit something. An empty span is treated as valid: it encodes "the model declined to copy", which is the honest answer for a missing field. A constraint that forced non-empty output would convert hallucination into a different error instead of eliminating it.

## Layout

```
copyguard/
  constraint.py   VocabTrie + CopySpan, the method, dependency-free
  decoder.py      MLX logits-processor binding
  decoder_hf.py   transformers (CUDA/CPU) binding
tests/
  test_constraint.py   8 tests:  trie matching, span state, abstention
  test_decoder.py      11 tests: masking, token replay, stop-token handling (skipped without mlx)
  test_decoder_hf.py   9 tests:  the same for the transformers binding (skipped without torch)
  test_results.py      8 tests:  every number REPORT.md §4.3–4.6 quotes, pinned to results_*.json
benchmarks/
  bench_constraint.py  differential correctness + selectivity/latency
  bench_extraction.py  end-to-end accuracy: naive vs prompted vs constrained (+ tuned arms)
  analyze_extraction.py  McNemar and per-model tables over a results file
  analyze_lenient.py   contains-gold scoring, what 'invented' outputs are, hallucination removals
  validate_fixture.py  gold-span invariants; run before trusting any number
  build_cord_fixture.py / build_xfund_fixture.py   the two human-annotated fixtures
  fixtures/            extraction_gold.json: 30 model-authored documents, 177 field extractions;
                       extraction_cord.json (239), extraction_xfund_de.json (265)
  results_*.json       cached per-trial records: mlx ladder, cord, xfund_de, hf_1.5b
notebooks/
  01_how_it_works.ipynb  the mechanism, on a toy vocabulary
  02_at_scale.ipynb      the same at 151k vocabulary scale
REPORT.md         technical report: method, evaluation, related work, limitations,
                  research plan
requirements.txt  pinned floors for tests, benchmarks and notebooks
```

Run the tests:

```
python -m pytest              # 36 tests (39 pytest items; one is parametrised over the four results files); the 20 in test_decoder*.py skip without mlx / torch
```

## Prior work

This mechanism is not novel, and the report says so ([`REPORT.md` §3](REPORT.md), written against primary sources).

Masking logits to the tokens that keep generation a contiguous substring of a per-request source document was published by DeepMind in 2022, in [GopherCite](https://arxiv.org/abs/2203.11147) Appendix J, and ships today as `guidance.substring()` and llguidance's `substring_chars`. The vocabulary-indexing machinery is standard: [Outlines](https://arxiv.org/abs/2307.09702) precomputes automaton-state to token-set indices, and [XGrammar](https://arxiv.org/abs/2411.15100) and llguidance both build tries over decoded vocabulary strings. llguidance's byte-level `TokTrie` plus pluggable recognizer is architecturally what `constraint.py` implements at character level, and byte-level is the better choice.

What is left is the application and the evaluation: the constraint applied per-field under an extraction schema, abstention as a first-class design element for absent fields, and the question of how the benefit scales with model size. That evaluation is what this repository contains. No published one for this constraint on structured extraction turned up in the survey. Its findings are below and in [`REPORT.md` §4.3](REPORT.md); its limits are in §4.5.

## Status and limitations

This is a research prototype. What is and is not established:

- Verified: the constraint's correctness and cost, against a real 151k vocabulary, by differential testing (above).
- Measured end-to-end over 177 field extractions across the Qwen2.5 ladder (0.5B to 7B). Hallucination is 0% under constraint at every size. Exact-match benefit exists only at 0.5B (+5.4 points, 8 fixes / 0 breaks, p = 0.0078); at 1.5B, 3B and 7B there is not one discordant pair in 147 trials. See [`REPORT.md` §4.3](REPORT.md). That 0.5B gain does not replicate on CORD receipts (0 fixes / 0 breaks, §4.5); it returns on XFUND German forms (+3.2 points, 7 / 0, p = 0.0156, §4.6).
- The value narrows to the guarantee. At 7B the constraint buys nothing on accuracy. It takes abstention from 0% to 36.7%, but a hardened abstention prompt reaches 60.0% unconstrained, so the constraint does not beat prompting on abstention, only the weak instruction it was first measured against. What survives the control: only the constraint reaches 0% invention, and only it does so at zero cost to present-field accuracy. The tuned prompt still answers 23.3% of absent fields with a placeholder (`---` on six of seven; none is a fabricated value) and pays 3.4 accuracy points. The constraint's abstention itself does not replicate on CORD receipts (2.0%, one trial in 50; [`REPORT.md` §4.5](REPORT.md)), and the tuned arms were not run there.
- Known limitation, substring and not span-identity, and it dominates. The guarantee is that the output occurs somewhere in the source, not that it is the right occurrence. From 1.5B up, every hallucination the constraint removes becomes a misselection instead. It converts errors a downstream substring check would catch into errors it cannot.
- Known limitation, no normalisation. Fields that legitimately require reformatting (dates to ISO, currency parsing) cannot be produced under a verbatim constraint and must be handled as a separate post-processing stage.
- Known limitation, byte-fragment tokens are unreachable. Tokens holding part of a multi-byte UTF-8 character decode to U+FFFD in isolation and are permanently masked (0.96% of the Qwen2.5 vocabulary). This costs legal routes and never admits illegal ones, so the guarantee holds. Inert for Latin-script text; may bind for scripts relying on byte fallback.
- Known limitation, single field per span. Structured multi-field output requires composing CopyGuard with a schema constraint, and the interaction is not yet implemented.
- The MLX binding assumes the 1-D token array that `mlx_lm.generate_step` passes to logits processors. Batched decoding would need the replay logic revisited.

See `REPORT.md` for the full treatment.

## License

MIT
