# Verbatim-Constrained Decoding for Faithful Information Extraction

Technical report. Bartłomiej Nawara (independent; GitHub th00masml)

Abstract. Masking the logits so that a field can only be decoded as a literal substring of its source document makes invented values structurally unreachable: across three corpora (one synthetic, CORD receipts, XFUND German forms) and four Qwen2.5 sizes (0.5B to 7B), the masked arm produced zero hallucinated values. It does not make extraction more accurate in general. Errors the mask removes mostly migrate into misselection, a real substring of the document that is the wrong one, which a downstream substring check cannot catch. Exact-match gains appear only at 0.5B and only on hard-to-copy material (+5.4 points on the synthetic corpus, +3.2 on XFUND, both significant); on CORD the constraint changes no answer at any size. Under a lenient contains-gold scorer the effect reverses on XFUND below 7B. The mechanism and the constraint are prior art (GopherCite, `guidance.substring`, llguidance); the contribution is the evaluation, and §3.6 lists the one source (Li et al., 2023) that could not be checked and may pre-empt it.

---

## 1. Problem

Large language models are increasingly used to extract structured fields from unstructured documents: names and addresses from contracts, totals from invoices, diagnosis codes from clinical notes. In these settings the model is not asked to write anything. It is asked to locate and reproduce text that already exists.

Generative decoding does not distinguish between the two. At each step the model samples from a distribution over the entire vocabulary, and nothing in that process encodes the requirement that the output already occurred in the input. The result is a characteristic failure mode: outputs that are fluent, plausible and wrong.

- `Kowalski` becomes `Kowalskl`, a single-character corruption that survives spell-check and looks like OCR noise.
- An invoice total of `1.249,90 EUR` becomes `1,249.90 EUR`, silently normalised into a different convention.
- A field absent from the document becomes a confidently invented value, because the decoder has no way to express "not present".

The severity is domain-dependent but the structure is constant: the error is invisible without access to the source document. A downstream consumer sees a well-formed name and has no signal that it is corrupted. In legal, medical and financial extraction, which are precisely the domains where document extraction is commercially deployed, this is the difference between a useful system and an unusable one.

Two standard mitigations are insufficient:

1. Prompting ("copy exactly; do not paraphrase or normalise") shifts the output distribution but provides no guarantee. It reduces error frequency without changing error possibility, and it degrades under distribution shift, long contexts and smaller models.
2. Post-hoc validation (check the output against the source, reject on mismatch) detects the error only after generation. It offers no recovery path other than resampling, which is expensive and not guaranteed to converge. It also cannot distinguish "the model hallucinated" from "the field is genuinely absent".

This report argues for a third approach: make the failure mode structurally unreachable by constraining the decoder itself.

## 2. Method

### 2.1 The guarantee

While decoding a field marked `verbatim`, mask the logit vector at every step to exactly the set of tokens whose emission keeps the generated text a literal substring of the source document. Tokens that would break the substring property receive probability zero. This is structural unreachability, not a penalty.

The model retains full agency over the two decisions that matter: what to copy (which span of the source) and when to stop (including stopping immediately, i.e. abstaining). It loses only the ability to emit text that is not in the source.

Formally, let `S` be the source string, `V` the vocabulary, and `str(t)` the decoded string of token `t`. After emitting text `w`, define the surviving offset set

```
E(w) = { i + |w|  :  S[i : i+|w|] = w }
```

i.e. the end positions of every occurrence of `w` in `S`. The allowed token set is

```
A(w) = { t ∈ V  :  ∃ e ∈ E(w) such that S starts with str(t) at position e }
```

with `E(ε) = {0, 1, …, |S|}`, since before anything is emitted the span may begin anywhere. Stop tokens are unioned into `A` unconditionally (§2.4).

`CopySpan` maintains `E` incrementally: accepting a token filters `E` to those offsets where the token's string actually matched, and advances them by its length. This is `O(|E|)` per step, with `|E|` shrinking rapidly, typically to 1 within a few characters.

The explicit offset set is the naive representation of this state. The principled one is a suffix automaton over `S`, which encodes the same information in a single state with `O(1)` transitions and is what `guidance.substring()` uses (§3.4). The offset set is retained here because it is transparent and because `|E|` collapses almost immediately in practice (§4.2). It is the weaker structure, and a production implementation should prefer the automaton.

### 2.2 Why not a token-level trie

The natural implementation is a trie over the tokens of the source document. It does not work, for a reason that is easy to miss and fatal in practice: subword tokenization is context-dependent.

The same surface string is segmented differently depending on what precedes it. `Kowalski` after a space, after a quotation mark, and at the start of a line may be three different token sequences. Byte-level BPE additionally splits non-ASCII characters (the `ś` in `Wiśniewski`, the `ż` in `Krzyżanowski`, the `ü` in `Müller`) across multiple tokens wherever the vocabulary carries no precomposed token for them, and the split depends on surrounding bytes. A trie built from one tokenization of the source will therefore reject continuations that are perfectly valid under another, causing the constraint to dead-end mid-field on text that demonstrably exists in the document.

Qwen2.5 happens to carry precomposed tokens for these particular characters (§2.3), so on the model measured here the diacritic hazard is latent and not active. It is stated because the design must hold across tokenizers, and the context-dependence argument above is sufficient on its own to rule out a token-level trie.

CopyGuard sidesteps this by matching on decoded strings. Each token id is mapped to the literal text it emits, via `tokenizer.decode`, which resolves byte-level BPE artifacts such as the `Ġ`/`Ċ` markers into real characters. Those strings populate a character trie. Matching walks the trie against the raw source text, so token boundaries never enter the comparison. Tokenization becomes an implementation detail of the model instead of a constraint on the method.

This resolution is not total, and the residue is worth stating precisely. A token carrying only part of a multi-byte UTF-8 character has no valid standalone decoding, and `decode` renders it as the replacement character U+FFFD. Such tokens are unreachable under the constraint, because U+FFFD does not occur in real source text. On Qwen2.5 this affects 1,457 of 151,643 ids (0.96%) and is harmless for Latin-script documents: the vocabulary carries precomposed single tokens for `ś`, `ń`, `ą`, `ü`, `ö`, so diacritic spans traverse normally, verified on every name in §4's corpus. It is a completeness gap and not a soundness one, and §5 states where it could bind.

Character-level is not the endpoint of this design. The choice is three-way (token, character, byte) and the third option is strictly better than the one taken here. XGrammar (§3.1) adopts a byte-level automaton for precisely the reason just described, to support tokens that carry sub-UTF8 characters. Operating on bytes instead of decoded characters makes byte-fragment tokens ordinary and dissolves the 0.96% gap entirely. The contribution of §2.2 is therefore the negative result about token-level tries, which stands. The positive choice of character-level over byte-level is an artifact of implementing against Python `str` and should be read as a limitation, not a design argument. Porting the trie to bytes is straightforward and is the first thing a production implementation should do.

The cost is one full vocabulary decode per model, a few seconds, cached to disk, plus a trie build measured in milliseconds (§4).

### 2.3 Complexity

Querying the allowed set at a given offset costs `O(L)` where `L` is the longest token string, independent of vocabulary size: the trie walk consumes one source character per step and collects token ids at terminal nodes. Total per-decode-step cost is `O(|E| · L)`.

This matters for the practicality claim. A naive implementation testing all `|V|` tokens by string comparison is `O(|V| · |S|)` per step, which on a 151k vocabulary is far too slow to sit inside a decode loop. The trie makes the constraint essentially free relative to a forward pass (§4).

### 2.4 Abstention

Stop tokens are never masked. This is a deliberate design decision, not an implementation convenience.

A constraint that forced non-empty output would not eliminate hallucination. It would convert it into a different error. Faced with a document that does not contain the requested field, a model forced to emit something from the source would emit an arbitrary substring: a grounded error instead of an invented one, but an error nonetheless, and arguably a more insidious one because it passes verbatim validation.

By leaving the stop token always reachable, the empty span becomes expressible and is treated as valid. It encodes "the model declined to copy", which is the correct answer when the field is absent. This makes the constraint's guarantee conditional but honest: whatever is emitted is verbatim, and the model may emit nothing.

## 3. Related work

This section was written against primary sources. Every citation below was verified by retrieving the paper, its LaTeX source, or the library source code. Claims that could not be verified are listed in §3.6 instead of being asserted.

The survey returns the outcome the plan named as most likely, and then goes further. The mechanism is not novel, and neither is the constraint. Indexing a decoded vocabulary to compute per-step token masks is standard practice in structured-generation libraries. Constraining generation to contiguous substrings of a per-request source document, with the exit token always reachable, is published (Menick et al., 2022) and has shipped in a widely used library since 2023. This is recorded plainly below, because the alternative is a novelty claim that any reviewer familiar with this literature would falsify in minutes.

### 3.1 Vocabulary alignment in constrained decoding

The mechanism of §2.2, decode every token id to its literal string, index those strings, walk the index to obtain the allowed set, is established practice.

Outlines (Willard & Louf, arXiv:2307.09702; preprint, no peer-reviewed venue located) precomputes an index `σ: Q → P(V)` from automaton states to vocabulary subsets, preprocessing the vocabulary with the regular expression's FSM and considering every viable starting state. Its Algorithm 4 walks each vocabulary string through the FSM from every state that can read its first character. One correction to the survey plan's guess: the paper's trie is over PDA stack values, not over the vocabulary, so Outlines is prior art for vocabulary indexing and not for a vocabulary trie.

XGrammar (Dong et al., MLSys 2025, arXiv:2411.15100) does build the trie. Its implementation carries `decoded_vocab_`, `sorted_decoded_vocab_` and `trie_subtree_nodes_range_`, a compact trie over decoded vocabulary strings, and splits the vocabulary into context-independent tokens (precomputed into an adaptive token mask cache) and context-dependent ones (under 1% for Llama-3.1 on JSON). It operates on bytes instead of characters, deliberately, to support tokens containing "sub-UTF8 characters": the choice discussed in §2.2.

SynCode (Ugare et al., TMLR 2025, arXiv:2403.01632) precomputes a DFA mask store `M: Q × Γ → {0,1}^|V|` by traversing the DFA for `len(t)` steps per token, offline, at roughly ten minutes per grammar and tokenizer pair.

llama.cpp GBNF grammars use no index at all: `llama_grammar_apply_impl` decodes each candidate id to its piece and rescans every step. It is the naive baseline that indexing exists to avoid.

llguidance (the Guidance backend) is the closest prior art, and the resemblance is architectural. Its `TokTrie` is a prefix tree over bytes, and `TokTrie::from(info, words)` takes only tokenizer information plus the raw vocabulary byte strings, so the trie is grammar-independent. The constraint enters separately as a pluggable `Recognizer`, and `add_bias` walks the trie pruning on `byte_allowed`. That is precisely CopyGuard's architecture with the recognizer factored out, at roughly 50µs per mask for a 128k vocabulary.

Assessment. `VocabTrie` is a character-level rediscovery of llguidance's byte-level `TokTrie`. The one design property that appeared distinctive, supporting a constraint that changes every request instead of a grammar amortised across requests, is already dissolved by llguidance, whose trie is scoped to the tokenizer and not to the constraint.

### 3.2 Constrained semantic decoding

PICARD (Scholak et al., EMNLP 2021, pp. 9895–9901, arXiv:2109.05093) rejects tokens per step, assigning −∞ to those failing incremental parse checks while accepted tokens keep their original score. Two details matter for honest citation: its parser runs on detokenized surface text while masking acts on tokens, and it claims no guarantee, since checks are applied only to the top-k and validity is not enforced over the full vocabulary. It should not be cited as precedent for a hard guarantee.

Synchromesh (Poesia et al., ICLR 2022, arXiv:2201.11227) is the more consequential citation. Its Constrained Semantic Decoding enforces validity "by construction (as opposed to repairing after-the-fact)" on a frozen model, needs no retraining or fine-tuning, and was applied to GPT-3 through the public OpenAI HTTP API by adding a bias to logits. Token and constraint misalignment, which the paper names explicitly, is resolved by deciding prefix-closure membership via Brzozowski derivatives. Its completion-engine axiom A1 makes the stop token the completion of any valid complete program, which is the same "termination must stay reachable" design as §2.4.

Consequence for positioning. "A hard decoding-time guarantee on an unmodified, off-the-shelf model with no retraining" is a description of Synchromesh, not a contrast with it. Further, "the output must remain a substring of document `D`" is a completion engine over a regular language, which makes CopyGuard arguably an instance of CSD with a particularly simple target language.

### 3.3 Copy mechanisms

Pointer Networks (Vinyals et al., NIPS 2015, arXiv:1506.03134) replace the output softmax with attention over input positions. CopyNet (Gu et al., ACL 2016, pp. 1631–1640, arXiv:1603.06393; the paper's title is *Incorporating Copying Mechanism in Sequence-to-Sequence Learning*, and "CopyNet" is the model) mixes generate- and copy-modes under a shared normaliser. Pointer-generator networks (See et al., ACL 2017, pp. 1073–1083, arXiv:1704.04368) interpolate the two with a learned soft switch `p_gen = σ(·)`.

Also in this family: Gulcehre et al. (*Pointing the Unknown Words*, ACL 2016, pp. 140–149, arXiv:1603.08148), Nallapati et al. (CoNLL 2016, pp. 280–290, arXiv:1602.06023), and Miao & Blunsom (*Language as a Latent Variable*, EMNLP 2016, pp. 319–328, arXiv:1609.07317), whose forced-attention FSC model is a training strategy inside that paper and not a separate publication, and is a soft mixture despite the name.

The tempting contrast, architectural bias versus hard constraint, must be stated carefully, because the obvious version is falsifiable. Nallapati et al. take a hard argmax over the copy/generate switch at inference, using the arg max of the posterior probability of generation or pointing, so "copy mechanisms are still probabilistic" is not true as a blanket claim. The claim that survives is narrower and stronger: the copy/generate decision is learned, the generate branch is unconstrained, and therefore no copy architecture guarantees verbatim output.

| Class | Representatives | Can emit text absent from the source? |
| --- | --- | --- |
| Soft gate, nonzero generative mass every step | CopyNet; See et al.; Gulcehre et al.; Miao & Blunsom (FSC) | Yes, provably. The gate is a sigmoid and never attains its limit |
| Hard argmax gate, unconstrained generate branch | Nallapati et al. | Yes, whenever the argmax selects "generate" |
| No generate branch; softmax over input positions only | Vinyals (Ptr-Net); Miao & Blunsom (ASC) | No |

The third row is a genuine concession. A pure pointer network places its entire output distribution over input positions, so every emitted element comes from the input by construction. Two things nonetheless separate it from a decoding-time constraint. It is a bespoke architecture trained from scratch, inapplicable to an unmodified pretrained LLM, and in Vinyals et al. not a text model at all, its tasks being convex hull, Delaunay triangulation and TSP over planar point sets. And it constrains membership, not contiguity.

Granularity is the contrast that holds across all three rows. Ptr-Net emits index sequences and permits arbitrary permutations, its flagship task being TSP. Miao & Blunsom's ASC makes the point vividly: an extractive compression is a deletion subsequence, drawn from the source at every token yet nowhere a contiguous span of it. CopyNet's contiguity is an explicitly learned tendency, with the design intended to facilitate location-based addressing and to let the model figure out the details from training data. And See et al. measure their model copying whole article sentences "35% of the time," composing the remainder by stitching fragments together. Copying individual source tokens is not reproducing a contiguous verbatim span, and it is the latter that §2.1 constrains.

### 3.4 Direct prior art

The search the plan demanded returns hits.

GopherCite (Menick et al., DeepMind, arXiv:2203.11147) is the mechanism. Appendix J, *Constrained sampling details*, describes masking out logits in the model's output layer, online during sampling, for tokens that "do not occur as a contiguous subsequence within the documents in the model's context."

The constraint set is the per-request context documents, and the quote-mode state always admits the token that ends the quote alongside those that continue it. That is CopyGuard's guarantee, its per-request constraint set and its always-reachable exit, published in 2022. The residual differences are thin: the paper does not state the matcher's data structure or whether it matches characters or tokens, and its application is evidence quoting for QA attribution instead of schema-driven field extraction.

`guidance.substring()` is the same constraint as a general-purpose library primitive, and it is more thoroughly built than this prototype. Committed 2023-10-15 and reimplemented on a suffix automaton on 2023-11-07, its signature `substring(target_string, *, chunk="word"|"character", ...)` takes the source as a runtime argument and offers character-level granularity as an option. Its unit tests confirm that a target sharing no substring yields the empty string, making abstention the built-in failure mode, as in §2.4. It was ported into llguidance in v0.6.16 (2025-02-06) as a documented grammar primitive, `%regex { "substring_chunks": lst }`, matching `lst[n:m].join("")` for some `n <= m <= len(lst)`, which is the formal statement of §2.1's guarantee, with `substring_chars` for character granularity. llguidance is a production structured-output backend in both vLLM and SGLang.

The application is demonstrated as well. Guidance's own RAG notebook contains a function named `extract_quotes` that maps retrieved snippets to `substring()` constraints so the model picks which snippet to quote and then a substring of that snippet: per-request substring-constrained verbatim quoting, in the vendor's tutorial.

Attribute First, then Generate (Slobodkin et al., ACL 2024, arXiv:2403.17104) applies a logits processor so that the model "is restricted from generating n-grams absent from the source documents," in its content-selection and sentence-planning stages; final sentence generation is deliberately left unconstrained. One genuine mechanical distinction is available here: an n-gram filter is an approximation that does not guarantee contiguity, whereas the offset-set formulation of §2.1 is exact. That distinction holds against this paper but not against llguidance, whose suffix automaton is exact.

Near misses, cited for lineage and not as prior art:

- GENRE (De Cao et al., ICLR 2021, arXiv:2010.00904) established trie-constrained decoding, but over BPE tokens and, in its main setting, a static entity catalogue. Its end-to-end entity-linking variant does constrain against the per-request input and computes the trie dynamically, but forces in-order transduction of the whole input instead of free selection of an arbitrary span.
- CoG / Copy Is All You Need (Lan et al., ICLR 2023, arXiv:2307.06962) is architectural, retrieval over an indexed phrase collection replacing the vocabulary softmax, and operates over a corpus rather than a per-request document.
- Schmidt & Cimiano (Frontiers in AI, 2025, DOI 10.3389/frai.2024.1406857) apply grammar-constrained decoding to clinical-trial extraction and state exactly this report's desideratum, that the elements of the slots should actually come from the original text, but pursue it through pointer generators and training instead of through the constraint. The motivation is named in the literature; the mechanism is not connected to it.
- Lexically-constrained decoding (Hokamp & Liu, ACL 2017; Post & Vilar, NAACL 2018) is the dual polarity: it forces supplied phrases into an otherwise unrestricted output, where this method restricts the entire output and forces nothing.
- HuggingFace `transformers`' `PrefixConstrainedLogitsProcessor`, contributed by GENRE's author, is the standard substrate on which this constraint would be implemented outside MLX.

Searched and not found: a substring-of-a-given-string primitive in Outlines, XGrammar or LMQL. The curated *Awesome-LLM-Constrained-Decoding* survey list contains no copy/verbatim/extractive category at all, its taxonomy covering format, syntax and logic constraints. That is weak evidence that the category is under-named even though the mechanism is well known.

### 3.5 Position

The novelty claim is retracted at two of three levels.

1. Not the mechanism. §2.2's trie is a character-level rediscovery of llguidance's byte-level `TokTrie`, and byte-level is the better choice (§2.2).
2. Not the constraint. "Contiguous substring of a per-request source document, with the exit token always reachable" is GopherCite Appendix J and `guidance.substring()`.
3. Not even, entirely, the application. Guidance's `extract_quotes` notebook already demonstrates per-request substring-constrained quoting over retrieved snippets, and GopherCite evaluates the same idea for QA attribution. What is not claimed is the narrower framing: the constraint applied per-field under an extraction schema, with abstention treated as a first-class design element for absent fields (§2.4) instead of as an incidental empty-match behaviour.
4. What genuinely remains is the evaluation, conditional on §3.6: Li et al. (2023) could not be read in full, and if its constraint is a contiguous passage span it pre-empts the extraction framing too. Subject to that, no published evaluation of substring-constrained decoding as a faithfulness intervention for structured extraction was found. GopherCite measures quoting for QA attribution. The library primitives ship as utilities without evaluation at scale. Attribute First constrains only intermediate stages, and approximately. Schmidt & Cimiano state the desideratum for clinical-trial extraction while addressing it by training. The open questions of §6, whether the constraint helps or hurts end-to-end field accuracy and whether its value is inversely related to model size (Q1, Q2), were unanswered in the literature. §4.3, §4.5 and §4.6 answer them here.

That is the contribution this report makes, and §4 is where it lives. What §4 delivers is narrower than what §6 originally hoped for: the accuracy benefit is confined to sub-1B models and to material that is hard to copy, it does not replicate on receipts, and the abstention result turns out to be substantially an artifact of a weak baseline prompt (§4.3, Q3a). What survives across all three corpora is the guarantee itself and the fact that the constraint has never once broken a correct answer in twelve model-corpus cells. The mechanism remains someone else's; a reviewer familiar with Guidance would find `_substring.py` in minutes, and this report says so before they do.

### 3.6 Unverified

Recorded instead of asserted, in keeping with the standard this section was held to:

- Li et al., *Mathematics* 11(7):1624, 2023 (DOI 10.3390/math11071624), on extractive QA with constrained decoding. Metadata confirmed, but the publisher returned 403 on every full-text route and the abstract does not mention constrained decoding despite the title. If its constraint is contiguous-span-of-passage, it is a fourth direct hit and the earliest for the extraction framing specifically. Highest-priority open item.
- GopherCite's matcher internals. Appendix J states the masking rule but not the data structure or matching granularity. Any claim that CopyGuard's character trie differs structurally from GopherCite's implementation is unsupportable in either direction on current evidence.
- Hokamp & Liu (P17-1141) and Post & Vilar (N18-1119) are cited from Anthology listings and secondary corroboration; the primary PDFs were not retrieved.
- WebIE (Whitehouse et al., ACL 2023, arXiv:2305.14293): venue and authorship verified, constrained-decoding details not read from full text. Secondary sources suggest a GENRE-style trie over a fixed catalogue, which would place it above rather than among the direct hits.
- Absence claims for Outlines, XGrammar and LMQL are "searched and not found", established from documentation and search and not from exhaustive source inspection. TensorRT-LLM was not examined.
- Whether llguidance's substring syntax is reachable through vLLM's or SGLang's public structured-output API was not confirmed end-to-end. Both were verified to carry llguidance as a backend, but no request was executed.
- SEMQA (Schuster et al., 2023), surfaced via Attribute First's related work and described there as a semi-extractive dataset with verbatim copied spans, was not independently verified.
- Cheng & Lapata (2016) and Ling et al. (2016), both named in the copy-mechanism literature as pointer/softmax hybrids, were not retrieved.
- When quoting Gulcehre et al., cite the `d_t` sigmoid-scalar sentences and not the `z_t` "binary variable" phrasing. The latter describes the latent variable being modelled, not the inference-time computation, and reads as a hard switch when it is not.

## 4. Evaluation

Four things are evaluated. §4.1 and §4.2 cover correctness of the incremental constraint logic and its cost and selectivity against a production-scale vocabulary; both are measured without model weights, because those properties belong to the tokenizer vocabulary and the source text and not to the network. §4.3 measures end-to-end field accuracy on a synthetic corpus across four model sizes. §4.5 and §4.6 replicate that on two human-annotated corpora, CORD and XFUND.

Setup for §4.1 and §4.2. Full Qwen2.5 vocabulary (151,643 decodable token ids). Five semi-structured documents in English, German and Polish, chosen to include diacritics, mixed numeric conventions, and the record-like shape the method targets. Randomised decode walks, seed 0. The numbers below are the executed outputs committed in `notebooks/02_at_scale.ipynb`: 40 walks of 1–8 steps for the correctness check, 150 walks of 1–10 steps for selectivity and latency. `python benchmarks/bench_constraint.py` runs the same checks with 150 walks for both and prints to stdout; no log of such a run is committed, and the figures this section gave earlier (658 steps, 154 and 2.1 tokens, 0.005 / 0.028 ms, 109 ms) had no file behind them (§8).

### 4.1 Correctness (differential testing)

`CopySpan` maintains its candidate offset set incrementally, which is where subtle bugs live. It is checked at every decode step against a deliberately naive reference implementation that keeps no state: it rescans the source for all occurrences of the emitted text, then tests all 151k tokens by direct string comparison. The reference is far too slow to ship, which is exactly why it is trustworthy as an oracle.

Additionally, every accepted token is checked against the core invariant, that the emitted text remains a substring of the source.

| | |
| --- | --- |
| Decode steps checked | 171 |
| Random walks | 40 |
| Divergences from reference | 0 |
| Invariant violations (text escaped source) | 0 |

What this test does not cover. Both implementations consume the same decoded-vocabulary map, so the test validates the incremental offset logic, where the subtle bugs live, but not the vocabulary mapping itself. A token whose decoded string misrepresents what the model actually emits is invisible here, because the reference inherits the identical misrepresentation (§2.2, §5).

### 4.2 Selectivity and cost

Selectivity is the measurement that carries the research claim. A constraint that admitted a large fraction of the vocabulary would bind only nominally, and the guarantee would be weak in practice.

| Metric | Value | As % of vocabulary |
| --- | --- | --- |
| Allowed tokens, span start (may begin anywhere) | 145.6 | 0.096% |
| Allowed tokens, span anchored (steps 1+) | 2.2 mean, 1 median, 36 max | 0.001% |
| `allowed()` latency | 0.0046 ms mean, 0.0244 ms p95 | |
| Trie build (one-off, amortised over all requests) | 98 ms | |

Once a span is anchored, roughly two tokens in the entire 151k vocabulary remain legal. The constraint is not a soft preference. It collapses the decision space almost completely, and what remains is precisely the set of genuine continuations of the source.

Masking costs around 5µs per step against a forward pass measured in milliseconds, three orders of magnitude smaller, i.e. free in any practical sense. The one-off trie build is amortised across every request for that model.

### 4.3 End-to-end extraction accuracy

Setup. 30 model-authored semi-structured documents (10 English, 10 German, 10 Polish; `benchmarks/fixtures/extraction_gold.json`, whose provenance block says so and warns that model-authored text extracted from by a model can flatter results) across invoices, contracts, clinical notes, lab reports, shipping manifests, banking and HR records; 177 field extractions, of which 147 have a gold span and 30 are deliberately absent so that abstention is measurable. 69 present fields carry explicit distractors, spans that genuinely occur in the document but are the wrong answer for that field (two NIP numbers, a credit note and the invoice it references, a sender and a recipient), so that misselection is separable from invention and not scored as success. Every gold span was verified reachable under the constraint before running, so no failure below is the constraint being unable to express the right answer.

Three arms, identical greedy decoding (temp 0), differing only in the intervention. Arms 2 and 3 share a prompt, so `naive→prompted` isolates what prompting buys and `prompted→constrained` isolates what the constraint buys on top of prompting. Model: Qwen2.5-0.5B-Instruct. Reproduce with `python benchmarks/bench_extraction.py`.

Present fields (n = 147).

| Arm | Exact | Misselected | Hallucinated |
| --- | --- | --- | --- |
| naive | 40.1% | 26.5% | 33.3% |
| prompted | 50.3% | 25.2% | 24.5% |
| constrained | 55.8% | 44.2% | 0.0% |

Absent fields (n = 30), where the correct answer is an empty span.

| Arm | Correct abstention | Spurious, grounded | Spurious, invented |
| --- | --- | --- | --- |
| naive | 0.0% | 46.7% | 53.3% |
| prompted | 0.0% | 53.3% | 46.7% |
| constrained | 0.0% | 100.0% | 0.0% |

At this size the constraint dominates prompting. The arms are paired on identical trials, so the comparison is McNemar's test on discordant pairs: `prompted→constrained` fixes 8 and breaks 0 (p = 0.0078); `naive→constrained` fixes 24 and breaks 1 (p < 0.0001). Constraining never converted a correct answer into a wrong one. The size ladder below withdraws the first half of that claim and leaves the second standing.

But it converts far more errors than it fixes. The full transition, prompted to constrained:

| From | To | n |
| --- | --- | --- |
| exact | exact | 74 |
| misselected | misselected | 37 |
| hallucinated | misselected | 28 |
| hallucinated | exact | 8 |

Of 36 hallucinations under prompting, 8 became correct and 28 became grounded-but-wrong. This is §2.4's prediction, now measured and not merely argued: the constraint does not remove those errors, it relocates them into a class that passes verbatim validation. The same effect is starker on absent fields, where every spurious answer became a real span of the document. Before the constraint, roughly half were inventions that a downstream substring check would have caught; after it, none are.

The benefit tracks task difficulty. Exact match by language, which here is a proxy for how hard the copy is (Polish carries the most diacritics and the longest multi-word entities):

| | naive | prompted | constrained | Δ over prompted |
| --- | --- | --- | --- | --- |
| English | 65.2% | 67.4% | 69.6% | +2.2 |
| German | 38.8% | 59.2% | 61.2% | +2.0 |
| Polish | 19.2% | 26.9% | 38.5% | +11.6 |

The constraint helps most exactly where the model is weakest. That is the shape of the §6 Q2 hypothesis, value inversely proportional to model reliability, observed along the difficulty axis. The size axis is measured directly below.

The size ladder (Q2). The same 177 trials across Qwen2.5 at 0.5B, 1.5B, 3B and 7B, all MLX-native bf16 so precision is uniform and quantisation cannot be confounded with size.

| Model | naive | prompted | constrained | Δ over prompted | McNemar (fixes / breaks) |
| --- | --- | --- | --- | --- | --- |
| 0.5B | 40.1% | 50.3% | 55.8% | +5.4 | 8 / 0, p = 0.0078 |
| 1.5B | 78.9% | 78.2% | 78.2% | 0.0 | 0 / 0 |
| 3B | 76.9% | 81.6% | 81.6% | 0.0 | 0 / 0 |
| 7B | 80.3% | 91.2% | 91.2% | 0.0 | 0 / 0 |

The benefit does not decay with scale. It falls off a cliff. At 1.5B and above there is not a single discordant pair in 147 trials: the constrained arm reproduces the prompted arm's exact-match outcome on every trial. The constraint is still active, since it removes hallucinations at every size (below), but it no longer changes any answer the model would otherwise have got right or wrong.

The mechanism is visible in what happens to the hallucinations it removes:

| Model | hallucinated → exact | hallucinated → misselected |
| --- | --- | --- |
| 0.5B | 8 | 28 |
| 1.5B | 0 | 2 |
| 3B | 0 | 8 |
| 7B | 0 | 2 |

Only at 0.5B does constraining ever rescue an answer. From 1.5B up, every hallucination it eliminates becomes a misselection instead, and the constraint's remaining effect on accuracy is to convert errors a downstream substring check would have caught into errors it cannot.

Abstention reverses at 7B (Q3). The absent-field results do not follow the same pattern, and this is the most surprising finding in the study:

| Model | arm | Correct abstention | Spurious, grounded | Spurious, invented |
| --- | --- | --- | --- | --- |
| 0.5B | prompted | 0.0% | 53.3% | 46.7% |
| 0.5B | constrained | 0.0% | 100.0% | 0.0% |
| 3B | prompted | 0.0% | 43.3% | 56.7% |
| 3B | constrained | 0.0% | 100.0% | 0.0% |
| 7B | prompted | 0.0% | 6.7% | 93.3% |
| 7B | constrained | 36.7% | 63.3% | 0.0% |

Two things happen as models grow. Unconstrained, they get worse at absent fields and not better: invention rises from 46.7% at 0.5B to 93.3% at 7B, and the verbatim prompt does nothing about it (93.3% in both arms). A larger model is more confident about supplying an answer like `N/A` or `not specified` that is nowhere in the document. The file says what those outputs are: at 7B all 28 invented outputs, in the naive and the prompted arm alike, are the literal word `nothing`. Fabricated values, an invented number, name or address, occur on 11, 5, 3 and 0 of the 30 absent fields under prompting at 0.5B, 1.5B, 3B and 7B. The rise from 46.7% to 93.3% is a rise in placeholder words; fabrication falls with size (`python benchmarks/analyze_lenient.py`, block [2]).

And under constraint, 7B is the first model that abstains: 0% to 36.7%. The plausible mechanism is that the model wants to emit a "not present" phrase, the constraint masks every such phrase out because none of them occur in the source, and the only remaining way to express "nothing here" is the stop token, which §2.4 deliberately leaves reachable. The constraint does not teach abstention. It removes the fluent alternatives to it.

Q3a, the control, which refutes the obvious reading of that result. The comparison above is only evidence for the constraint if a competent abstention prompt also fails. It does not. A fourth arm, unconstrained, with a hardened instruction that names the placeholder strings models actually reach for (`N/A`, `none`, `not specified`, `unknown`, `-`, `not found`) and states the empty output as a positive instruction instead of a conditional:

| 7B, arm | Correct abstention | Spurious, invented | Exact match (present fields) |
| --- | --- | --- | --- |
| prompted | 0.0% | 93.3% | 91.2% |
| abstain-tuned | 60.0% | 23.3% | 87.8% |
| constrained | 36.7% | 0.0% | 91.2% |
| constrained-tuned | 80.0% | 0.0% | 88.4% |

The prompt beats the constraint on abstention, 60.0% against 36.7%. The earlier framing of this section, that the constraint buys the one thing prompting fails at, was wrong, and it was wrong because it was measured against a weak instruction instead of against prompting.

Neither component dominates:

- Only the constraint reaches 0% invention, and it does so at no cost to present-field accuracy (91.2%, identical to the prompted arm).
- The tuned prompt abstains more often but still answers 23.3% of absent fields with something that is not in the document: 7 of 30, of which six are the placeholder `---` and one a sentence saying the field is absent. None is a fabricated value. And it costs 3.4 points of present-field accuracy (91.2% to 87.8%), because an instruction forceful enough to buy abstention also makes the model withhold values that are genuinely there.

Q3b, the two compose, and more than additively. Applying both (`constrained-tuned`: the hardened prompt and the mask) reaches 80.0% correct abstention at 0% invention, above either component alone, 60.0% and 36.7%. The plausible mechanism is reinforcement and not addition: the prompt pushes the model toward silence, the mask removes every `N/A`-style phrase it would otherwise settle for, and the stop token is what remains reachable.

The accuracy cost is almost entirely the prompt's and not the mask's: 87.8% for the prompt alone against 88.4% combined, versus 91.2% for the plain prompt. Adding the constraint on top of the tuned prompt costs nothing and closes the invention gap the prompt leaves open.

Assessment. At 0.5B the constraint buys exact-match accuracy. From 1.5B up it buys none, and on its own it is not the best route to abstention either. What it uniquely provides is the elimination of invention instead of its reduction, and combined with an abstention prompt, that guarantee comes with the highest abstention rate measured here, for about 2.8 points of present-field accuracy. Whether that trade is worth taking still depends on whether a fabricated value is detectable downstream, which is the same unresolved question §5 raises about misselection.

### 4.4 The binding was broken, and only a live model could show it

The first live run failed the guarantee outright: the constrained arm produced non-verbatim output. The constraint logic was not at fault. `mlx_lm` passes a logits processor `[last prompt token] + generated-so-far`, not the full prompt, while `CopyGuard` computed its replay offset from `len(prompt)`. The condition `tokens.size > _seen` was therefore never true, the span never advanced, and every step returned the empty-span allowed set. The guarantee silently degraded from "the output is a contiguous substring" to "the output is a concatenation of substrings", producing outputs such as `$17,020.00, $1,404.15, $18,442.05`, in which every piece occurs in the document and the whole does not.

This is worth recording because of what did not catch it. The differential test of §4.1 exercises `CopySpan` and never touches the binding. The eight decoder unit tests fed the processor `[prompt…, generated…]`, the same wrong contract the implementation assumed, so they were self-consistent with the bug and passed. A guarantee that holds in the method can be lost in the fifty lines that connect it to a decoder, and neither a correctness proof over the algorithm nor unit tests written from the implementation's own assumptions will reveal it. `CopyGuard` now measures its baseline from the first call instead of trusting a caller-supplied prompt length, and the regression test asserts the property that actually failed: once a span is anchored, a token that begins a substring elsewhere in the document must be masked.

### 4.5 Replication on a human-annotated corpus

Everything above rests on a corpus authored for this benchmark. The replication uses CORD (`naver-clova-ix/cord-v2`): 50 human-annotated receipts, 239 field extractions, 189 present and 50 absent. Gold values come from CORD's own `gt_parse`; they were kept only where they occur literally in the rendered OCR text. `build_cord_fixture.py` counts every annotation that fails that check under `non_verbatim` in the fixture's provenance block; the committed fixture records none, and three receipts were skipped for having fewer than two present fields or no absent one (`counts: {"too_few_fields": 3}`). The run log is not committed, so the number of annotations checked is not recoverable from the repository. Absent fields are genuine, the receipt carries no such line, and distractors are other price lines from the same receipt.

Exact match, present fields.

| Model | naive | prompted | constrained | McNemar (fixes / breaks) |
| --- | --- | --- | --- | --- |
| 0.5B | 57.7% | 51.9% | 51.9% | 0 / 0 |
| 1.5B | 66.1% | 65.6% | 65.6% | 0 / 0 |
| 3B | 58.2% | 71.4% | 72.5% | 2 / 0, p = 0.50 |
| 7B | 60.3% | 75.7% | 75.7% | 0 / 0 |

The §4.3 accuracy finding does not replicate. The one statistically significant result in this study, +5.4 points at 0.5B, 8 fixes and 0 breaks, p = 0.0078, becomes zero discordant pairs. The constraint changes no answer at any size on CORD, and the single non-zero cell (3B, 2 fixes) is not significant.

The reason is visible in the error composition: under prompting, models barely invent on receipts. Across 189 present trials the constraint removes 2, 1, 3 and 8 hallucinations at the four sizes; at 3B two of the three become exact (the two fixes above), at 7B six become misselections and two abstentions, and every other one becomes a misselection. There is almost nothing for it to eliminate. The errors that dominate are misselections, the wrong one of a dozen prices, which the mask does not address.

Abstention, 7B. Only the three core arms were run on CORD: `results_cord.json` holds no `abstain-tuned` or `constrained-tuned` records, so Q3a and Q3b are untested on receipts. An earlier version of this table carried rows for both tuned arms with no file behind them (§8).

| Arm | Correct abstention | Spurious, invented | Exact match |
| --- | --- | --- | --- |
| prompted | 0.0% | 24.0% | 75.7% |
| constrained | 2.0% | 0.0% | 75.7% |

The constraint's abstention collapses: 36.7% on the synthetic corpus becomes 2.0%, one trial in 50. Under prompting 12 of the 50 absent fields get an output that is not in the receipt; 11 of them are the word `nothing` and one is a fabricated price.

What does replicate. The structural guarantee holds on every model in the masked arm: zero hallucinations, zero invented values, on both corpora. Whether the combined arm's accuracy cost carries over cannot be said, because that arm was not run here.

What this most likely means, stated as a hypothesis and not a conclusion. The synthetic corpus is Polish and German with diacritics and long multi-word entities; its 0.5B gain was +11.6 points on Polish against +2.2 on English. CORD is short English receipts (140 characters mean) whose fields are mostly numeric. The plausible reading is that the constraint helps where copying is hard (diacritics, long entities, non-Latin-1 scripts) and has nothing to contribute on short numeric fields, where models already copy reliably.

This explanation was formed after seeing the CORD result, not before. It fits both corpora, but a post-hoc account that fits is weak evidence, so it was tested against a corpus chosen in advance.

### 4.6 Testing the difficulty hypothesis on German forms

XFUND (`FrancophonIA/XFUND`, German split): 45 human-annotated forms, 265 extractions, 220 present and 45 absent, 27 present fields carrying umlauts. The field name is the annotated question, the gold value its linked answer. The corpus was picked because it keeps CORD's task shape, extract a named field, while changing the material to what §4.5 predicted would matter: diacritics, long multi-word values, German.

| Model | naive | prompted | constrained | Δ | McNemar (fixes / breaks) |
| --- | --- | --- | --- | --- | --- |
| 0.5B | 21.4% | 20.9% | 24.1% | +3.2 | 7 / 0, p = 0.0156 |
| 1.5B | 38.6% | 38.2% | 39.1% | +0.9 | 2 / 0, p = 0.50 |
| 3B | 38.6% | 32.3% | 32.7% | +0.5 | 1 / 0, p = 1.00 |
| 7B | 47.7% | 48.2% | 50.0% | +1.8 | 4 / 0, p = 0.125 |

The effect returns. At 0.5B the constraint fixes 7 answers and breaks none, significant at p = 0.0156, on human-annotated data selected before the result was seen. The hypothesis of §4.5 was predictive and not merely compatible, which is the distinction that matters for a post-hoc account.

And it is positive at every rung here, unlike CORD: fixes of 7, 2, 1 and 4 against zero breaks throughout. Only 0.5B reaches significance, but no size shows the flat nothing CORD produced.

Never breaks, now across twelve cells. Three corpora times four sizes: the constrained arm has never once turned a correct answer wrong. That is the most robust empirical regularity in this study, and it is worth more than any of the accuracy deltas, which move with the corpus.

It is a property of the strict scorer. Every table above counts an answer correct only when the output equals the gold string. `bench_extraction.py` also records a lenient flag, `contains_gold`, true when the gold string occurs anywhere in the output, which is how a reader would score a model that quotes the whole line. Under that scorer the prompted-to-constrained effect reverses on XFUND at 0.5B to 3B:

| Model | strict fixes / breaks | contains-gold fixes / breaks | contains-gold rate, prompted → constrained |
| --- | --- | --- | --- |
| 0.5B | 7 / 0 | 5 / 11 | 39.5% → 36.8% |
| 1.5B | 2 / 0 | 3 / 6 | 50.9% → 49.5% |
| 3B | 1 / 0 | 2 / 8 | 40.9% → 38.2% |
| 7B | 4 / 0 | 4 / 0 | 52.3% → 54.1% |

The mechanism is the one §5 describes: an unconstrained model that copies a run of neighbouring lines still contains the gold value somewhere in its output; the constraint forces a single span and, on these forms, often the wrong one. On CORD the lenient scorer agrees with the strict one (0/0, 0/0, 2/0, 1/0), and on the synthetic corpus it shows one break at 3B (2/1). `python benchmarks/analyze_lenient.py` prints all of it. "Never breaks a field" therefore means: never under exact match. A pipeline that accepts an output because it contains the right value will see the constraint break fields.

But misselection dominates hard material far more than easy. At 0.5B the constraint removes 86 hallucinations; 7 become correct and 79 become misselections. Under prompting, misselection runs 49–76% of present fields on XFUND against 23–48% on CORD. The harder the copy, the more the constraint has to remove, and the more of what it removes lands in the class a downstream substring check cannot catch.

Three cautions. Absolute accuracy is low (21–50% against CORD's 52–76%), so +3.2 points sits on a weak base. The contrast is not single-variable: XFUND differs from CORD in language, document length (1349 characters against 140) and field type at once, so this shows the effect returns on hard material without isolating which property causes it; separating them needs FUNSD, English forms of comparable length. And at 3B prompting hurts (38.6% to 32.3%), which no other corpus showed and for which no explanation is offered here.

### 4.7 What is still not evaluated

Three corpora and one model family. Replication, listed in the first draft of this section as the single most important gap, has been done: CORD (§4.5) and XFUND (§4.6) are human-annotated and were not authored here. What remains open:

- One model family. The ladder is Qwen2.5 throughout, on all three corpora. Whether the 0.5B to 1.5B cliff and the 7B abstention reversal are properties of scale or of this family's training is unresolved; a second family (Llama, Gemma, Phi) would separate them. This is now the largest gap.
- The difficulty hypothesis is not isolated. §4.6 shows the effect returns on XFUND, but XFUND differs from CORD in language, document length and field type at once. FUNSD, English forms of comparable length, would separate language from format.
- Underpowered for small effects on absent fields. The abstention results rest on 30 absent trials on the synthetic corpus and 50 on CORD, where only the three core arms were run (§4.5). The 0/0 discordant-pair results on present fields at 1.5B and up are genuinely zero and not merely non-significant, so those are strong. The abstention numbers are not.
- One prompt per arm, apart from the hardened abstention instruction of Q3a. No sensitivity analysis over instruction phrasing, which is what turned the original Q3 reading into an artifact once a second prompt was tried.
- No clinical or legal corpus. Both are named in §1 as the motivating domains and neither is measured.

## 5. Limitations

Substring, not span-identity, and this is now the dominant error mode. The guarantee is that the output occurs somewhere in the source. It does not guarantee the model copied the contextually correct occurrence. A document naming two people permits either name; a document with several dates permits any of them. The constraint eliminates invention, not misselection.

§4.3 measures the cost of that gap at 0.5B on the synthetic corpus. Under the constraint, misselection rises from 25.2% to 44.2% of present fields, because 28 of 36 hallucinations are converted into grounded-but-wrong spans instead of corrected. On XFUND at the same size the ratio is worse: 79 of 86 (§4.6). On absent fields every spurious answer becomes a real span of the document. The practical consequence is sharper than the theoretical statement: before the constraint, a downstream substring check against the source would catch roughly half of the spurious answers; after it, that check catches none, because passing it is precisely what the constraint guarantees. The constraint removes the errors a verifier could have caught and leaves the ones it cannot. Anything deployed on this basis needs a span-identity signal (§6, Q5) and not just verbatimness.

No normalisation. Fields that legitimately require reformatting (dates to ISO 8601, currency strings to decimals, name reordering) are by construction impossible under a verbatim constraint. These must be handled as a separate post-processing stage over the extracted verbatim span. The method therefore applies to extraction and not to transformation.

Single field per span. Structured multi-field output (a JSON record with several verbatim fields) requires composing this constraint with a schema/grammar constraint, so that the decoder is simultaneously restricted to well-formed JSON and to verbatim field values. This composition is not implemented here, and its interaction is non-trivial: the two constraint sets must intersect, and an empty intersection would stall the decoder. llguidance already addresses this by construction, since its substring primitive is a `%regex` term usable inside a Lark grammar (§3.4), so "well-formed JSON whose field values are substrings of the source" is expressible there today. This is a gap in the prototype and not an open problem in the field.

Byte-fragment tokens are unreachable. Tokens holding a fragment of a multi-byte UTF-8 character decode to U+FFFD in isolation (§2.2) and are therefore permanently masked, since that character never appears in a source document. The verbatim guarantee is unaffected: this removes legal routes, it does not admit illegal ones, so it is a completeness gap and not a soundness one. It is inert for Latin-script text on Qwen2.5, where precomposed tokens exist for the relevant characters. It could bind for scripts that lean harder on byte fallback (CJK, emoji, rare Unicode), where the only route to a character may be a multi-token byte sequence, and there a span could dead-end on text that genuinely occurs in the source. Quantifying this across tokenizers and scripts is open work, and note that the §4.1 differential test cannot detect it by construction.

Adversarial and degenerate sources. A source containing near-arbitrary character sequences (base64 blobs, long digit strings) weakens the constraint, because a large fraction of plausible strings genuinely are substrings. Selectivity is a function of source entropy; the 0.001% figure holds for natural documents, not universally.

Batched decoding. The MLX binding assumes the 1-D token array `mlx_lm.generate_step` passes to logits processors. Batched decoding would require revisiting the token-replay logic, which currently indexes a single sequence.

## 6. Research directions

The prototype establishes feasibility, and §3 establishes that feasibility was never in doubt, since the mechanism is known and shipped. What §3 could not find is any published evaluation of this constraint as a faithfulness intervention for structured extraction. The questions below are therefore empirical. Q1, Q2, Q3, Q3a, Q3b and Q6 are answered by §4 and are stated here with the answer and its scope. Q4 and Q5 remain open.

Q1. Does constraint help or hurt accuracy? Answered on the synthetic corpus; not replicated on CORD (§4.5). On receipts the constraint changes no answer at any size, so the finding below is corpus-specific and should not be read as a property of the method. It never hurts: across all four model sizes the constrained arm broke zero answers the prompted arm got right. But it only helps at the smallest size (+5.4 points, 8 fixes / 0 breaks, p = 0.0078). From 1.5B up there is not one discordant pair in 147 trials. The original worry, that constraining might force a confused model into a confidently wrong real substring, is confirmed as the dominant effect: of 36 hallucinations at 0.5B, 8 were rescued and 28 relocated, and at every larger size the rescue count is zero and every removed hallucination becomes a misselection.

Q2. How does the benefit scale with model size? Answered on the synthetic corpus; the cliff's high end vanishes on CORD (§4.5), where there is no benefit at any size including 0.5B. The hypothesis said "asymptotically less valuable as models grow reliable", i.e. a decay. The measurement says a cliff: +5.4 points at 0.5B, then exactly 0.0 at 1.5B, 3B and 7B alike. The practical reading of §6 as originally written, that this makes small local models viable for high-stakes extraction, survives only in a narrow form: it applies to sub-1B models, and only for accuracy. Anything from 1.5B up gets no accuracy benefit whatsoever.

Q3. Does the constraint improve or degrade abstention? Answered on the synthetic corpus; the magnitude does not survive replication (§4.5), where 36.7% becomes 2.0%. At 0.5B, 1.5B and 3B correct abstention is 0% in every arm: the always-reachable stop token is never taken, and the constraint merely converts invented spurious answers into grounded ones. That was the basis for the earlier reading of §2.4 as sound but inert, and it was wrong at scale.

At 7B, constraining takes abstention from 0% to 36.7%. Unconstrained, larger models are worse on absent fields and not better: invention climbs to 93.3%, and the verbatim prompt does not move it at all. The constraint appears to work by elimination, masking out every "not present" phrase because none of them occur in the source, leaving the stop token as the only expressible way to say nothing.

Q3a. Is that effect real, or an artifact of one weak prompt? Answered: substantially an artifact, and this refutes the obvious reading of Q3. (§4.5 then shows the whole abstention result is corpus-dependent.) A hardened abstention prompt, unconstrained, reaches 60.0% correct abstention against the constraint's 36.7%. Prompting can buy abstention; the instruction it was measured against simply was not trying.

The corrected claim is narrower and has no dominant option. Only the constraint reaches 0% invention, and uniquely it costs nothing on present fields (91.2%, identical to prompted). The tuned prompt abstains more but still answers 23.3% of absent fields with a placeholder (`---` on six of the seven; none is a fabricated value), and pays 3.4 points of present-field accuracy for it, since an instruction forceful enough to buy silence also silences answers that exist.

So the honest formulation is not "the constraint solves abstention". It is: the constraint is the only intervention that makes invention impossible instead of merely rarer, and it is free; every prompting route to comparable abstention trades accuracy for it and still leaves non-empty answers on absent fields on the table. Whether that trade is worth taking depends on whether a fabricated value is detectable downstream, which is the same unresolved question §5 raises about misselection.

Q3b. Do the two combine? Answered on the synthetic corpus only; the tuned arms were not run on CORD or XFUND (§4.5), so the composition is untested on human-annotated data. The hardened prompt plus the constraint reaches 80.0% correct abstention at 0% invention, above either component alone (60.0% prompt-only, 36.7% mask-only). The prediction that motivated the question, around 60% abstention at 0% invention, understated it. Abstention appears to be reinforced and not merely preserved: the prompt pushes toward silence, the mask removes the `N/A`-style phrases the model would otherwise settle for, and the stop token is what is left reachable.

The accuracy penalty resolved in the mask's favour. It costs 87.8% to 88.4%, i.e. nothing; the 2.8-point drop from the plain prompt's 91.2% is the abstention instruction's price, paid whether or not the constraint is applied.

On the synthetic corpus this looked like the deployable configuration, and §4.3 recommended it. §4.5 cannot confirm it: the combined arm was not run on CORD, and the constraint alone abstains there on 1 of 50 absent fields against 11 of 30 on the synthetic corpus. What is established is narrower: on the synthetic corpus the combination is never worse than its components and costs 2.8 points of present-field accuracy, and on every corpus the masked arms are the only configurations that make invention impossible. Whether the combination buys abstention off the synthetic corpus is unmeasured.

Q4. Composition with schema constraints. Extending to whole structured records requires intersecting verbatim and grammar constraints (§5). This is where the method becomes practically deployable, but it is no longer an open engineering problem: llguidance composes a substring primitive inside a Lark grammar today (§3.4). The useful version of Q4 is therefore empirical and not architectural, whether a decoder under both constraints simultaneously degrades and how often the intersection empties and stalls it, and the sensible path is to build on that stack instead of reimplementing it.

Q5. From substring to span-identity. Addressing the misselection limitation: constrain not merely to a substring but to a contextually licensed one, e.g. by conditioning on attention over source positions or by restricting candidate offsets using a retrieval or tagging prior.

Q6. Does the constraint help where copying is hard? Answered: yes, and the prediction held on a corpus chosen in advance (§4.6). German XFUND forms, with diacritics, long multi-word values and the same task shape as CORD, restore the effect CORD failed to reproduce: +3.2 points at 0.5B, 7 fixes and 0 breaks, p = 0.0156, with fixes at every rung instead of CORD's flat nothing. The account §4.5 offered after the fact turned out to be predictive, which is the only thing that redeems a post-hoc explanation.

What this does not establish is which property is responsible. XFUND differs from CORD in language, document length and field type simultaneously. FUNSD, English forms of comparable length, would separate language from format, and is the obvious next corpus.

It also sharpens the cost. On hard material the constraint has far more to remove and correspondingly more to relocate: at 0.5B it eliminates 86 hallucinations, of which 7 become correct and 79 become misselections. The benefit and the damage both scale with difficulty, and the damage scales faster.

## 7. Reproducibility

```
pip install -e ".[dev,bench,mlx]"
python -m pytest                         # 36 tests, 39 pytest items; the 20 in test_decoder*.py skip without mlx / torch
python benchmarks/validate_fixture.py    # gold-span invariants (§4.3 corpus)
python benchmarks/bench_constraint.py    # re-runs §4.1 and §4.2 (150 walks); the committed run is notebooks/02_at_scale.ipynb
python benchmarks/bench_extraction.py    # regenerates §4.3 (downloads ~1GB of weights)
python benchmarks/analyze_extraction.py --results benchmarks/results_mlx.json   # tables of §4.3; _cord / _xfund_de for §4.5 / §4.6
python benchmarks/analyze_lenient.py     # contains-gold scoring, invention composition, hallucination removals
```

The §4.5 and §4.6 runs use the same extraction benchmark against CORD (`naver-clova-ix/cord-v2`) and the German split of XFUND (`FrancophonIA/XFUND`), both pulled from HuggingFace at run time.

Cached per-trial records, all greedy at temperature 0: `benchmarks/results_mlx.json` (§4.3, the MLX ladder, 0.5B–7B, the tuned arms at 7B only), `benchmarks/results_cord.json` (§4.5, three arms), `benchmarks/results_xfund_de.json` (§4.6, three arms), `benchmarks/results_hf_1.5b.json` (1.5B through the `transformers` binding, all five arms; a cross-backend check, not reported above). `tests/test_results.py` pins every number in §4.3, §4.5 and §4.6 to those files and checks that each masked output is a substring of its document. A file `results_extraction.json`, byte-identical to `results_hf_1.5b.json`, was removed on 2026-10-27.

The core constraint (`copyguard/constraint.py`) has zero dependencies and is pure Python over strings, so it ports to any inference stack exposing a logits hook. Only `copyguard/decoder.py` is MLX-specific, and §4.4 is the argument for testing that layer against real weights instead of trusting it.

§4.1 and §4.2 are produced under a fixed seed. §4.3 is greedy decoding at temperature 0, so it is deterministic given the same model revision; the gold corpus and its invariants are committed under `benchmarks/fixtures/`. Note that the constraint's guarantee is a property of the inference stack integration and not only of the method: the API-hosted models most teams reach for expose no logits hook at all, so this method presupposes local or self-hosted weights.

## 8. Corrections (2026-10-27)

Each entry: where, what the text said, what the committed files say, why. The results and ledgers themselves are unchanged apart from the re-encoding noted last.

- §4.1, §4.2, README: 658 decode steps over 150 walks; 154 / 2.1 tokens (median 2, max 23); 0.005 / 0.028 ms; 109 ms trie build. No file holds that run. Replaced with the executed outputs committed in `notebooks/02_at_scale.ipynb`: 171 steps over 40 walks; 145.6 / 2.2 tokens (median 1, max 36); 0.0046 / 0.0244 ms; 98 ms.
- §4.3: "invention rises from 46.7% to 93.3%" stood without composition. Added: at 7B all 28 invented outputs are the word `nothing`; fabricated values are 11, 5, 3, 0 of 30 at the four sizes.
- §4.3, §6 Q3a, README: "the tuned prompt still fabricates a value for 23.3% of absent fields". The 7 outputs are six `---` and one sentence; none is a fabricated value. Reworded.
- §4.5: "811 of 811 annotations passed that check". No file or script in the repository produces that count. Withdrawn; replaced with what the fixture's provenance block records.
- §4.5: "removes 2, 1, 1 and 6 hallucinations". `results_cord.json` gives 2, 1, 3 and 8.
- §4.5, §4.7, §6 Q3b: rows `abstain-tuned` 14.0% / 8.0% / 68.3% and `constrained-tuned` 16.0% / 0.0% / 73.0%, the "eight trials against seven" margin, and the "2.7 points on CORD" cost. `results_cord.json` holds no tuned arm for any model. Rows deleted, the comparisons withdrawn, the section now says the arms were not run.
- §4.6: "never breaks a field" is stated for the strict scorer only; the contains-gold table added shows breaks on XFUND (5/11, 3/6, 2/8, 4/0).
- §7, README: "19 tests". `tests/` held 28 (8 + 11 + 9); with `tests/test_results.py` it holds 36.
- README: "30 annotated documents" for the §4.3 corpus, whose fixture says model-authored. Reworded in README and §4.3.
- `benchmarks/results_mlx.json`: 339 outputs and 364 gold strings were stored as cp852 mojibake (`M├╝ller` for `Müller`). Re-saved as UTF-8 by decoding those strings; no outcome label changed, every gold string again equals the fixture value, and all 849 non-empty masked outputs are substrings of their document, as the guarantee requires. Before the repair 133 of them were not, as a reader checking the file would have found.
- `benchmarks/results_extraction.json` was byte-identical to `results_hf_1.5b.json` and referred to nowhere. Deleted.
