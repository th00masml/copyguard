# Licences of the data and models

The code in this repository is MIT (`LICENSE`). Not everything in the repository is code,
and not everything is MIT. Two of the three evaluation corpora are derived from third-party
datasets, and their licences travel with every file that contains their text.

Checked on 2026-11-19 against each dataset's origin repository and its HuggingFace card.

## Corpora

| Files | Derived from | Licence | Consequence |
| --- | --- | --- | --- |
| `benchmarks/fixtures/extraction_gold.json`, `benchmarks/results_mlx.json`, `benchmarks/results_hf_1.5b.json` | nothing; model-authored for this repository (the fixture's provenance block says so) | MIT, as the rest of the repository | none |
| `benchmarks/fixtures/extraction_cord.json`, `benchmarks/results_cord.json` | CORD v2 (`naver-clova-ix/cord-v2`), human-annotated Indonesian receipts | CC BY 4.0 | free reuse, including commercial, with attribution (below) |
| `benchmarks/fixtures/extraction_xfund_de.json`, `benchmarks/results_xfund_de.json`, any fixture `build_xfund_fixture.py` writes | XFUND (`github.com/doc-analysis/XFUND`, mirrored as `FrancophonIA/XFUND`), human-annotated forms | **CC BY-NC-SA 4.0** | **non-commercial use only, and derivatives must carry the same licence.** These files are not MIT. |

The results files are covered because each record stores the gold string and the model's
output, which for the masked arms is a substring of the source document by construction.

Where the licences come from:

- CORD: the README of `github.com/clovaai/cord` ("This work is licensed under a Creative
  Commons Attribution 4.0 International License") and the `license:cc-by-4.0` tag on the
  HuggingFace dataset card.
- XFUND: the README of `github.com/doc-analysis/XFUND` ("The content of this project itself
  is licensed under the Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA
  4.0)"). The HuggingFace mirror `FrancophonIA/XFUND` declares no licence of its own; the
  origin's licence governs.

The `provenance` block of the CORD and XFUND fixtures now carries a `license` entry, and the
fixture builders write it.

## Attribution

CORD. Seunghyun Park, Seung Shin, Bado Lee, Junyeop Lee, Jaeheung Surh, Minjoon Seo, Hwalsuk
Lee. *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing.* Document Intelligence
Workshop at NeurIPS, 2019.

XFUND. Yiheng Xu, Tengchao Lv, Lei Cui, Guoxin Wang, Yijuan Lu, Dinei Florencio, Cha Zhang,
Furu Wei. *XFUND: A Benchmark Dataset for Multilingual Visually Rich Form Understanding.*
Findings of the Association for Computational Linguistics: ACL 2022.

## Models

No weights are redistributed here. Their licences still bind anyone reproducing the runs,
and they are not uniform even within one model family.

| Model ids used or planned | Licence (HuggingFace card, 2026-11-19) |
| --- | --- |
| Qwen2.5 0.5B, 1.5B, 7B Instruct (`Qwen/…`, `mlx-community/…-bf16`) | Apache-2.0 |
| Qwen2.5 3B Instruct (`Qwen/…`, `mlx-community/…-bf16`) | Qwen Research License (`license: other`), research use |
| Llama 3.2 1B / 3B, Llama 3.1 8B Instruct (`mlx-community/…-bf16`) | Llama 3.2 / Llama 3.1 Community License |
| Gemma 3 1B it (`mlx-community/gemma-3-1b-it-bf16`) | Gemma Terms of Use |
| Phi-3.5 mini instruct (`mlx-community/Phi-3.5-mini-instruct-bf16`) | MIT |

The non-Qwen rows are the preregistered replication (`PREREGISTRATION.md`); none has been run.

The §4.7 baseline does not use a model. It uses llguidance (MIT) and a tokenizer trained
locally on the three fixtures, so its output inherits the corpora's licences above.
