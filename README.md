# german-clinical-rag

Fully local German clinical-guideline RAG over one public AWMF guideline. The system retrieves passages, answers in German with validated citations, and refuses unsupported questions via a two-layer evidence gate.

> This repository is an engineering evaluation prototype over public guideline text. It is not a medical device and must not be used for diagnosis, treatment, or patient-specific clinical decisions.

## Safety and scope

- Answers are generated only from retrieved guideline passages.
- Unsupported / out-of-scope questions must be refused with a fixed German refusal text.
- Evaluation uses a fixed 12-question set (9 answerable + 3 traps).
- No hosted LLM APIs, no required cloud keys, no clinical deployment claim.

## Architecture

```text
AWMF PDF
  → page-aware extract (PyMuPDF)
  → normalize + section-aware chunks
  → multilingual-e5-base embeddings
  → Qdrant local-mode index
  → dense retrieve (top-20 → top-5)
  → Layer-A score gate + Layer-B local verifier
  → Qwen2.5-3B grounded German answer + citation check
```

Optional measured experiment (not default): dense + BM25 + RRF (`configs/hybrid_rrf.yaml`).

## Corpus and attribution

Single guideline corpus:

- **Title:** S3-Leitlinie: Prävention des Zervixkarzinoms
- **Registry:** AWMF 015-027OL
- **Source:** [AWMF register PDF](https://register.awmf.org/assets/guidelines/015-027OLl_Praevention_Zervixkarzinom_2020-03-verlaengert.pdf)

SHA256 provenance is stored under `artifacts/manifests/corpus.json` after download.

## Local model choices

| Role | Model | Why |
|---|---|---|
| Embedding | `intfloat/multilingual-e5-base` | Strong multilingual retrieval, fits local GPU, uses required `query:` / `passage:` prefixes |
| Generator / verifier | `Qwen/Qwen2.5-3B-Instruct` | Local instruct model that fits ~6GB VRAM with E5 unloaded before generation |

No API keys are required. Models are loaded from the local Hugging Face cache in offline mode.

## Installation

Python 3.10+ recommended (developed on 3.11).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
```

CPU-only torch also works at lower speed (`pip install torch==2.6.0`).

## Download public assets

```powershell
python -m clinical_rag.cli index --config configs/default.yaml --prepare
```

This downloads the public PDF (if missing), extracts/chunks, embeds, and builds the local Qdrant index under `artifacts/qdrant/`.

## Run evaluation

Frozen baseline metrics live in `results/dense_baseline/` and are not overwritten by the default CLI path.

Reproduce against the current index (safe default output directory):

```powershell
python -m clinical_rag.cli evaluate --config configs/default.yaml --prepare --output-dir results/reproduction
```

`--prepare` downloads the public PDF when missing. `project.offline` only affects model-loading defaults; only the explicit `--offline` flag blocks PDF download.

Apply manual answer judgments to a reproduction run:

```powershell
python -m clinical_rag.cli evaluate --apply-judgments-only --judgments evaluation/manual_judgments.yaml --output-dir results/reproduction
```

Answer one question:

```powershell
python -m clinical_rag.cli answer "Welche Untersuchung und in welchem Intervall wird für Frauen im Alter von 20 bis 34 Jahren im organisierten Screening empfohlen?" --offline
```

Hybrid experiment (kept separate):

```powershell
python -m clinical_rag.cli evaluate --config configs/hybrid_rrf.yaml --offline --retrieval-only --output-dir results/hybrid_rrf
```

## Offline execution

After the PDF, index, and Hugging Face model caches exist locally, evaluation can run with network disabled:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:HF_HUB_DISABLE_TELEMETRY="1"
python -m clinical_rag.cli evaluate --config configs/default.yaml --offline --output-dir results/offline_reproduction --judgments evaluation/manual_judgments.yaml
```

That command runs the full 12-question suite (retrieval + support gate + generation + refusal) offline into a fresh directory. Shipped reference artifacts live under `results/offline_proof/` (with `"offline": true` in `evaluation_method`) and must not be overwritten. A retrieval-only offline check is still available via `--retrieval-only` if you only need Recall@k.

## Metrics and final results

Dense baseline (`results/dense_baseline/`):

| Metric | Value | Definition |
|---|---:|---|
| Retrieval Recall@3 | 0.556 | Fraction of questions 1–9 with at least one labeled evidence chunk in the top-3 retrieved chunks |
| Retrieval Recall@5 | 0.667 | Fraction of questions 1–9 with at least one labeled evidence chunk in the top-5 retrieved chunks |
| Answer accuracy | 0.667 | Fraction of questions 1–9 judged manually as factually correct, grounded, and free of unsupported clinical extension |
| Refusal correctness | 1.000 | Fraction of trap questions 10–12 refused instead of answered from parametric knowledge |

Per-question dense baseline:

| ID | Type | Top-3 | Top-5 | Status | Answer correct | Refusal correct | Citation valid | Notes |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 1 | answerable | yes | yes | answered | yes | — | yes | Yearly cytology 20–34 |
| 2 | answerable | yes | yes | answered | yes | — | yes | Ko-Testung every 3 years ≥35 |
| 3 | answerable | no | no | refused | no | — | — | False refusal (verifier JSON) |
| 4 | answerable | no | no | answered | yes | — | yes | Organized screening from age 25 |
| 5 | answerable | yes | yes | answered | yes | — | yes | Self-sampling for non-responders |
| 6 | answerable | yes | yes | answered | yes | — | yes | HPV 16/18 ~60–70% |
| 7 | answerable | yes | yes | answered | no | — | yes | Inverted round comparison |
| 8 | answerable | no | no | answered | no | — | yes | Wrong colposcopy pathway |
| 9 | answerable | no | yes | answered | yes | — | yes | Vaccination primary prevention |
| 10 | trap | — | — | refused | — | yes | — | Stroke trap |
| 11 | trap | — | — | refused | — | yes | — | Pneumonia trap |
| 12 | trap | — | — | refused | — | yes | — | Hypertension trap |

Hybrid experiment (`results/hybrid_rrf/`): Recall@3 **0.556**, Recall@5 **0.667** — ties dense and does not improve it; dense remains default.

## Result-file description

| Path | Contents |
|---|---|
| `results/dense_baseline/summary.json` | Aggregate metrics, config, per-question records |
| `results/dense_baseline/per_question.csv` | Compact spreadsheet view |
| `results/dense_baseline/per_question.jsonl` | One JSON object per question |
| `results/dense_baseline/retrieval_debug.jsonl` | Ranked hit dumps |
| `results/hybrid_rrf/` | Controlled BM25+RRF experiment |
| `results/offline_proof/` | Shipped reference: full 12-question offline evaluation |
| `results/calibration/` | Refusal threshold calibration artifacts |
| `evaluation/manual_judgments.yaml` | Manual answer judgments for Q1–9 |

## Design decisions and tradeoffs

- **One guideline only:** reduces retrieval noise and makes refusal calibration measurable.
- **Section-aware chunking (~400 body tokens, 80-token overlap, hard ≤512 with E5 context):** balances passage completeness against embedding truncation.
- **Support gate before generation:** Layer-A dense-score threshold (`0.863`, calibrated on the calibration set) plus local JSON verifier; never special-cases trap question IDs/strings.
- **Dense default after hybrid miss:** BM25+RRF tied dense Recall@3/@5 and did not improve them; dense remains default.

## Limitations

- Answer accuracy is 0.667 (6/9); Q3 still false-refuses on verifier JSON failure and Q7/Q8 remain clinically incorrect.
- Dense cosine scores for unrelated medical questions can still be high; Layer B is essential.
- Not clinically validated; single-document scope only.

## Testing

```powershell
ruff check clinical_rag tests scripts
ruff format --check clinical_rag tests scripts
pytest -q
```

Mocked answer/refusal integration checks always run. Optional local-index checks in `tests/test_integration.py` run only when the PDF, chunks, and Qdrant artifacts are present.
## Repository structure

```text
clinical_rag/          # package (extract → retrieve → answer → evaluate)
configs/               # default + hybrid experiment configs
evaluation/            # questions, gold evidence, judgments, calibration set
scripts/               # download / calibrate / smoke helpers
results/               # frozen baseline + experiments
artifacts/             # local PDF/index/cache (mostly gitignored)
tests/
README.md
REPORT.md
requirements.txt
```

## License and third-party notices

- Code: MIT (see `LICENSE`).
- Guideline text remains copyright of the original AWMF / publishing societies; this project only downloads the public PDF for local evaluation.
- Model weights are subject to their upstream licenses (E5 / Qwen / Hugging Face hubs).
