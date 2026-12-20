# Machine Learning

Offline training, evaluation (GEN / MixSet / WETBench), saved models, and drift baselines live here.

## Files

- `requirements.txt` — Python ML dependencies (`scikit-learn`, `joblib`, `numpy`, `pandas`, `huggingface_hub`).
- `preprocessing.py` — shared MediaWiki wikitext-to-prose cleaner (reusing `pilot_diff.py` rules), Unicode prose normalizer, and before/after diff feature helpers.
- `test_preprocessing.py` — offline unit tests (5 checks) for wikitext cleanup, size bands, diff features, and zero-change detection.
- `train_text_baseline.py` — **Track A** text-only baseline (`TfidfVectorizer` + `LogisticRegression`) trained on `szyszy/GEN` Wikipedia passages (`human` vs `ai_edited`) with group-aware 70/15/15 `prompt_id` splitting, validation-frozen threshold, edit-size/category breakdowns, and external transfer evaluation on `ONE-Lab/MixSet`.
- `ai_detector.joblib` — trained Track A scikit-learn pipeline (`tfidf-v1`, ~553 KB), loaded automatically by `spark/spark_streaming.py`.
- `model_metadata.json` — frozen threshold, corpus cleaning audit, held-out GEN metrics, separate MixSet transfer results (including per-genre FPR and low-scoring human-revised AI examples), top model terms, and streaming drift baseline stats.
- `test_text_baseline.py` — offline verification suite (6 checks, no Hugging Face download needed) for the saved model, metadata guardrails, leak-free top features, drift baseline, explanations, and corpus cleaning.

## How to run

Run from the repository root:

```bash
# Run offline unit tests (fast, no download needed)
python3 ml/test_preprocessing.py
python3 ml/test_text_baseline.py

# Retrain Track A from scratch (downloads/reuses szyszy/GEN & ONE-Lab/MixSet in HF cache)
python3 ml/train_text_baseline.py
```

## Track A · Data Hygiene & Summary Results (`tfidf-v1`)

Before fitting the text baseline, inspecting `szyszy/GEN` Wikipedia rows uncovered two corpus artifacts that were cleaned symmetrically so the classifier learns prose style rather than formatting shortcuts:
- **Chain-of-thought prefix in `gpt-oss-120B`:** stripped `analysis...assistantfinal` reasoning prefixes on **18,063** `ai_edited` rows and dropped **165** truncated reasoning-only rows with no final passage.
- **Trailing Wikipedia footers:** stripped standalone `References` / `External links` / `See also` / `Notes` footer blocks on **983 / 1,000** human rows and **7,540** `ai_edited` rows.

### Held-out GEN Wikipedia Test (`prompt_id` 70/15/15 split, 0 overlap, frozen threshold = `0.36` at val FPR <= 10%)

| Evaluation set | Count | Precision | Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **GEN Test (balanced)** (`150` human, `270` `ai_edited`) | 420 | 94.6% | 71.1% | 7.3% | 0.914 |
| **GEN Test (all held-out `ai_edited` on test `prompt_id`s)** | 8,352 | — | 70.3% | — | — |
| **GEN Test optional `ai_generated`** (vs `150` test human) | 1,173 | — | 93.4% | — | 0.982 |

Across all 8,352 held-out `ai_edited` passages, recall rises steadily with measured edit size: **18.1%** (`0–20%`), **51.7%** (`20–40%`), **65.1%** (`40–60%`), **76.4%** (`60–80%`), and **80.2%** (`80–100%`). Light `grammar_and_mechanics` edits are hardest (**24.1%** recall), while `clarity_and_precision` (**80.4%**) and `structure_and_organization` (**80.0%**) are detected most reliably.

### External Transfer on `ONE-Lab/MixSet` (separate corpus, same frozen threshold = `0.36`)

| MixSet group | Count | Flagged share / Recall | Avg score | ROC-AUC vs MixSet HWT |
|---|---:|---:|---:|---:|
| **Pure human originals (`HWT`, 6 non-Wiki genres)** | 300 | 57.7% (FPR) | 0.393 | — |
| **Direct AI rewrites of HWT (`2llama_*`, `gpt4_*`)** | 2,400 | 92.8% | 0.562 | 0.820 |
| **Pure AI drafts (`MGT` originals, QA genres)** | 257 | 60.3% | 0.429 | — |
| **Human-revised AI (`MGT_polish_token` + `sentence`)** | 600 | 67.0% | 0.447 | 0.601 |

**Genre caveat:** MixSet covers blogs, emails, game reviews, news, paper abstracts, speeches, and QA outputs rather than Wikipedia articles. Human FPR varies from **38.5%** (`blog`) to **76.5%** (`paper_abstract`) under the Wikipedia-frozen threshold, so corpus and genre differences limit what can be attributed to human revision alone.
