# Machine Learning

Offline training, evaluation (Track A: `szyszy/GEN` & `ONE-Lab/MixSet`; Track B: `cs928346/WETBench` planned next), saved models, portable scorer, and drift baselines live here.

## Files

- `requirements.txt` — Python ML training dependencies (`scikit-learn>=1.7,<1.8`, `joblib>=1.4`, `numpy>=2.0`, `huggingface_hub>=0.25`).
- `preprocessing.py` — shared MediaWiki wikitext-to-prose cleaner (reusing `pilot_diff.py` rules with extra guards for multiline refs/comments, HTML-with-URL tags, inline files/categories, and possessive italics), Unicode prose normalizer, and before/after diff feature helpers (with capped `length_ratio` and symmetric `log_length_ratio`).
- `scorer.py` — pure-Python portable inference, top-term explanation, and exact TF-IDF OOV helper (reads `ai_detector_portable.json.gz` + `model_metadata.json` with zero `scikit-learn`/`joblib`/`numpy` version lock-in, or falls back to `ai_detector.joblib`).
- `train_text_baseline.py` — **Track A** text-only baseline (`TfidfVectorizer` + `LogisticRegression`) trained on `szyszy/GEN` Wikipedia passages (`human` vs `ai_edited`) using **exact 1:1 length-matched paired training + symmetric short windows (`15, 30, 50, 75` words)**, group-aware 70/15/15 `prompt_id` splitting, validation-frozen threshold, calibration/cluster-bootstrap CIs, short-snippet evaluation, and external zero-shot evaluation on `ONE-Lab/MixSet`.
- `ai_detector.joblib` — trained Track A scikit-learn pipeline (`tfidf-v1`, ~548 KB).
- `ai_detector_portable.json.gz` — pure-Python portable weights (~340 KB, matches `ai_detector.joblib` to `< 1e-8`) for Spark and Docker portability.
- `model_metadata.json` — frozen threshold, environment versions, cleaning audit, held-out GEN metrics + 95% cluster-bootstrap CIs + short-snippet evaluation, separate deduplicated MixSet transfer results (with paired deltas and genre caveats), top terms, and exact-tokenizer drift baseline stats.
- `test_preprocessing.py` — offline unit tests (8 checks) for wikitext cleanup, edge cases, size bands, diff features, and zero-change detection.
- `test_text_baseline.py` — offline verification suite (8 checks, no Hugging Face download needed) covering model loading, short-text/empty guardrails, bit-for-bit portable parity, real `prompt_id` disjointness, MixSet rigor, OOV tokenizer parity, corpus cleaning, and zero off-by-1 accounting.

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

Before fitting the text baseline, inspecting `szyszy/GEN` Wikipedia rows uncovered two corpus artifacts plus a length confound that we fixed explicitly:
- **Chain-of-thought prefix in `gpt-oss-120B`:** stripped `analysis...assistantfinal` reasoning prefixes on **18,063** `ai_edited` rows and dropped **165** truncated reasoning-only rows + **17** empty/too-short (`<20` words) rows.
- **Wikipedia footers:** stripped standalone and inline `References` / `External links` / `See also` / `Notes` blocks on **984 / 1,000** human rows, **8,057** `ai_edited` rows, and **2,317** `ai_generated` rows.
- **Length-matched paired training:** training uses **only the 137 paired `prompt_id`s** in `train` (1:1 length-matched full pairs + symmetric `15 / 30 / 50 / 75`-word windows across `4,924` training rows), removing the article-length confound that otherwise caused high false-positive rates on short live Wikipedia diffs.

### Held-out GEN Wikipedia Test (`prompt_id` 70/15/15 split, 0 overlap, frozen threshold = `0.82` at val full/15w/40w FPR <= 10%)

| Evaluation set | Count | Precision | Recall | FPR | ROC-AUC | Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|
| **GEN Test (`150` human, `270` `ai_edited`)** | 420 | 94.1% | 70.4% | 8.0% | 0.917 | 0.129 / 0.097 |
| **GEN Test exact 1:1 paired subset (`30` vs `30`)** | 60 | 87.0% | 66.7% | 10.0% | 0.920 | 0.155 / 0.168 |
| **GEN Test all held-out `ai_edited` (30 test `prompt_id`s)** | 8,350 | — | 72.4% | — | — | — |
| **GEN Test optional `ai_generated`** (vs `150` test human) | 1,173 | — | 89.1% | — | 0.970 | — |

Cluster-bootstrap 95% CIs on GEN Test (`B = 1,000` resampled by `prompt_id`): ROC-AUC `[0.889, 0.944]`, Recall `[0.631, 0.778]`, FPR `[0.040, 0.127]`, F1 `[0.754, 0.849]`.

#### Held-out Wikipedia Short-Snippet Check (live diff length bands, frozen threshold = `0.82`)

| Snippet length (live size band) | Human FPR (`n=150`) | AI Recall (`n=270`) | Precision | ROC-AUC |
|---|---:|---:|---:|---:|
| **15 words (`8–24`)** | 0.0% | 7.4% | 100.0% | 0.751 |
| **40 words (`25–74`)** | 1.3% | 25.2% | 97.1% | 0.796 |
| **75 words (`75+`)** | 2.0% | 37.4% | 97.1% | 0.845 |

*Note:* Short live diffs carry much less stylistic signal than 400-word Wikipedia articles, so holding human FPR below 2% keeps precision high (`97%+`) at the cost of lower single-snippet recall — which motivates adding the **Track B (WETBench)** before/after diff model next.

### External Zero-Shot Transfer on `ONE-Lab/MixSet` (pooled `train + test`, same frozen threshold = `0.82`)

| MixSet group | Count | Flagged share / Recall | Avg score | AUC vs MixSet HWT |
|---|---:|---:|---:|---:|
| **Pure human originals (`HWT`, 6 non-Wiki genres)** | 300 | 6.7% (FPR) | 0.535 | — |
| **Direct AI rewrites of HWT (`2llama_*`, `gpt4_*`)** | 2,400 | 47.5% | 0.770 | 0.817 (same 6 genres) |
| **Pure AI drafts (`MGT` originals, QA genres)** | 257 | 11.3% | 0.535 | 0.498 (cross-genre*) |
| **Human-revised AI (`MGT_polish_*`, deduplicated)** | 526 | 14.5% | 0.579 | 0.561 (cross-genre*) |

*Genre & pairing caveats:*
- MixSet `pure_human_hwt` FPR stays low on `blog` (`1.9%`), `news` (`2.0%`), and `email_content` (`2.3%`), rising to `17.7%` on `paper_abstract`.
- `MGT_polish_token` and `MGT_polish_sentence` come from QA genres (`NarrativeQA_LLMs`, `SQuAD1_LLMs`, `TruthfulQA_LLMs`) with **zero genre overlap** against MixSet `HWT`, so their cross-genre AUCs are not directly comparable to `direct_ai_rewrites`.
- After removing 74 duplicate rows, paired changed revisions (`n=496`) moved by a mean score delta of `+0.044` (`34.9%` decreased, `62.5%` increased), showing that corpus/genre differences limit what can be attributed to human revision alone.
