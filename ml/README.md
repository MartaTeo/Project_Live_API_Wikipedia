# Machine Learning

Offline training, evaluation (Track A: `szyszy/GEN` & `ONE-Lab/MixSet`; Track B: `cs928346/WETBench` English neutrality subset), saved models, pure-Python portable scorers, and drift baselines live here.

## Files

- `requirements.txt` — Python ML training dependencies (`scikit-learn>=1.7,<1.8`, `joblib>=1.4`, `numpy>=2.0`, `huggingface_hub>=0.25`).
- `preprocessing.py` — shared MediaWiki wikitext-to-prose cleaner (reusing `pilot_diff.py` rules with extra guards for multiline refs/comments, HTML-with-URL tags, inline files/categories, and possessive italics), Unicode prose normalizer, before/after diff feature helpers (`length_ratio`, `log_length_ratio`, overlap, sentence counts), and `extract_added_removed_text()`.
- `scorer.py` — pure-Python portable inference, top-term/feature explanation, and exact TF-IDF OOV helpers for both Track A (`PortableTextDetector`) and Track B (`PortableDiffDetector`) with zero `scikit-learn`/`joblib`/`numpy` version lock-in.
- `train_text_baseline.py` — **Track A** text-only baseline (`TfidfVectorizer` + `LogisticRegression`) trained on `szyszy/GEN` Wikipedia passages (`human` vs `ai_edited`) using **exact 1:1 length-matched paired training + symmetric short windows (`15, 30, 50, 75` words)**, group-aware 70/15/15 `prompt_id` splitting, validation-frozen threshold, calibration/cluster-bootstrap CIs, short-snippet evaluation, and external zero-shot evaluation on `ONE-Lab/MixSet`.
- `train_diff_model.py` — **Track B** before-vs-after diff model (`StandardScaler` on 13 structural diff features + `TfidfVectorizer` on added diff words + `LogisticRegression`) trained on `cs928346/WETBench` English neutrality paragraphs (`mWNC` human edits vs 4 LLMs: `gemini`, `gpt`, `mistral`, `qwen`), excluding zero-change pairs, with group-aware 70/15/15 splitting by base Wikipedia revision ID, controlled structural-only & Track A comparisons, within-size-band metrics, and sentence-level transfer check (`tst_en_default`).
- `ai_detector.joblib` & `ai_detector_portable.json.gz` — trained Track A text model (`tfidf-v1`, ~548 KB / ~340 KB portable, exact match `< 1e-8`).
- `model_metadata.json` — Track A frozen threshold (`0.82`), cleaning audit, GEN metrics + 95% CIs + short-snippet evaluation, MixSet transfer results, top terms, and drift baseline.
- `diff_detector.joblib` & `diff_detector_portable.json.gz` — trained Track B diff model (`diff-v1`, ~61 KB / ~36 KB portable, exact match `< 1e-7`).
- `diff_model_metadata.json` — Track B frozen threshold (`0.66`), cleaning audit, WETBench 1:1 metrics + 95% CIs, within-size-band metrics, per-LLM recall, structural-only & Track A comparisons, sentence-level transfer check, and top structural/lexical features.
- `test_preprocessing.py` — offline unit tests (8 checks) for wikitext cleanup, edge cases, size bands, diff features, and zero-change detection.
- `test_text_baseline.py` — offline verification suite (8 checks) for Track A artifacts, short-text/empty guardrails, portable parity, `prompt_id` disjointness, MixSet rigor, OOV parity, and corpus cleaning.
- `test_diff_model.py` — offline verification suite (6 checks) for Track B artifacts, portable parity, surgical-human vs broad-LLM ranking & explanations, `base_revid` disjointness, calibration, within-band AUC, ablations, and 4-LLM coverage.

## Track B on a stream of revisions

`stream_diff.py` prepares the dashboard files from a saved replay or a growing live feed. `test_stream_diff.py` checks the handoff and repeat scoring.

The two thresholds come from separate validation sets. For Track A we used GEN and checked the false positive rate on full passages and on 15- and 40-word excerpts. For Track B we used WETBench neutrality revisions. In both cases we aimed to flag at most 10% of the human examples on validation and fixed the cutoff before testing. The dashboard flags scores at or above 0.82 for Track A and 0.66 for Track B. These cutoffs give us a consistent way to compare edits. The false positive rate on live Wikipedia is unknown.

The standalone scorer reads the cleaned before and after text from Spark's output. It adds Track B scores, explanations and flags at the saved 0.66 threshold. Empty or identical passages get a skip reason. The dashboard copy keeps the original Track A scores and includes separate five-minute summaries and WETBench comparisons.

From the repository root, run the tests and score the saved replay.

```bash
python ml/test_stream_diff.py -v
python ml/stream_diff.py output/replay-check
OUTPUT_BASE="$PWD/ml/output/replay-check" streamlit run dashboard/spark_ml_dashboard.py --server.port 8503
```

For a live run, start the usual Kafka and Spark pipeline with `OUTPUT_BASE=output/live`. Run the following in a separate terminal and leave it running.

```bash
python ml/stream_diff.py output/live --watch
```

In another terminal, launch the dashboard with `OUTPUT_BASE=ml/output/live`. The scorer checks for changes every three seconds. Each source folder needs a distinct name because the dashboard copy uses that name under `ml/output/`.

The [replay instructions](../README.md#check-the-replay) show how to generate the input. We checked both revisions of Fixture Lake in a clean checkout.

| Revision | Track A | Track B |
|---|---:|---:|
| 7002 | 0.745 | 0.001 |
| 7003 | 0.625 | 0.997 |

Revision 7003 is a useful example of why we kept both scores. FixtureBot removes a sentence and leaves the rest of the passage intact. Track A scores the remaining text below its cutoff. Track B picks up the sharp drop in length and flags the edit. A simple deletion can look like a substantial rewrite to this model. The replay checks that the scores reach the dashboard. We need live examples to see how often this happens.

## How to run

Run from the repository root:

```bash
# Run all offline ML unit tests (22 checks, fast, no download needed)
python3 ml/test_preprocessing.py
python3 ml/test_text_baseline.py
python3 ml/test_diff_model.py

# Retrain Track A or Track B from scratch (downloads/reuses HF cache)
python3 ml/train_text_baseline.py
python3 ml/train_diff_model.py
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

---

## Track B · Neutrality Revision Diff Model (`diff-v1`, `cs928346/WETBench`)

Track B uses paired before-and-after Wikipedia neutrality revisions from `mWNC/mwnc_en_paragraphs.jsonl` (human editors) aligned 1:1 on `(revid, trgt)` with 4 LLM neutrality generators (`gemini`, `gpt`, `mistral`, `qwen` in `mgt/tst_en_paragraphs_*.jsonl`). Zero-change and empty revisions are excluded, and the 70/15/15 split groups strictly by base Wikipedia revision ID (`2,676` unique revisions, `0` overlap: `train = 3,786`, `val = 802`, `test = 812`).

### Held-out WETBench Paragraph Test (`1:1 aligned`, `406` human vs `406` LLM, frozen threshold = `0.66` at val FPR <= 10%)

| Model on identical WETBench test set (`n=812`) | Precision | Recall | FPR | F1 | ROC-AUC | Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|
| **Track B (`diff-v1`: 13 diff features + added-words TF-IDF)** | **91.2%** | **73.9%** | **7.1%** | **0.816** | **0.923** | **0.108 / 0.031** |
| **Ablation B1 (13 structural diff features only)** | 89.5% | 69.5% | 8.1% | 0.782 | 0.902 | 0.124 / 0.030 |
| **Track A (`tfidf-v1`, text-only zero-shot on `after` text)** | 65.8% | 19.0% | 9.9% | 0.295 | 0.596 | 0.265 / 0.128 |

Cluster-bootstrap 95% CIs on WETBench Test (`B = 1,000` by `base_revid`): ROC-AUC `[0.905, 0.939]`, Recall `[0.694, 0.781]`, FPR `[0.047, 0.098]`, F1 `[0.784, 0.844]`.

### Breakdown by Edit Size Band, Generator & Sentence Transfer

- **Within matched live size bands:**
  - `8–24` words (`n=407`: `260` human, `147` LLM): ROC-AUC **`0.854`**, Recall `46.9%`, FPR **`5.8%`**
  - `25–74` words (`n=284`: `44` human, `240` LLM): ROC-AUC **`0.927`**, Recall `91.7%`, FPR `31.8%`
  - `<8` words (`n=110`: `102` human, `8` LLM): ROC-AUC `0.490` (tiny 1–7 word edits carry too little signal)
- **All held-out LLM revisions by generator (`n=1,623` across test `base_revid`s):** `mistral` **`72.9%`**, `gemini` **`71.6%`**, `gpt` **`70.0%`**, `qwen` **`66.8%`**.
- **Zero-shot sentence-level neutrality check (`tst_en_default`, `n=1,200` disjoint base revisions):** ROC-AUC **`0.827`**, Precision `81.7%`, Recall `60.2%`, FPR `13.5%`.
- **Scope note:** Track B is trained specifically on **neutrality revisions** (where LLMs condense and rephrase much more broadly than surgical human editors), so its scores measure resemblance to LLM neutrality rewrites and are reported separately from Track A.

