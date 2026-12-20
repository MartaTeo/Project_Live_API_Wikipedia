# Machine Learning

Offline training, evaluation (GEN / MixSet / WETBench), saved model (`ml/ai_detector.joblib`), and drift baseline live here.

## Files

- `requirements.txt` — Python ML dependencies (`scikit-learn`, `joblib`, `numpy`, `pandas`, `huggingface_hub`).
- `preprocessing.py` — shared MediaWiki wikitext-to-prose cleaner (reusing `pilot_diff.py` rules) and before/after diff feature helpers.
- `test_preprocessing.py` — offline unit tests (5 checks) for wikitext cleanup, size bands, diff features, and zero-change detection.

## How to run the preprocessing tests

From the repository root:
```bash
python3 ml/test_preprocessing.py
```
