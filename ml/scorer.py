"""
Portable inference, explanation, and OOV helper for The Edit Between (Track A).

Loads the trained TF-IDF + Logistic Regression weights from either:
  1. ml/ai_detector_portable.json.gz (pure Python, works in any Python/Spark/Docker
     environment without scikit-learn or NumPy version conflicts), OR
  2. ml/ai_detector.joblib (scikit-learn Pipeline fallback when portable file is absent).

Also loads frozen_threshold and model_version from ml/model_metadata.json so Spark
and the Streamlit dashboard always share the exact same frozen threshold and logic.
"""

import gzip
import json
import math
import os
import re
import sys

# Matches scikit-learn TfidfVectorizer's default token_pattern=r"(?u)\b\w\w+\b"
TFIDF_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from preprocessing import extract_added_removed_text, extract_diff_features

DEFAULT_PORTABLE_PATH = os.path.join(CURRENT_DIR, "ai_detector_portable.json.gz")
DEFAULT_JOBLIB_PATH = os.path.join(CURRENT_DIR, "ai_detector.joblib")
DEFAULT_METADATA_PATH = os.path.join(CURRENT_DIR, "model_metadata.json")

DEFAULT_DIFF_PORTABLE_PATH = os.path.join(CURRENT_DIR, "diff_detector_portable.json.gz")
DEFAULT_DIFF_JOBLIB_PATH = os.path.join(CURRENT_DIR, "diff_detector.joblib")
DEFAULT_DIFF_METADATA_PATH = os.path.join(CURRENT_DIR, "diff_model_metadata.json")

# Clean, non-collinear structural diff features used by Track B (WETBench)
DIFF_FEATURE_COLS = [
    "before_words",
    "after_words",
    "word_delta",
    "log_length_ratio",
    "char_delta",
    "before_sentences",
    "after_sentences",
    "sentence_delta",
    "removed_words",
    "added_words",
    "added_ratio",
    "word_jaccard",
    "sequence_similarity",
]


def tokenize_for_tfidf(text):
    """Tokenize text the exact same way as scikit-learn's default TfidfVectorizer."""
    if not text:
        return []
    return TFIDF_TOKEN_RE.findall(text.lower())


def export_portable_model(pipe, out_path, model_version, frozen_threshold):
    """Save a scikit-learn TF-IDF + LogisticRegression Pipeline as portable gzipped JSON."""
    vectorizer = pipe.named_steps["tfidf"]
    classifier = pipe.named_steps["clf"]

    feature_names = vectorizer.get_feature_names_out()
    idf_values = vectorizer.idf_
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])

    # Store only the compact per-term (idf, coef) pairs needed for exact inference
    terms = {}
    for idx, term in enumerate(feature_names):
        terms[str(term)] = [round(float(idf_values[idx]), 8), round(float(coefs[idx]), 8)]

    payload = {
        "model_version": model_version,
        "frozen_threshold": float(frozen_threshold),
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "intercept": round(intercept, 8),
        "terms": terms,
    }

    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


class PortableTextDetector:
    """Pure-Python TF-IDF (1-2 gram, sublinear_tf, L2 norm) + Logistic Regression scorer."""

    def __init__(self, payload):
        self.model_version = payload.get("model_version", "tfidf-v1")
        self.frozen_threshold = float(payload.get("frozen_threshold", 0.5))
        ngram_range = payload.get("ngram_range", [1, 2])
        self.min_n = int(ngram_range[0])
        self.max_n = int(ngram_range[1])
        self.sublinear_tf = bool(payload.get("sublinear_tf", True))
        self.intercept = float(payload["intercept"])
        self.terms = payload["terms"]  # term -> [idf, coef]

    def _vectorize(self, text):
        tokens = tokenize_for_tfidf(text)
        counts = {}
        n_tokens = len(tokens)

        # Build unigrams and bigrams matching ngram_range=(1, 2)
        for i in range(n_tokens):
            if self.min_n <= 1 <= self.max_n:
                tok = tokens[i]
                if tok in self.terms:
                    counts[tok] = counts.get(tok, 0) + 1
            if self.max_n >= 2 and i + 1 < n_tokens:
                bigram = tokens[i] + " " + tokens[i + 1]
                if bigram in self.terms:
                    counts[bigram] = counts.get(bigram, 0) + 1

        if len(counts) == 0:
            return {}, tokens

        # Compute sublinear TF * IDF and L2 norm
        raw_weights = {}
        sq_sum = 0.0
        for term, cnt in counts.items():
            idf_val = self.terms[term][0]
            if self.sublinear_tf:
                tf_val = 1.0 + math.log(cnt)
            else:
                tf_val = float(cnt)
            w = tf_val * idf_val
            raw_weights[term] = w
            sq_sum += w * w

        norm = math.sqrt(sq_sum)
        if norm > 0.0:
            for term in raw_weights:
                raw_weights[term] = raw_weights[term] / norm

        return raw_weights, tokens

    def predict_score(self, text):
        """Return P(AI | text) in [0.0, 1.0]."""
        tfidf_weights, _ = self._vectorize(text)
        logit = self.intercept
        for term, tfidf_val in tfidf_weights.items():
            logit += tfidf_val * self.terms[term][1]
        # Numerically stable sigmoid
        if logit >= 0:
            return float(1.0 / (1.0 + math.exp(-logit)))
        exp_val = math.exp(logit)
        return float(exp_val / (1.0 + exp_val))

    def predict_scores(self, texts):
        """Score a batch of strings and return a list of float probabilities."""
        scores = []
        for text in texts:
            scores.append(self.predict_score(text))
        return scores

    def explain(self, text, top_k=5):
        """Return top positive (AI-leaning) and negative (human-leaning) terms for one text."""
        tfidf_weights, _ = self._vectorize(text)
        ai_terms = []
        human_terms = []
        for term, tfidf_val in tfidf_weights.items():
            contrib = tfidf_val * self.terms[term][1]
            if contrib > 0:
                ai_terms.append((term, round(contrib, 4)))
            elif contrib < 0:
                human_terms.append((term, round(contrib, 4)))

        ai_terms.sort(key=lambda item: item[1], reverse=True)
        human_terms.sort(key=lambda item: item[1])
        return {
            "ai_leaning_terms": ai_terms[:top_k],
            "human_leaning_terms": human_terms[:top_k],
        }

    def compute_oov_rate(self, text):
        """Return fraction of TF-IDF word tokens in text not found in the model vocabulary."""
        tokens = tokenize_for_tfidf(text)
        if len(tokens) == 0:
            return None
        oov = 0
        for tok in tokens:
            if tok not in self.terms:
                oov += 1
        return round(oov / len(tokens), 4)


def load_metadata(metadata_path=DEFAULT_METADATA_PATH):
    """Load ml/model_metadata.json if present, else return an empty dict."""
    if not metadata_path or not os.path.exists(metadata_path):
        return {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_detector(portable_path=DEFAULT_PORTABLE_PATH, joblib_path=DEFAULT_JOBLIB_PATH, metadata_path=DEFAULT_METADATA_PATH):
    """Load the best available detector and return (detector_or_None, model_version, frozen_threshold, metadata).

    Prefers the pure-Python portable JSON.gz file so Spark and Docker never crash on
    missing scikit-learn/joblib or NumPy version mismatches.
    """
    metadata = load_metadata(metadata_path)
    meta_threshold = metadata.get("frozen_threshold")
    meta_version = metadata.get("model_version")

    if portable_path and os.path.exists(portable_path):
        with gzip.open(portable_path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        detector = PortableTextDetector(payload)
        version = meta_version or detector.model_version
        threshold = float(meta_threshold) if meta_threshold is not None else detector.frozen_threshold
        return detector, version, threshold, metadata

    if joblib_path and os.path.exists(joblib_path):
        try:
            import joblib
            pipe = joblib.load(joblib_path)
            version = meta_version or "tfidf-v1"
            threshold = float(meta_threshold) if meta_threshold is not None else 0.5
            return pipe, version, threshold, metadata
        except Exception as err:
            print(f"Warning: could not load {joblib_path} ({err}); falling back to placeholder.")

    return None, "fallback-v0", float(meta_threshold) if meta_threshold is not None else 0.5, metadata


def export_portable_diff_model(scaler, vectorizer, classifier, feature_cols, out_path, model_version, frozen_threshold):
    """Save Track B (StandardScaler + Added-Words TF-IDF + LogisticRegression) as portable gzipped JSON."""
    n_struct = len(feature_cols)
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])

    structural_features = []
    for idx, col_name in enumerate(feature_cols):
        structural_features.append({
            "name": str(col_name),
            "mean": round(float(scaler.mean_[idx]), 8),
            "scale": round(float(scaler.scale_[idx]), 8),
            "coef": round(float(coefs[idx]), 8),
        })

    feature_names = vectorizer.get_feature_names_out()
    idf_values = vectorizer.idf_
    terms = {}
    for idx, term in enumerate(feature_names):
        terms[str(term)] = [
            round(float(idf_values[idx]), 8),
            round(float(coefs[n_struct + idx]), 8),
        ]

    payload = {
        "model_version": model_version,
        "frozen_threshold": float(frozen_threshold),
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "intercept": round(intercept, 8),
        "structural_features": structural_features,
        "terms": terms,
    }

    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


class PortableDiffDetector:
    """Pure-Python Track B diff scorer (standardized diff geometry + added-words TF-IDF)."""

    def __init__(self, payload):
        self.model_version = payload.get("model_version", "diff-v1")
        self.frozen_threshold = float(payload.get("frozen_threshold", 0.5))
        ngram_range = payload.get("ngram_range", [1, 2])
        self.min_n = int(ngram_range[0])
        self.max_n = int(ngram_range[1])
        self.sublinear_tf = bool(payload.get("sublinear_tf", True))
        self.intercept = float(payload["intercept"])
        self.structural_features = payload["structural_features"]
        self.terms = payload["terms"]

    def _vectorize_added(self, added_text):
        tokens = tokenize_for_tfidf(added_text)
        counts = {}
        n_tokens = len(tokens)

        for i in range(n_tokens):
            if self.min_n <= 1 <= self.max_n:
                tok = tokens[i]
                if tok in self.terms:
                    counts[tok] = counts.get(tok, 0) + 1
            if self.max_n >= 2 and i + 1 < n_tokens:
                bigram = tokens[i] + " " + tokens[i + 1]
                if bigram in self.terms:
                    counts[bigram] = counts.get(bigram, 0) + 1

        if len(counts) == 0:
            return {}

        raw_weights = {}
        sq_sum = 0.0
        for term, cnt in counts.items():
            idf_val = self.terms[term][0]
            if self.sublinear_tf:
                tf_val = 1.0 + math.log(cnt)
            else:
                tf_val = float(cnt)
            w = tf_val * idf_val
            raw_weights[term] = w
            sq_sum += w * w

        norm = math.sqrt(sq_sum)
        if norm > 0.0:
            for term in raw_weights:
                raw_weights[term] = raw_weights[term] / norm

        return raw_weights

    def score_pair(self, before_text, after_text, clean_input=True):
        """Return (probability, diff_features_dict, added_text) for a before/after pair."""
        feats = extract_diff_features(before_text, after_text, clean_input=clean_input, min_words_per_line=1)
        added_text, _ = extract_added_removed_text(feats["before_clean"], feats["after_clean"])

        logit = self.intercept
        for spec in self.structural_features:
            val = float(feats[spec["name"]])
            scale = spec["scale"] if spec["scale"] != 0.0 else 1.0
            z = (val - spec["mean"]) / scale
            logit += z * spec["coef"]

        tfidf_weights = self._vectorize_added(added_text)
        for term, tfidf_val in tfidf_weights.items():
            logit += tfidf_val * self.terms[term][1]

        if logit >= 0:
            prob = float(1.0 / (1.0 + math.exp(-logit)))
        else:
            exp_val = math.exp(logit)
            prob = float(exp_val / (1.0 + exp_val))

        return prob, feats, added_text

    def predict_score(self, before_text, after_text, clean_input=True):
        """Return P(AI_revision | before_text, after_text) in [0.0, 1.0]."""
        prob, _, _ = self.score_pair(before_text, after_text, clean_input=clean_input)
        return prob

    def explain(self, before_text, after_text, clean_input=True, top_k=5):
        """Return top contributing structural diff features and added diff terms."""
        feats = extract_diff_features(before_text, after_text, clean_input=clean_input, min_words_per_line=1)
        added_text, _ = extract_added_removed_text(feats["before_clean"], feats["after_clean"])

        struct_contribs = []
        for spec in self.structural_features:
            val = float(feats[spec["name"]])
            scale = spec["scale"] if spec["scale"] != 0.0 else 1.0
            contrib = ((val - spec["mean"]) / scale) * spec["coef"]
            struct_contribs.append({
                "feature": spec["name"],
                "value": round(val, 4),
                "contribution": round(float(contrib), 4),
            })
        struct_contribs.sort(key=lambda item: abs(item["contribution"]), reverse=True)

        tfidf_weights = self._vectorize_added(added_text)
        ai_terms = []
        human_terms = []
        for term, tfidf_val in tfidf_weights.items():
            contrib = tfidf_val * self.terms[term][1]
            if contrib > 0:
                ai_terms.append((term, round(contrib, 4)))
            elif contrib < 0:
                human_terms.append((term, round(contrib, 4)))

        ai_terms.sort(key=lambda item: item[1], reverse=True)
        human_terms.sort(key=lambda item: item[1])

        return {
            "top_structural_features": struct_contribs[:top_k],
            "ai_leaning_added_terms": ai_terms[:top_k],
            "human_leaning_added_terms": human_terms[:top_k],
        }


def load_diff_detector(
    portable_path=DEFAULT_DIFF_PORTABLE_PATH,
    metadata_path=DEFAULT_DIFF_METADATA_PATH,
):
    """Load the pure-Python Track B diff detector and return (detector_or_None, version, threshold, metadata)."""
    metadata = load_metadata(metadata_path)
    meta_threshold = metadata.get("frozen_threshold")
    meta_version = metadata.get("model_version")

    if portable_path and os.path.exists(portable_path):
        with gzip.open(portable_path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        detector = PortableDiffDetector(payload)
        version = meta_version or detector.model_version
        threshold = float(meta_threshold) if meta_threshold is not None else detector.frozen_threshold
        return detector, version, threshold, metadata

    return None, None, float(meta_threshold) if meta_threshold is not None else 0.5, metadata
