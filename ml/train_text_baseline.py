"""
Track A Text Baseline for The Edit Between.

Trains a TF-IDF + Logistic Regression detector on szyszy/GEN Wikipedia passages
(human vs ai_edited) using exact 1:1 length-matched paired training plus symmetric
short windows (15, 30, 50, 75 words) so the model does not overfit article length
or misclassify short live Wikipedia diffs.

Evaluates on:
  - Held-out GEN Wikipedia passages (disjoint prompt_id 70/15/15 split), including
    calibration (Brier / ECE), cluster-bootstrap 95% CIs, short-snippet Wikipedia
    eval (15w / 40w / 75w), edit-size/category/model breakdowns, and optional ai_generated.
  - External zero-shot transfer on ONE-Lab/MixSet (reported separately with genre
    caveats, deduplicated revisions, paired before->after human-revision deltas,
    and Mixset_test-only sanity check).

Saves:
  - ml/ai_detector.joblib           (scikit-learn Pipeline)
  - ml/ai_detector_portable.json.gz (pure-Python portable weights for Spark/Docker)
  - ml/model_metadata.json          (frozen threshold, metrics, top terms, drift baseline)

Run from the repository root:
    python3 ml/train_text_baseline.py
"""

import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

# Let Python find ml/preprocessing.py and ml/scorer.py whether run from repo root or ml/
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import extract_diff_features, normalize_prose
from scorer import (
    DEFAULT_JOBLIB_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_PORTABLE_PATH,
    export_portable_model,
)

RANDOM_SEED = 42
MODEL_VERSION = "tfidf-v1"
MODEL_OUT_PATH = DEFAULT_JOBLIB_PATH
PORTABLE_OUT_PATH = DEFAULT_PORTABLE_PATH
METADATA_OUT_PATH = DEFAULT_METADATA_PATH
MIN_AI_WORDS = 20
SHORT_TRAIN_WINDOWS = (15, 30, 50, 75)

# Standard Wikipedia footer section titles that appear on ~98% of GEN human rows
# but are usually dropped by LLMs during rewriting.
WIKI_FOOTER_HEADINGS = {
    "references",
    "external links",
    "see also",
    "further reading",
    "notes",
    "sources",
    "bibliography",
}

# Inline footer patterns that occasionally survive when LLMs flatten line breaks
INLINE_FOOTER_RE = re.compile(
    r"(?:\bReferences\s+(?:External links|See also|Further reading)\b"
    r"|\bReferences\s*:\s*"
    r"|\bFurther information and main sources\b)",
    re.IGNORECASE,
)

# Tightened gpt-oss CoT prefix check (e.g. "analysisWe need...", never "Analysis of ...")
COT_PREFIX_RE = re.compile(r"^analysis[A-Z]")


def clean_corpus_text(text, is_ai=False):
    """Clean GEN or MixSet passage text symmetrically before vectorization.

    Returns (cleaned_text, flags_dict) where flags_dict tracks CoT and footer cleaning.
    """
    flags = {
        "stripped_cot": False,
        "dropped_truncated_cot": False,
        "stripped_footer": False,
    }
    if not text:
        return "", flags

    working = text

    # In szyszy/GEN, gpt-oss-120B rows include raw reasoning before 'assistantfinal'.
    if is_ai:
        if "assistantfinal" in working:
            working = working.split("assistantfinal", 1)[1]
            flags["stripped_cot"] = True
        elif COT_PREFIX_RE.match(working.lstrip()):
            flags["dropped_truncated_cot"] = True
            return "", flags

    # Step 1: Strip standalone Wikipedia footer sections line by line once we have body prose
    kept_lines = []
    word_count = 0
    for line in working.splitlines():
        stripped = line.strip()
        heading_key = stripped.lower().rstrip(":")
        if word_count >= 25 and heading_key in WIKI_FOOTER_HEADINGS:
            flags["stripped_footer"] = True
            break
        if stripped:
            kept_lines.append(stripped)
            word_count += len(stripped.split())

    cleaned = normalize_prose(" ".join(kept_lines))

    # Step 2: Also strip inline trailing footer blocks if they appear after body prose
    inline_match = INLINE_FOOTER_RE.search(cleaned)
    if inline_match and inline_match.start() >= 150:
        cleaned = cleaned[: inline_match.start()].strip()
        flags["stripped_footer"] = True

    return cleaned, flags


def split_ids_70_15_15(id_list, seed):
    """Shuffle a list of group IDs and split into disjoint 70/15/15 sets."""
    items = list(id_list)
    rng = random.Random(seed)
    rng.shuffle(items)

    total = len(items)
    n_train = int(round(0.70 * total))
    n_val = int(round(0.15 * total))

    train_ids = set(items[:n_train])
    val_ids = set(items[n_train : n_train + n_val])
    test_ids = set(items[n_train + n_val :])
    return train_ids, val_ids, test_ids


def load_gen_wikipedia():
    """Download (or reuse HF cache for) GEN Wikipedia human, ai_edited, and ai_generated rows."""
    print("Step 1: Loading szyszy/GEN Wikipedia files from Hugging Face cache...")
    human_path = hf_hub_download(repo_id="szyszy/GEN", filename="human.jsonl", repo_type="dataset")
    edited_path = hf_hub_download(repo_id="szyszy/GEN", filename="ai_edited.jsonl", repo_type="dataset")
    generated_path = hf_hub_download(repo_id="szyszy/GEN", filename="ai_generated.jsonl", repo_type="dataset")

    cleaning_stats = {
        "human_total": 0,
        "human_footers_stripped": 0,
        "ai_edited_total_raw": 0,
        "ai_edited_cot_stripped": 0,
        "ai_edited_truncated_cot_dropped": 0,
        "ai_edited_empty_or_short_dropped": 0,
        "ai_edited_footers_stripped": 0,
        "ai_edited_kept": 0,
        "ai_generated_total_raw": 0,
        "ai_generated_cot_stripped": 0,
        "ai_generated_truncated_cot_dropped": 0,
        "ai_generated_empty_or_short_dropped": 0,
        "ai_generated_footers_stripped": 0,
        "ai_generated_kept": 0,
    }

    human_by_pid = {}
    with open(human_path, "r", encoding="utf-8") as f:
        for line in f:
            if '"wikipedia"' not in line:
                continue
            row = json.loads(line)
            if row.get("source") != "wikipedia":
                continue
            cleaning_stats["human_total"] += 1
            cleaned, flags = clean_corpus_text(row.get("text", ""), is_ai=False)
            if flags["stripped_footer"]:
                cleaning_stats["human_footers_stripped"] += 1
            human_by_pid[row["prompt_id"]] = {
                "prompt_id": row["prompt_id"],
                "text": cleaned,
            }

    edits_by_pid = {}
    with open(edited_path, "r", encoding="utf-8") as f:
        for line in f:
            if '"wikipedia"' not in line:
                continue
            row = json.loads(line)
            if row.get("source") != "wikipedia":
                continue
            cleaning_stats["ai_edited_total_raw"] += 1
            cleaned, flags = clean_corpus_text(row.get("text", ""), is_ai=True)
            if flags["stripped_cot"]:
                cleaning_stats["ai_edited_cot_stripped"] += 1
            if flags["dropped_truncated_cot"]:
                cleaning_stats["ai_edited_truncated_cot_dropped"] += 1
                continue
            if flags["stripped_footer"]:
                cleaning_stats["ai_edited_footers_stripped"] += 1
            if len(cleaned.split()) < MIN_AI_WORDS:
                cleaning_stats["ai_edited_empty_or_short_dropped"] += 1
                continue

            cleaning_stats["ai_edited_kept"] += 1
            pid = row["prompt_id"]
            if pid not in edits_by_pid:
                edits_by_pid[pid] = []
            edits_by_pid[pid].append({
                "prompt_id": pid,
                "model": row.get("model"),
                "edit_category": row.get("edit_category"),
                "target_ratio": row.get("target_ratio"),
                "edit_ratio_bin": row.get("edit_ratio_bin"),
                "text": cleaned,
            })

    generated_by_pid = {}
    with open(generated_path, "r", encoding="utf-8") as f:
        for line in f:
            if '"wikipedia"' not in line:
                continue
            row = json.loads(line)
            if row.get("source") != "wikipedia":
                continue
            cleaning_stats["ai_generated_total_raw"] += 1
            cleaned, flags = clean_corpus_text(row.get("text", ""), is_ai=True)
            if flags["stripped_cot"]:
                cleaning_stats["ai_generated_cot_stripped"] += 1
            if flags["dropped_truncated_cot"]:
                cleaning_stats["ai_generated_truncated_cot_dropped"] += 1
                continue
            if flags["stripped_footer"]:
                cleaning_stats["ai_generated_footers_stripped"] += 1
            if len(cleaned.split()) < MIN_AI_WORDS:
                cleaning_stats["ai_generated_empty_or_short_dropped"] += 1
                continue

            cleaning_stats["ai_generated_kept"] += 1
            pid = row["prompt_id"]
            if pid not in generated_by_pid:
                generated_by_pid[pid] = []
            generated_by_pid[pid].append({
                "prompt_id": pid,
                "model": row.get("model"),
                "text": cleaned,
            })

    return human_by_pid, edits_by_pid, generated_by_pid, cleaning_stats


def pick_random_window(words, window_len, rng):
    """Pick a contiguous slice of exact length window_len from a list of words."""
    if len(words) < window_len:
        return None
    max_start = len(words) - window_len
    start = rng.randint(0, max_start)
    return " ".join(words[start : start + window_len])


def build_length_matched_training(paired_pids, human_by_pid, edits_by_pid, seed):
    """Build an exact 1:1 topic-matched and length-matched training set.

    For each paired prompt_id, samples 1 AI edit per (model, target_ratio) cell:
      1. Truncates the longer side so both human and AI passages have identical length.
      2. Adds 1 symmetric short window (cycling 15, 30, 50, 75 words) from both sides
         so the model calibrates cleanly across live Wikipedia diff lengths.
    """
    rng = random.Random(seed)
    texts = []
    labels = []
    full_pairs = 0
    short_pairs = 0
    window_cursor = 0

    for pid in sorted(paired_pids):
        human_words = human_by_pid[pid]["text"].split()
        cells = {}
        for edit_row in edits_by_pid[pid]:
            cell_key = (edit_row["model"], edit_row["target_ratio"])
            if cell_key not in cells:
                cells[cell_key] = []
            cells[cell_key].append(edit_row)

        sorted_cells = sorted(cells.keys(), key=lambda item: (str(item[0]), str(item[1])))
        for cell_key in sorted_cells:
            chosen = rng.choice(cells[cell_key])
            ai_words = chosen["text"].split()

            # 1. Exact length-matched full pair
            matched_len = min(len(human_words), len(ai_words))
            if matched_len >= MIN_AI_WORDS:
                texts.append(" ".join(human_words[:matched_len]))
                labels.append(0)
                texts.append(" ".join(ai_words[:matched_len]))
                labels.append(1)
                full_pairs += 1

            # 2. Symmetric short window pair matching live diff size bands (8-24, 25-74, 75+)
            win_len = SHORT_TRAIN_WINDOWS[window_cursor % len(SHORT_TRAIN_WINDOWS)]
            window_cursor += 1
            h_win = pick_random_window(human_words, win_len, rng)
            a_win = pick_random_window(ai_words, win_len, rng)
            if h_win is not None and a_win is not None:
                texts.append(h_win)
                labels.append(0)
                texts.append(a_win)
                labels.append(1)
                short_pairs += 1

    stats = {
        "paired_prompt_ids": len(paired_pids),
        "full_length_matched_pairs": full_pairs,
        "short_window_pairs": short_pairs,
        "total_human_rows": int(np.sum(np.array(labels) == 0)),
        "total_ai_rows": int(np.sum(np.array(labels) == 1)),
    }
    return texts, np.array(labels, dtype=int), stats


def build_eval_split(pids, human_by_pid, edits_by_pid, seed):
    """Build an evaluation split with all human passages in pids + 1 AI edit per (model, target_ratio)."""
    rng = random.Random(seed)
    texts = []
    labels = []
    records = []

    for pid in sorted(pids):
        human_row = human_by_pid[pid]
        texts.append(human_row["text"])
        labels.append(0)
        records.append({
            "prompt_id": pid,
            "label": 0,
            "model": "human",
            "edit_category": None,
            "target_ratio": None,
            "edit_ratio_bin": None,
            "article_edit_size_band": None,
        })

        if pid in edits_by_pid:
            cells = {}
            for edit_row in edits_by_pid[pid]:
                cell_key = (edit_row["model"], edit_row["target_ratio"])
                if cell_key not in cells:
                    cells[cell_key] = []
                cells[cell_key].append(edit_row)

            sorted_cells = sorted(cells.keys(), key=lambda item: (str(item[0]), str(item[1])))
            for cell_key in sorted_cells:
                chosen = rng.choice(cells[cell_key])
                texts.append(chosen["text"])
                labels.append(1)
                records.append({
                    "prompt_id": pid,
                    "label": 1,
                    "model": chosen["model"],
                    "edit_category": chosen["edit_category"],
                    "target_ratio": chosen["target_ratio"],
                    "edit_ratio_bin": chosen["edit_ratio_bin"],
                    "article_edit_size_band": None,
                })

    return texts, np.array(labels, dtype=int), records


def slice_texts_to_words(texts, max_words):
    """Slice each passage to its first max_words words to simulate short live diff lengths."""
    sliced = []
    for text in texts:
        words = text.split()
        if len(words) >= max_words:
            sliced.append(" ".join(words[:max_words]))
        elif len(words) > 0:
            sliced.append(" ".join(words))
    return sliced


def compute_ece(y_true, probs, n_bins=10):
    """Compute 10-bin Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y_true))
    for i in range(n_bins):
        low = bins[i]
        high = bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(probs[mask]))
        avg_acc = float(np.mean(y_true[mask]))
        ece += (count / total) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def compute_binary_metrics(y_true, probs, threshold, precomputed_auc=None):
    """Compute precision, recall, F1, FPR, ROC-AUC, Brier, ECE, and confusion counts."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    if (precision + recall) > 0:
        f1 = float(2.0 * precision * recall / (precision + recall))
    else:
        f1 = 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    if precomputed_auc is not None:
        auc = float(precomputed_auc)
    elif len(np.unique(y_true)) >= 2:
        auc = float(roc_auc_score(y_true, probs))
    else:
        auc = 0.0

    brier = float(brier_score_loss(y_true, probs)) if len(y_true) > 0 else 0.0
    ece = compute_ece(y_true, probs, n_bins=10)

    return {
        "n_total": int(len(y_true)),
        "n_human": int(tn + fp),
        "n_ai": int(tp + fn),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "roc_auc": round(auc, 4),
        "brier_score": round(brier, 4),
        "ece_10bin": ece,
    }


def cluster_bootstrap_ci(y_true, probs, records, threshold, n_boot=1000, seed=42):
    """Compute prompt_id cluster-bootstrap 95% CIs for AUC, Recall, FPR, and F1."""
    # Group row indices by prompt_id so correlated edits from the same article stay together
    clusters = {}
    for idx, rec in enumerate(records):
        pid = rec["prompt_id"]
        if pid not in clusters:
            clusters[pid] = []
        clusters[pid].append(idx)

    cluster_ids = sorted(clusters.keys())
    rng = random.Random(seed)
    n_clusters = len(cluster_ids)

    aucs = []
    recalls = []
    fprs = []
    f1s = []

    for _ in range(n_boot):
        sampled_indices = []
        for _c in range(n_clusters):
            pid = cluster_ids[rng.randrange(n_clusters)]
            sampled_indices.extend(clusters[pid])

        y_b = y_true[sampled_indices]
        p_b = probs[sampled_indices]
        if len(np.unique(y_b)) < 2:
            continue

        preds_b = (p_b >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_b, preds_b, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        aucs.append(float(roc_auc_score(y_b, p_b)))
        recalls.append(float(rec))
        fprs.append(float(fpr))
        f1s.append(float(f1))

    def ci_pair(values):
        if len(values) == 0:
            return [0.0, 0.0]
        return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]

    return {
        "n_bootstrap": n_boot,
        "n_clusters": n_clusters,
        "roc_auc_95ci": ci_pair(aucs),
        "recall_95ci": ci_pair(recalls),
        "fpr_95ci": ci_pair(fprs),
        "f1_95ci": ci_pair(f1s),
    }


def select_validation_threshold(y_val, val_probs, short15_human_probs, short40_human_probs, max_fpr=0.10):
    """Pick validation threshold maximizing F1 with full AND short-snippet human FPR <= max_fpr."""
    val_auc = float(roc_auc_score(y_val, val_probs))
    best_threshold = 0.50
    best_f1 = -1.0
    best_metrics = None

    # Pass 1: enforce FPR <= max_fpr on full passages AND on 15w / 40w human snippets
    for step in range(10, 91):
        t = round(step / 100.0, 2)
        m = compute_binary_metrics(y_val, val_probs, t, precomputed_auc=val_auc)
        fpr15 = float(np.mean(short15_human_probs >= t)) if len(short15_human_probs) > 0 else 0.0
        fpr40 = float(np.mean(short40_human_probs >= t)) if len(short40_human_probs) > 0 else 0.0
        if m["fpr"] <= max_fpr and fpr15 <= max_fpr and fpr40 <= max_fpr and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_threshold = t
            best_metrics = m
            best_metrics["val_short15_human_fpr"] = round(fpr15, 4)
            best_metrics["val_short40_human_fpr"] = round(fpr40, 4)

    # Fallback: enforce full-passage FPR <= max_fpr
    if best_metrics is None:
        for step in range(10, 91):
            t = round(step / 100.0, 2)
            m = compute_binary_metrics(y_val, val_probs, t, precomputed_auc=val_auc)
            if m["fpr"] <= max_fpr and m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_threshold = t
                best_metrics = m
                best_metrics["val_short15_human_fpr"] = round(float(np.mean(short15_human_probs >= t)), 4)
                best_metrics["val_short40_human_fpr"] = round(float(np.mean(short40_human_probs >= t)), 4)

    return best_threshold, best_metrics


def summarize_group(probs, threshold):
    """Compute count, flagged count, flagged share/recall, and mean score for a group."""
    total = len(probs)
    if total == 0:
        return {"count": 0, "flagged": 0, "rate": 0.0, "avg_score": 0.0}
    flagged = int(np.sum(probs >= threshold))
    return {
        "count": int(total),
        "flagged": flagged,
        "rate": round(flagged / total, 4),
        "avg_score": round(float(np.mean(probs)), 4),
    }


def compute_recall_breakdown(records, probs, threshold, field_name):
    """Group positive examples by a metadata field and compute flagged count, recall, and avg score."""
    groups = {}
    for rec, score in zip(records, probs):
        if rec.get("label", 1) != 1:
            continue
        key = str(rec.get(field_name))
        if key not in groups:
            groups[key] = []
        groups[key].append(float(score))

    summary = {}
    for key in sorted(groups.keys()):
        scores = np.array(groups[key], dtype=float)
        stats = summarize_group(scores, threshold)
        summary[key] = {
            "count": stats["count"],
            "flagged": stats["flagged"],
            "recall": stats["rate"],
            "avg_score": stats["avg_score"],
        }
    return summary


def compute_oov_rate(vectorizer, texts):
    """Compute average OOV word rate using TfidfVectorizer's exact preprocessor and tokenizer."""
    vocab = vectorizer.vocabulary_
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    rates = []
    for text in texts:
        tokens = tokenize(preprocess(text or ""))
        if len(tokens) == 0:
            continue
        oov = 0
        for tok in tokens:
            if tok not in vocab:
                oov += 1
        rates.append(oov / len(tokens))
    if len(rates) == 0:
        return 0.0
    return round(float(np.mean(rates)), 4)


def explain_text_prediction(pipe, text, top_k=5):
    """Return top positive (AI-leaning) and negative (human-leaning) TF-IDF terms in one text."""
    vectorizer = pipe.named_steps["tfidf"]
    classifier = pipe.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

    vec = vectorizer.transform([text])
    indices = vec.indices
    values = vec.data

    positive_terms = []
    negative_terms = []
    for idx, tfidf_val in zip(indices, values):
        contrib = float(tfidf_val * coefs[idx])
        term = str(feature_names[idx])
        if contrib > 0:
            positive_terms.append((term, round(contrib, 4)))
        elif contrib < 0:
            negative_terms.append((term, round(contrib, 4)))

    positive_terms.sort(key=lambda item: item[1], reverse=True)
    negative_terms.sort(key=lambda item: item[1])

    return {
        "ai_leaning_terms": positive_terms[:top_k],
        "human_leaning_terms": negative_terms[:top_k],
    }


def evaluate_mixset_transfer(pipe, threshold):
    """Evaluate the frozen Wikipedia text model on ONE-Lab/MixSet with genre caveats and paired deltas."""
    print("\nStep 6: Running external zero-shot transfer evaluation on ONE-Lab/MixSet...")
    train_path = hf_hub_download(repo_id="ONE-Lab/MixSet", filename="Mixset_train.json", repo_type="dataset")
    test_path = hf_hub_download(repo_id="ONE-Lab/MixSet", filename="Mixset_test.json", repo_type="dataset")

    with open(train_path, "r", encoding="utf-8") as f:
        mix_train_rows = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        mix_test_rows = json.load(f)

    # Zero-shot external evaluation: model was NEVER trained on MixSet, so we pool
    # Mixset_train + Mixset_test for statistical power AND report Mixset_test alone below.
    mix_rows = mix_train_rows + mix_test_rows

    ai_rewrite_cats = {
        "2llama_complete",
        "2llama_polish_sentence",
        "2llama_polish_token",
        "2llama_rewrite",
        "gpt4_complete",
        "gpt4_polish_sentence",
        "gpt4_polish_token",
        "gpt4_rewrite",
    }
    human_revised_ai_cats = {"MGT_polish_token", "MGT_polish_sentence"}
    llm_humanize_cats = {"2llama_humanize", "gpt4_humanize"}

    # 1. Deduplicated pure human originals (HWT) across the 6 non-Wikipedia genres
    seen_hwt = set()
    hwt_texts = []
    hwt_genres = []
    for row in mix_rows:
        if row["mixset_category"] not in ai_rewrite_cats:
            continue
        cleaned, _ = clean_corpus_text(row["original"], is_ai=False)
        if not cleaned or cleaned in seen_hwt:
            continue
        seen_hwt.add(cleaned)
        hwt_texts.append(cleaned)
        hwt_genres.append(row["category"])

    hwt_probs = pipe.predict_proba(hwt_texts)[:, 1]
    hwt_summary = summarize_group(hwt_probs, threshold)

    # Slice the already-computed hwt_probs by genre (no redundant second predict_proba pass)
    hwt_genre_breakdown = {}
    for genre in sorted(set(hwt_genres)):
        g_scores = np.array([p for g, p in zip(hwt_genres, hwt_probs) if g == genre], dtype=float)
        gs = summarize_group(g_scores, threshold)
        hwt_genre_breakdown[genre] = {
            "count": gs["count"],
            "flagged": gs["flagged"],
            "fpr": gs["rate"],
            "avg_score": gs["avg_score"],
        }

    # 2. Direct AI rewrites of those exact same 6-genre human texts
    direct_ai_texts = []
    direct_ai_cats = []
    for row in mix_rows:
        if row["mixset_category"] in ai_rewrite_cats:
            cleaned, _ = clean_corpus_text(row["revised"], is_ai=False)
            direct_ai_texts.append(cleaned)
            direct_ai_cats.append(row["mixset_category"])

    direct_ai_probs = pipe.predict_proba(direct_ai_texts)[:, 1]
    direct_summary = summarize_group(direct_ai_probs, threshold)
    direct_auc = float(
        roc_auc_score(
            [0] * len(hwt_probs) + [1] * len(direct_ai_probs),
            np.concatenate([hwt_probs, direct_ai_probs]),
        )
    )

    direct_by_cat = {}
    for cat_name in sorted(ai_rewrite_cats):
        cat_scores = np.array([p for c, p in zip(direct_ai_cats, direct_ai_probs) if c == cat_name], dtype=float)
        cs = summarize_group(cat_scores, threshold)
        direct_by_cat[cat_name] = {
            "count": cs["count"],
            "flagged": cs["flagged"],
            "recall": cs["rate"],
            "avg_score": cs["avg_score"],
        }

    # 3. Pure AI drafts (MGT originals before human revision, deduplicated)
    seen_mgt = set()
    mgt_orig_texts = []
    for row in mix_rows:
        if row["mixset_category"] in human_revised_ai_cats:
            cleaned, _ = clean_corpus_text(row["original"], is_ai=False)
            if not cleaned or cleaned in seen_mgt:
                continue
            seen_mgt.add(cleaned)
            mgt_orig_texts.append(cleaned)

    mgt_orig_probs = pipe.predict_proba(mgt_orig_texts)[:, 1]
    mgt_orig_summary = summarize_group(mgt_orig_probs, threshold)
    mgt_orig_auc_cross_genre = float(
        roc_auc_score(
            [0] * len(hwt_probs) + [1] * len(mgt_orig_probs),
            np.concatenate([hwt_probs, mgt_orig_probs]),
        )
    )

    # 4. Human-revised AI drafts (MGT_polish_token and MGT_polish_sentence), deduplicated
    raw_hu_rev_count = 0
    seen_hu_rev_pairs = set()
    hu_rev_items = []
    for row in mix_rows:
        if row["mixset_category"] not in human_revised_ai_cats:
            continue
        raw_hu_rev_count += 1
        orig_clean, _ = clean_corpus_text(row["original"], is_ai=False)
        rev_clean, _ = clean_corpus_text(row["revised"], is_ai=False)
        dedup_key = (row["mixset_category"], orig_clean, rev_clean)
        if dedup_key in seen_hu_rev_pairs:
            continue
        seen_hu_rev_pairs.add(dedup_key)
        hu_rev_items.append({
            "id": str(row.get("id")),
            "mixset_category": row["mixset_category"],
            "genre": row["category"],
            "changed": orig_clean != rev_clean,
            "orig_text": orig_clean,
            "rev_text": rev_clean,
            "original_preview": orig_clean[:280],
            "revised_preview": rev_clean[:280],
        })

    hu_orig_texts = [item["orig_text"] for item in hu_rev_items]
    hu_rev_texts = [item["rev_text"] for item in hu_rev_items]
    hu_orig_probs = pipe.predict_proba(hu_orig_texts)[:, 1]
    hu_rev_probs = pipe.predict_proba(hu_rev_texts)[:, 1]

    hu_rev_summary = summarize_group(hu_rev_probs, threshold)
    hu_rev_auc_cross_genre = float(
        roc_auc_score(
            [0] * len(hwt_probs) + [1] * len(hu_rev_probs),
            np.concatenate([hwt_probs, hu_rev_probs]),
        )
    )

    # Paired before -> after human-revision deltas (changed pairs only)
    changed_orig_scores = []
    changed_rev_scores = []
    hu_rev_by_cat = {}
    scored_hu_rev_items = []

    for item, orig_s, rev_s in zip(hu_rev_items, hu_orig_probs, hu_rev_probs):
        orig_f = float(orig_s)
        rev_f = float(rev_s)
        cat = item["mixset_category"]
        if cat not in hu_rev_by_cat:
            hu_rev_by_cat[cat] = {"orig": [], "rev": [], "changed_deltas": []}
        hu_rev_by_cat[cat]["orig"].append(orig_f)
        hu_rev_by_cat[cat]["rev"].append(rev_f)
        if item["changed"]:
            changed_orig_scores.append(orig_f)
            changed_rev_scores.append(rev_f)
            hu_rev_by_cat[cat]["changed_deltas"].append(rev_f - orig_f)
        scored_hu_rev_items.append((rev_f, orig_f, item))

    changed_orig_arr = np.array(changed_orig_scores, dtype=float)
    changed_rev_arr = np.array(changed_rev_scores, dtype=float)
    changed_deltas = changed_rev_arr - changed_orig_arr
    changed_rev_summary = summarize_group(changed_rev_arr, threshold)
    changed_orig_summary = summarize_group(changed_orig_arr, threshold)

    hu_rev_cat_summary = {}
    for cat in sorted(hu_rev_by_cat.keys()):
        r_arr = np.array(hu_rev_by_cat[cat]["rev"], dtype=float)
        o_arr = np.array(hu_rev_by_cat[cat]["orig"], dtype=float)
        d_arr = np.array(hu_rev_by_cat[cat]["changed_deltas"], dtype=float)
        rs = summarize_group(r_arr, threshold)
        os_ = summarize_group(o_arr, threshold)
        hu_rev_cat_summary[cat] = {
            "unique_count": rs["count"],
            "orig_recall": os_["rate"],
            "rev_recall": rs["rate"],
            "orig_avg_score": os_["avg_score"],
            "rev_avg_score": rs["avg_score"],
            "changed_count": int(len(d_arr)),
            "mean_score_delta": round(float(np.mean(d_arr)), 4) if len(d_arr) > 0 else 0.0,
            "pct_decreased": round(float(np.mean(d_arr < 0)), 4) if len(d_arr) > 0 else 0.0,
            "pct_increased": round(float(np.mean(d_arr > 0)), 4) if len(d_arr) > 0 else 0.0,
        }

    # Save 3 lowest-scoring changed human-revised AI examples for README §05 inspection
    scored_hu_rev_items.sort(key=lambda triple: triple[0])
    low_scoring_examples = []
    for rev_f, orig_f, item in scored_hu_rev_items:
        if not item["changed"]:
            continue
        low_scoring_examples.append({
            "id": item["id"],
            "mixset_category": item["mixset_category"],
            "genre": item["genre"],
            "orig_ai_score": round(orig_f, 4),
            "ai_score": round(rev_f, 4),
            "score_delta": round(rev_f - orig_f, 4),
            "original_preview": item["original_preview"],
            "revised_preview": item["revised_preview"],
            "explanation": explain_text_prediction(pipe, item["rev_text"], top_k=5),
        })
        if len(low_scoring_examples) >= 3:
            break

    # 5. Optional note on LLM-humanized AI drafts (2llama_humanize / gpt4_humanize)
    llm_hu_texts = []
    for row in mix_rows:
        if row["mixset_category"] in llm_humanize_cats:
            cleaned, _ = clean_corpus_text(row["revised"], is_ai=False)
            llm_hu_texts.append(cleaned)
    llm_hu_probs = pipe.predict_proba(llm_hu_texts)[:, 1]
    llm_hu_summary = summarize_group(llm_hu_probs, threshold)

    # 6. Sanity check on official Mixset_test.json alone (speech + TruthfulQA_LLMs)
    seen_test_hwt = set()
    test_hwt_texts = []
    test_direct_texts = []
    test_hurev_texts = []
    for row in mix_test_rows:
        cat = row["mixset_category"]
        if cat in ai_rewrite_cats:
            orig_c, _ = clean_corpus_text(row["original"], is_ai=False)
            rev_c, _ = clean_corpus_text(row["revised"], is_ai=False)
            if orig_c and orig_c not in seen_test_hwt:
                seen_test_hwt.add(orig_c)
                test_hwt_texts.append(orig_c)
            test_direct_texts.append(rev_c)
        elif cat in human_revised_ai_cats:
            rev_c, _ = clean_corpus_text(row["revised"], is_ai=False)
            test_hurev_texts.append(rev_c)

    test_hwt_s = summarize_group(pipe.predict_proba(test_hwt_texts)[:, 1], threshold)
    test_direct_s = summarize_group(pipe.predict_proba(test_direct_texts)[:, 1], threshold)
    test_hurev_s = summarize_group(pipe.predict_proba(test_hurev_texts)[:, 1], threshold)

    return {
        "corpus_note": (
            "Zero-shot external evaluation pooling Mixset_train.json (3,000 rows) and "
            "Mixset_test.json (600 rows) because the model was NEVER trained on MixSet "
            "(Mixset_test-only sanity check is also reported). MixSet covers non-Wikipedia "
            "genres (blogs, emails, game reviews, news, paper abstracts, speeches, and QA "
            "LLM outputs), so corpus and genre differences limit what can be attributed to "
            "human revision alone."
        ),
        "pure_human_hwt": {
            "count": hwt_summary["count"],
            "flagged": hwt_summary["flagged"],
            "fpr": hwt_summary["rate"],
            "avg_score": hwt_summary["avg_score"],
            "by_genre": hwt_genre_breakdown,
        },
        "direct_ai_rewrites": {
            "count": direct_summary["count"],
            "flagged": direct_summary["flagged"],
            "recall": direct_summary["rate"],
            "avg_score": direct_summary["avg_score"],
            "roc_auc_vs_mixset_hwt": round(direct_auc, 4),
            "by_category": direct_by_cat,
        },
        "pure_mgt_before_human_revision": {
            "count": mgt_orig_summary["count"],
            "flagged": mgt_orig_summary["flagged"],
            "recall": mgt_orig_summary["rate"],
            "avg_score": mgt_orig_summary["avg_score"],
            "cross_genre_auc_vs_mixset_hwt": round(mgt_orig_auc_cross_genre, 4),
            "genres": ["NarrativeQA_LLMs", "SQuAD1_LLMs", "TruthfulQA_LLMs"],
        },
        "human_revised_ai": {
            "raw_count": raw_hu_rev_count,
            "unique_count": hu_rev_summary["count"],
            "duplicates_removed": raw_hu_rev_count - hu_rev_summary["count"],
            "flagged": hu_rev_summary["flagged"],
            "recall": hu_rev_summary["rate"],
            "avg_score": hu_rev_summary["avg_score"],
            "cross_genre_auc_vs_mixset_hwt": round(hu_rev_auc_cross_genre, 4),
            "genre_mismatch_warning": (
                "MGT_polish_* rows come from QA genres (NarrativeQA/SQuAD1/TruthfulQA) "
                "which have 0 genre overlap with pure_human_hwt (blogs/news/speeches/etc.). "
                "Compare paired before->after deltas and pure_mgt_before_human_revision "
                "rather than treating cross_genre_auc_vs_mixset_hwt as a same-genre AUC."
            ),
            "paired_changed_only": {
                "count": changed_rev_summary["count"],
                "orig_recall": changed_orig_summary["rate"],
                "rev_recall": changed_rev_summary["rate"],
                "orig_avg_score": changed_orig_summary["avg_score"],
                "rev_avg_score": changed_rev_summary["avg_score"],
                "mean_score_delta": round(float(np.mean(changed_deltas)), 4) if len(changed_deltas) > 0 else 0.0,
                "pct_decreased": round(float(np.mean(changed_deltas < 0)), 4) if len(changed_deltas) > 0 else 0.0,
                "pct_increased": round(float(np.mean(changed_deltas > 0)), 4) if len(changed_deltas) > 0 else 0.0,
            },
            "by_category": hu_rev_cat_summary,
            "lowest_scoring_examples": low_scoring_examples,
        },
        "llm_humanized_ai_note": {
            "categories": sorted(llm_humanize_cats),
            "count": llm_hu_summary["count"],
            "flagged": llm_hu_summary["flagged"],
            "flagged_share": llm_hu_summary["rate"],
            "avg_score": llm_hu_summary["avg_score"],
        },
        "mixset_test_only_check": {
            "hwt_count": test_hwt_s["count"],
            "hwt_fpr": test_hwt_s["rate"],
            "direct_ai_count": test_direct_s["count"],
            "direct_ai_recall": test_direct_s["rate"],
            "human_revised_ai_count": test_hurev_s["count"],
            "human_revised_ai_recall": test_hurev_s["rate"],
        },
    }


def main():
    human_by_pid, edits_by_pid, generated_by_pid, cleaning_stats = load_gen_wikipedia()
    print(
        f"Loaded GEN Wikipedia: {len(human_by_pid)} human passages, "
        f"{cleaning_stats['ai_edited_kept']} clean ai_edited passages "
        f"across {len(edits_by_pid)} prompt_ids "
        f"(stripped CoT on {cleaning_stats['ai_edited_cot_stripped']}, "
        f"dropped {cleaning_stats['ai_edited_truncated_cot_dropped']} truncated CoT + "
        f"{cleaning_stats['ai_edited_empty_or_short_dropped']} empty/short rows, "
        f"stripped {cleaning_stats['human_footers_stripped']} human footers)."
    )

    # Step 2: Group-aware 70/15/15 split by prompt_id (stratified across paired vs human-only)
    print("\nStep 2: Creating group-aware 70/15/15 split by prompt_id...")
    paired_pids = sorted(edits_by_pid.keys())
    human_only_pids = sorted(set(human_by_pid.keys()) - set(paired_pids))

    p_train, p_val, p_test = split_ids_70_15_15(paired_pids, seed=RANDOM_SEED)
    h_train, h_val, h_test = split_ids_70_15_15(human_only_pids, seed=RANDOM_SEED + 1)

    train_pids = p_train | h_train
    val_pids = p_val | h_val
    test_pids = p_test | h_test

    # Guardrail: guarantee zero prompt_id leakage across splits
    assert len(train_pids & val_pids) == 0, "prompt_id leaked between train and val!"
    assert len(train_pids & test_pids) == 0, "prompt_id leaked between train and test!"
    assert len(val_pids & test_pids) == 0, "prompt_id leaked between val and test!"

    # Train strictly on exact 1:1 length-matched paired prompt_ids + symmetric short windows
    X_train, y_train, train_stats = build_length_matched_training(
        p_train, human_by_pid, edits_by_pid, seed=RANDOM_SEED
    )
    X_val, y_val, _ = build_eval_split(val_pids, human_by_pid, edits_by_pid, seed=RANDOM_SEED + 10)
    X_test, y_test, test_records = build_eval_split(test_pids, human_by_pid, edits_by_pid, seed=RANDOM_SEED + 20)

    # Short human validation slices (15w and 40w) to guarantee short-diff FPR control during tuning
    val_human_texts = [t for t, lbl in zip(X_val, y_val) if lbl == 0]
    val_short15_human = slice_texts_to_words(val_human_texts, 15)
    val_short40_human = slice_texts_to_words(val_human_texts, 40)

    print(
        f"Splits ready (0 prompt_id overlap): "
        f"train={len(y_train)} (1:1 length-matched: {train_stats['full_length_matched_pairs']} full pairs + "
        f"{train_stats['short_window_pairs']} short-window pairs across {len(p_train)} paired prompt_ids), "
        f"val={len(y_val)} (human={int(np.sum(y_val == 0))}, ai={int(np.sum(y_val == 1))}), "
        f"test={len(y_test)} (human={int(np.sum(y_test == 0))}, ai={int(np.sum(y_test == 1))})"
    )

    # Step 3: Fit TF-IDF ONCE, then tune Logistic Regression C and frozen threshold on validation
    print("\nStep 3: Fitting TF-IDF vectorizer once and tuning C + threshold on validation...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=30000,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_val_short15_vec = vectorizer.transform(val_short15_human)
    X_val_short40_vec = vectorizer.transform(val_short40_human)

    candidate_c_values = [0.25, 0.5, 1.0, 2.0, 4.0]
    best_clf = None
    best_c = None
    frozen_threshold = 0.50
    best_val_metrics = None

    for c_val in candidate_c_values:
        clf = LogisticRegression(
            max_iter=1000,
            C=c_val,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
        clf.fit(X_train_vec, y_train)
        val_probs = clf.predict_proba(X_val_vec)[:, 1]
        s15_probs = clf.predict_proba(X_val_short15_vec)[:, 1]
        s40_probs = clf.predict_proba(X_val_short40_vec)[:, 1]

        cand_t, cand_metrics = select_validation_threshold(
            y_val, val_probs, s15_probs, s40_probs, max_fpr=0.10
        )
        print(
            f"  C={c_val:<4}: val AUC={cand_metrics['roc_auc']:.4f}, "
            f"val F1={cand_metrics['f1']:.4f}, val FPR={cand_metrics['fpr']:.4f}, "
            f"val 15w-FPR={cand_metrics['val_short15_human_fpr']:.4f}, "
            f"val 40w-FPR={cand_metrics['val_short40_human_fpr']:.4f}, "
            f"Brier={cand_metrics['brier_score']:.4f} @ thr={cand_t:.2f}"
        )

        if best_val_metrics is None or cand_metrics["f1"] > best_val_metrics["f1"]:
            best_clf = clf
            best_c = c_val
            frozen_threshold = cand_t
            best_val_metrics = cand_metrics

    best_pipe = Pipeline([("tfidf", vectorizer), ("clf", best_clf)])
    intercept_val = round(float(best_clf.intercept_[0]), 4)
    print(
        f"Selected C={best_c}, intercept={intercept_val}, "
        f"and FROZEN threshold={frozen_threshold:.2f} (val full/15w/40w FPR <= 0.10)."
    )

    # Step 4: Evaluate on held-out GEN Wikipedia test set
    print("\nStep 4: Evaluating frozen model on held-out GEN Wikipedia test set...")
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_overall = compute_binary_metrics(y_test, test_probs, frozen_threshold)
    test_ci = cluster_bootstrap_ci(y_test, test_probs, test_records, frozen_threshold, n_boot=1000, seed=RANDOM_SEED)

    # Exact 1:1 paired test check (30 paired human vs 30 1-per-pid AI edits)
    paired_idx = []
    seen_ai_pid = set()
    for idx, rec in enumerate(test_records):
        if rec["prompt_id"] in p_test:
            if rec["label"] == 0:
                paired_idx.append(idx)
            elif rec["prompt_id"] not in seen_ai_pid:
                seen_ai_pid.add(rec["prompt_id"])
                paired_idx.append(idx)
    paired_1to1_metrics = compute_binary_metrics(
        y_test[paired_idx], test_probs[paired_idx], frozen_threshold
    )

    # Compute full-article edit size band vs human seed (clearly separated from snippet length)
    for rec, text in zip(test_records, X_test):
        if rec["label"] == 1:
            human_seed = human_by_pid[rec["prompt_id"]]["text"]
            diff_feats = extract_diff_features(human_seed, text, clean_input=False)
            rec["article_edit_size_band"] = diff_feats["size_band"] or "<8"

    test_by_target_ratio = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "target_ratio")
    test_by_ratio_bin = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "edit_ratio_bin")
    test_by_article_band = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "article_edit_size_band")
    test_by_category = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "edit_category")
    test_by_model = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "model")

    # Held-out short-snippet Wikipedia evaluation (15w = 8-24 band, 40w = 25-74 band, 75w = 75+ band)
    test_human_texts = [t for t, lbl in zip(X_test, y_test) if lbl == 0]
    test_ai_texts = [t for t, lbl in zip(X_test, y_test) if lbl == 1]
    short_snippet_eval = {}
    for w_len, band_label in [(15, "8–24"), (40, "25–74"), (75, "75+")]:
        h_slice = slice_texts_to_words(test_human_texts, w_len)
        a_slice = slice_texts_to_words(test_ai_texts, w_len)
        h_p = best_pipe.predict_proba(h_slice)[:, 1]
        a_p = best_pipe.predict_proba(a_slice)[:, 1]
        y_s = np.array([0] * len(h_p) + [1] * len(a_p), dtype=int)
        p_s = np.concatenate([h_p, a_p])
        m_s = compute_binary_metrics(y_s, p_s, frozen_threshold)
        short_snippet_eval[f"{w_len}_words"] = {
            "live_size_band": band_label,
            "n_human": m_s["n_human"],
            "n_ai": m_s["n_ai"],
            "human_fpr": m_s["fpr"],
            "ai_recall": m_s["recall"],
            "precision": m_s["precision"],
            "roc_auc": m_s["roc_auc"],
            "human_avg_score": round(float(np.mean(h_p)), 4),
            "ai_avg_score": round(float(np.mean(a_p)), 4),
        }

    print(
        f"GEN Test (150 human, 270 ai_edited, n={test_overall['n_total']}): "
        f"AUC={test_overall['roc_auc']:.4f} {test_ci['roc_auc_95ci']} | "
        f"P={test_overall['precision']:.4f} | R={test_overall['recall']:.4f} {test_ci['recall_95ci']} | "
        f"F1={test_overall['f1']:.4f} | FPR={test_overall['fpr']:.4f} {test_ci['fpr_95ci']} | "
        f"Brier={test_overall['brier_score']:.4f} | ECE={test_overall['ece_10bin']:.4f}"
    )
    for key in ("15_words", "40_words", "75_words"):
        se = short_snippet_eval[key]
        print(
            f"  Short-snippet {key:8s} ({se['live_size_band']:5s}): "
            f"Human FPR={se['human_fpr']:.4f} (avg={se['human_avg_score']:.4f}), "
            f"AI Recall={se['ai_recall']:.4f}, AUC={se['roc_auc']:.4f}"
        )

    # Full held-out recall breakdown across ALL clean edits of the 30 test prompt_ids
    full_test_edit_texts = []
    full_test_edit_records = []
    for pid in sorted(p_test):
        for edit_row in edits_by_pid[pid]:
            full_test_edit_texts.append(edit_row["text"])
            full_test_edit_records.append({
                "label": 1,
                "target_ratio": edit_row["target_ratio"],
                "edit_ratio_bin": edit_row["edit_ratio_bin"],
                "edit_category": edit_row["edit_category"],
                "model": edit_row["model"],
            })
    full_test_edit_probs = best_pipe.predict_proba(full_test_edit_texts)[:, 1]
    full_stats = summarize_group(full_test_edit_probs, frozen_threshold)
    full_heldout_edits = {
        "count": full_stats["count"],
        "flagged": full_stats["flagged"],
        "recall": full_stats["rate"],
        "avg_score": full_stats["avg_score"],
        "by_target_ratio": compute_recall_breakdown(
            full_test_edit_records, full_test_edit_probs, frozen_threshold, "target_ratio"
        ),
        "by_edit_ratio_bin": compute_recall_breakdown(
            full_test_edit_records, full_test_edit_probs, frozen_threshold, "edit_ratio_bin"
        ),
        "by_edit_category": compute_recall_breakdown(
            full_test_edit_records, full_test_edit_probs, frozen_threshold, "edit_category"
        ),
        "by_model": compute_recall_breakdown(
            full_test_edit_records, full_test_edit_probs, frozen_threshold, "model"
        ),
    }

    # Optional comparison on held-out GEN ai_generated (same 150 test prompt_ids)
    test_gen_texts = []
    for pid in sorted(test_pids):
        if pid in generated_by_pid:
            for gen_row in generated_by_pid[pid]:
                test_gen_texts.append(gen_row["text"])
    test_gen_probs = best_pipe.predict_proba(test_gen_texts)[:, 1]
    test_gen_stats = summarize_group(test_gen_probs, frozen_threshold)
    test_human_probs = test_probs[y_test == 0]
    gen_vs_human_auc = float(
        roc_auc_score(
            [0] * len(test_human_probs) + [1] * len(test_gen_probs),
            np.concatenate([test_human_probs, test_gen_probs]),
        )
    )
    ai_generated_comparison = {
        "count": test_gen_stats["count"],
        "flagged": test_gen_stats["flagged"],
        "recall": test_gen_stats["rate"],
        "avg_score": test_gen_stats["avg_score"],
        "roc_auc_vs_test_human": round(gen_vs_human_auc, 4),
    }

    # Step 5: Extract top model terms and reference drift baseline stats
    print("\nStep 5: Extracting top contributing terms and drift baseline stats...")
    feature_names = vectorizer.get_feature_names_out()
    coefs = best_clf.coef_[0]

    top_ai_idx = np.argsort(coefs)[-20:][::-1]
    top_human_idx = np.argsort(coefs)[:20]

    top_ai_terms = []
    for idx in top_ai_idx:
        top_ai_terms.append({"term": str(feature_names[idx]), "weight": round(float(coefs[idx]), 4)})

    top_human_terms = []
    for idx in top_human_idx:
        top_human_terms.append({"term": str(feature_names[idx]), "weight": round(float(coefs[idx]), 4)})

    test_ai_probs = test_probs[y_test == 1]

    def summarize_scores(arr):
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    drift_baseline = {
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "oov_tokenizer": "TfidfVectorizer.build_tokenizer() (matches ml/scorer.py)",
        "gen_test_oov_rate": compute_oov_rate(vectorizer, X_test),
        "gen_test_human_oov_rate": compute_oov_rate(vectorizer, test_human_texts),
        "gen_test_human_scores": summarize_scores(test_human_probs),
        "gen_test_ai_scores": summarize_scores(test_ai_probs),
        "gen_test_combined_scores": summarize_scores(test_probs),
    }

    # Step 6: External transfer evaluation on ONE-Lab/MixSet
    mixset_results = evaluate_mixset_transfer(best_pipe, frozen_threshold)
    paired_ms = mixset_results["human_revised_ai"]["paired_changed_only"]
    print(
        f"MixSet Transfer @ frozen threshold={frozen_threshold:.2f}: "
        f"Pure Human FPR={mixset_results['pure_human_hwt']['fpr']:.4f} "
        f"(avg={mixset_results['pure_human_hwt']['avg_score']:.4f}) | "
        f"Direct AI Recall={mixset_results['direct_ai_rewrites']['recall']:.4f} "
        f"(AUC={mixset_results['direct_ai_rewrites']['roc_auc_vs_mixset_hwt']:.4f}) | "
        f"Human-Revised AI Recall={mixset_results['human_revised_ai']['recall']:.4f} "
        f"(paired delta={paired_ms['mean_score_delta']:+.4f})"
    )

    # Step 7: Save scikit-learn Pipeline, portable pure-Python model, and metadata
    print("\nStep 7: Saving model artifacts and metadata...")
    joblib.dump(best_pipe, MODEL_OUT_PATH, compress=3)
    export_portable_model(best_pipe, PORTABLE_OUT_PATH, MODEL_VERSION, frozen_threshold)

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": RANDOM_SEED,
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "pipeline_config": {
            "training_scheme": "Exact 1:1 length-matched paired Wikipedia passages + symmetric short windows (15/30/50/75 words)",
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)",
            "classifier": f"LogisticRegression(max_iter=1000, C={best_c}, class_weight='balanced')",
            "selected_c": best_c,
            "intercept": intercept_val,
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "frozen_threshold": frozen_threshold,
        "threshold_selection_rule": (
            "Maximize validation F1 subject to full-passage FPR <= 0.10 AND "
            "15-word / 40-word Wikipedia human snippet FPR <= 0.10"
        ),
        "dataset_cleaning": cleaning_stats,
        "splits": {
            "strategy": "Group-aware 70/15/15 split by prompt_id; training uses paired prompt_ids only (1:1 length-matched)",
            "disjoint_prompt_ids": True,
            "train_prompt_ids_list": sorted(p_train),
            "val_prompt_ids_list": sorted(val_pids),
            "test_prompt_ids_list": sorted(test_pids),
            "train_summary": train_stats,
            "val_rows": {"human": int(np.sum(y_val == 0)), "ai_edited": int(np.sum(y_val == 1))},
            "test_rows": {"human": int(np.sum(y_test == 0)), "ai_edited": int(np.sum(y_test == 1))},
        },
        "gen_validation": best_val_metrics,
        "gen_test": {
            "overall": test_overall,
            "cluster_bootstrap_95ci": test_ci,
            "paired_1to1_subset": paired_1to1_metrics,
            "short_snippet_eval": short_snippet_eval,
            "by_target_ratio": test_by_target_ratio,
            "by_edit_ratio_bin": test_by_ratio_bin,
            "by_article_edit_size_band": test_by_article_band,
            "by_edit_category": test_by_category,
            "by_model": test_by_model,
            "all_heldout_ai_edited": full_heldout_edits,
            "ai_generated_comparison": ai_generated_comparison,
        },
        "mixset_transfer": mixset_results,
        "top_features": {
            "ai_leaning": top_ai_terms,
            "human_leaning": top_human_terms,
        },
        "drift_baseline": drift_baseline,
    }

    with open(METADATA_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write("\n")

    joblib_kb = round(os.path.getsize(MODEL_OUT_PATH) / 1024.0, 1)
    portable_kb = round(os.path.getsize(PORTABLE_OUT_PATH) / 1024.0, 1)
    print(f"Saved joblib  : {MODEL_OUT_PATH} ({joblib_kb} KB)")
    print(f"Saved portable: {PORTABLE_OUT_PATH} ({portable_kb} KB)")
    print(f"Saved metadata: {METADATA_OUT_PATH}")
    print("\nTop 10 AI-leaning terms   :", [item["term"] for item in top_ai_terms[:10]])
    print("Top 10 Human-leaning terms:", [item["term"] for item in top_human_terms[:10]])


if __name__ == "__main__":
    main()
