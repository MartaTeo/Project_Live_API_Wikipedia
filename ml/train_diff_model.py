"""
Track B Diff Model for The Edit Between (cs928346/WETBench English neutrality subset).

Trains a paired before-vs-after revision classifier comparing human Wikipedia
neutrality edits (mWNC/mwnc_en_paragraphs.jsonl) against aligned LLM neutrality
edits from 4 generators (gemini, gpt, mistral, qwen) on the exact same biased
source paragraphs.

Combines:
  - 13 clean, non-collinear structural diff features from ml/preprocessing.py
    (length, log_length_ratio, word/char/sentence deltas, added/removed words,
    added_ratio, word_jaccard, sequence_similarity), standardized with StandardScaler.
  - Added-words TF-IDF (only the tokens actually inserted in the revision, preventing
    unchanged background topic memorization).

Also reports cleanly on the exact same held-out WETBench test split:
  - Structural-only ablation (13 diff geometry features without text)
  - Track A text-only zero-shot comparison (ml/ai_detector_portable.json.gz)
  - Within-size-band metrics (<8, 8-24, 25-74, 75+) and per-LLM recall across all 4 models
  - Cluster-bootstrap 95% CIs by base Wikipedia revision ID, Brier score, and 10-bin ECE
  - External sentence-level neutrality check on WETBench tst_en_default (disjoint base revids)

Saves:
  - ml/diff_detector.joblib           (scikit-learn bundle: scaler, vectorizer, clf)
  - ml/diff_detector_portable.json.gz (pure-Python portable weights for Spark/Docker)
  - ml/diff_model_metadata.json       (frozen threshold, metrics, ablations, top features)

Run from the repository root:
    python3 ml/train_diff_model.py
"""

import json
import os
import platform
import random
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from huggingface_hub import hf_hub_download
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

# Let Python find ml/preprocessing.py and ml/scorer.py whether run from repo root or ml/
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import extract_added_removed_text, extract_diff_features, normalize_prose
from scorer import (
    DEFAULT_DIFF_JOBLIB_PATH,
    DEFAULT_DIFF_METADATA_PATH,
    DEFAULT_DIFF_PORTABLE_PATH,
    DIFF_FEATURE_COLS,
    export_portable_diff_model,
    load_detector,
)

RANDOM_SEED = 42
MODEL_VERSION = "diff-v1"
LLM_GENERATORS = ("gemini", "gpt", "mistral", "qwen")


def clean_wetbench_text(text):
    """Strip occasional markdown bold wrappers and normalize prose whitespace/punctuation."""
    if not text:
        return ""
    cleaned = text.replace("**", "")
    return normalize_prose(cleaned)


def split_ids_70_15_15(id_list, seed):
    """Shuffle group IDs and split into disjoint 70/15/15 sets."""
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


def load_wetbench_paragraphs():
    """Download/load aligned English neutrality paragraph edits (human + 4 LLMs)."""
    print("Step 1: Loading cs928346/WETBench English neutrality paragraph files...")
    mwnc_path = hf_hub_download(
        repo_id="cs928346/WETBench",
        filename="mWNC/mwnc_en_paragraphs.jsonl",
        repo_type="dataset",
    )

    # Key human records by (revid, trgt) so multiple edits sharing a revid align 100% exactly
    mwnc_src_by_key = {}
    with open(mwnc_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            mwnc_src_by_key[(row["revid"], row["trgt"])] = row["src"]

    cleaning_stats = {
        "mwnc_paragraph_rows": len(mwnc_src_by_key),
        "llm_rows_raw": 0,
        "llm_unmatched_key": 0,
        "llm_markdown_stripped": 0,
        "llm_empty_dropped": 0,
        "llm_zero_change_dropped": 0,
        "human_zero_change_dropped": 0,
        "aligned_llm_rows_kept": 0,
    }

    # Group aligned items by base Wikipedia revision ID (revid without paragraph suffix '_0')
    aligned_by_base = {}
    for gen_name in LLM_GENERATORS:
        mgt_path = hf_hub_download(
            repo_id="cs928346/WETBench",
            filename=f"mgt/tst_en_paragraphs_{gen_name}.jsonl",
            repo_type="dataset",
        )
        with open(mgt_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cleaning_stats["llm_rows_raw"] += 1

                join_key = (row["revid"], row["trgt"])
                if join_key not in mwnc_src_by_key:
                    cleaning_stats["llm_unmatched_key"] += 1
                    continue

                raw_mgt = row.get("mgt") or ""
                if "**" in raw_mgt:
                    cleaning_stats["llm_markdown_stripped"] += 1

                src_clean = clean_wetbench_text(mwnc_src_by_key[join_key])
                human_clean = clean_wetbench_text(row["trgt"])
                ai_clean = clean_wetbench_text(raw_mgt)

                if not ai_clean:
                    cleaning_stats["llm_empty_dropped"] += 1
                    continue

                base_revid = str(row["revid"]).split("_")[0]
                pair_key = (str(row["revid"]), src_clean, human_clean)
                if base_revid not in aligned_by_base:
                    aligned_by_base[base_revid] = {}
                if pair_key not in aligned_by_base[base_revid]:
                    aligned_by_base[base_revid][pair_key] = []
                aligned_by_base[base_revid][pair_key].append((gen_name, ai_clean))

    return aligned_by_base, cleaning_stats


def build_aligned_split(base_ids, aligned_by_base, seed, cleaning_stats=None):
    """Build an exact 1:1 aligned human-vs-LLM split from disjoint base Wikipedia revision IDs.

    Excludes zero-change pairs on BOTH sides (README §03) and samples 1 valid LLM edit
    per human neutrality edit so classes are exact 50/50 balanced across all 4 generators.
    """
    rng = random.Random(seed)
    struct_rows = []
    added_texts = []
    after_texts = []
    labels = []
    records = []

    for base_revid in sorted(base_ids):
        pairs_map = aligned_by_base[base_revid]
        for (revid, src_clean, human_clean) in sorted(pairs_map.keys()):
            human_feats = extract_diff_features(src_clean, human_clean, clean_input=False)
            if human_feats["is_zero_change"]:
                if cleaning_stats is not None:
                    cleaning_stats["human_zero_change_dropped"] += 1
                continue

            # Shuffle generator candidates and pick 1 valid non-zero-change LLM revision
            candidates = list(pairs_map[(revid, src_clean, human_clean)])
            rng.shuffle(candidates)
            chosen_ai = None
            for gen_name, ai_clean in candidates:
                ai_feats = extract_diff_features(src_clean, ai_clean, clean_input=False)
                if ai_feats["is_zero_change"]:
                    if cleaning_stats is not None:
                        cleaning_stats["llm_zero_change_dropped"] += 1
                    continue
                chosen_ai = (gen_name, ai_clean, ai_feats)
                break

            if chosen_ai is None:
                continue

            if cleaning_stats is not None:
                cleaning_stats["aligned_llm_rows_kept"] += 1

            gen_name, ai_clean, ai_feats = chosen_ai

            # Add exact paired human (0) and LLM (1) revisions on the same source paragraph
            pair_entries = [
                (0, "human", human_clean, human_feats),
                (1, gen_name, ai_clean, ai_feats),
            ]
            for label, actor_model, after_txt, feat_dict in pair_entries:
                added_str, _ = extract_added_removed_text(src_clean, after_txt)
                vec_row = [float(feat_dict[col]) for col in DIFF_FEATURE_COLS]
                struct_rows.append(vec_row)
                added_texts.append(added_str)
                after_texts.append(after_txt)
                labels.append(label)
                records.append({
                    "base_revid": base_revid,
                    "revid": revid,
                    "label": label,
                    "model": actor_model,
                    "size_band": feat_dict["size_band"] or "<8",
                    "removed_words": feat_dict["removed_words"],
                    "added_words": feat_dict["added_words"],
                    "sequence_similarity": feat_dict["sequence_similarity"],
                    "log_length_ratio": feat_dict["log_length_ratio"],
                })

    return (
        np.array(struct_rows, dtype=float),
        added_texts,
        after_texts,
        np.array(labels, dtype=int),
        records,
    )


def build_all_llm_test_pool(test_base_ids, aligned_by_base):
    """Collect ALL non-zero LLM revisions across all 4 generators on the held-out test revisions."""
    struct_rows = []
    added_texts = []
    records = []

    for base_revid in sorted(test_base_ids):
        pairs_map = aligned_by_base[base_revid]
        for (revid, src_clean, human_clean) in sorted(pairs_map.keys()):
            human_feats = extract_diff_features(src_clean, human_clean, clean_input=False)
            if human_feats["is_zero_change"]:
                continue
            for gen_name, ai_clean in pairs_map[(revid, src_clean, human_clean)]:
                ai_feats = extract_diff_features(src_clean, ai_clean, clean_input=False)
                if ai_feats["is_zero_change"]:
                    continue
                added_str, _ = extract_added_removed_text(src_clean, ai_clean)
                struct_rows.append([float(ai_feats[col]) for col in DIFF_FEATURE_COLS])
                added_texts.append(added_str)
                records.append({
                    "base_revid": base_revid,
                    "revid": revid,
                    "model": gen_name,
                    "size_band": ai_feats["size_band"] or "<8",
                })

    return np.array(struct_rows, dtype=float), added_texts, records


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
        ece += (count / total) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return round(float(ece), 4)


def compute_binary_metrics(y_true, probs, threshold, precomputed_auc=None):
    """Compute precision, recall, F1, FPR, ROC-AUC, Brier, ECE, and confusion counts."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    if precomputed_auc is not None:
        auc = float(precomputed_auc)
    elif len(np.unique(y_true)) >= 2:
        auc = float(roc_auc_score(y_true, probs))
    else:
        auc = None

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
        "roc_auc": round(auc, 4) if auc is not None else None,
        "brier_score": round(brier, 4),
        "ece_10bin": ece,
    }


def select_validation_threshold(y_val, val_probs, max_fpr=0.10):
    """Select frozen threshold on validation maximizing F1 subject to val FPR <= max_fpr."""
    val_auc = float(roc_auc_score(y_val, val_probs))
    best_t = 0.50
    best_f1 = -1.0
    best_metrics = None

    for step in range(10, 91):
        t = round(step / 100.0, 2)
        m = compute_binary_metrics(y_val, val_probs, t, precomputed_auc=val_auc)
        if m["fpr"] <= max_fpr and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = t
            best_metrics = m

    if best_metrics is None:
        for step in range(10, 91):
            t = round(step / 100.0, 2)
            m = compute_binary_metrics(y_val, val_probs, t, precomputed_auc=val_auc)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_t = t
                best_metrics = m

    return best_t, best_metrics


def cluster_bootstrap_ci(y_true, probs, records, threshold, n_boot=1000, seed=42):
    """Compute base_revid cluster-bootstrap 95% CIs for AUC, Recall, FPR, and F1."""
    clusters = {}
    for idx, rec in enumerate(records):
        cid = rec["base_revid"]
        if cid not in clusters:
            clusters[cid] = []
        clusters[cid].append(idx)

    cluster_ids = sorted(clusters.keys())
    rng = random.Random(seed)
    n_clusters = len(cluster_ids)

    aucs, recalls, fprs, f1s = [], [], [], []
    for _ in range(n_boot):
        picked = []
        for _c in range(n_clusters):
            cid = cluster_ids[rng.randrange(n_clusters)]
            picked.extend(clusters[cid])
        y_b = y_true[picked]
        p_b = probs[picked]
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


def evaluate_sentence_subset_transfer(scaler, vectorizer, clf, threshold, excluded_base_ids):
    """Zero-shot check on WETBench sentence-level neutrality edits (tst_en_default) excluding paragraph train/val revids."""
    print("\nStep 6: Checking zero-shot transfer on WETBench sentence-level neutrality edits (tst_en_default)...")
    mwnc_default_path = hf_hub_download(
        repo_id="cs928346/WETBench",
        filename="mWNC/mwnc_en.jsonl",
        repo_type="dataset",
    )

    # First gather needed (revid, trgt) keys from the 4 sentence-level LLM files so we only store matching rows
    needed_keys = set()
    llm_rows_by_key = {}
    for gen_name in LLM_GENERATORS:
        path = hf_hub_download(
            repo_id="cs928346/WETBench",
            filename=f"mgt/tst_en_default_{gen_name}.jsonl",
            repo_type="dataset",
        )
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                base_id = str(row["revid"]).split("_")[0]
                if base_id in excluded_base_ids:
                    continue
                key = (row["revid"], row["trgt"])
                needed_keys.add(key)
                if key not in llm_rows_by_key:
                    llm_rows_by_key[key] = []
                llm_rows_by_key[key].append((gen_name, clean_wetbench_text(row.get("mgt") or "")))

    src_by_key = {}
    with open(mwnc_default_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["revid"], row["trgt"])
            if key in needed_keys:
                src_by_key[key] = clean_wetbench_text(row["src"])

    # Sample up to 600 aligned 1:1 sentence pairs (1,200 rows) for a fast, deterministic transfer check
    rng = random.Random(RANDOM_SEED + 99)
    matched_keys = sorted(src_by_key.keys())
    rng.shuffle(matched_keys)

    struct_rows = []
    added_texts = []
    labels = []
    for key in matched_keys:
        if len(labels) >= 1200:
            break
        src_clean = src_by_key[key]
        human_clean = clean_wetbench_text(key[1])
        fh = extract_diff_features(src_clean, human_clean, clean_input=False)
        if fh["is_zero_change"]:
            continue

        cands = list(llm_rows_by_key[key])
        rng.shuffle(cands)
        chosen = None
        for gen_name, ai_clean in cands:
            if not ai_clean:
                continue
            fa = extract_diff_features(src_clean, ai_clean, clean_input=False)
            if not fa["is_zero_change"]:
                chosen = (ai_clean, fa)
                break
        if chosen is None:
            continue

        ai_clean, fa = chosen
        for lbl, aft, fd in [(0, human_clean, fh), (1, ai_clean, fa)]:
            add_s, _ = extract_added_removed_text(src_clean, aft)
            struct_rows.append([float(fd[c]) for c in DIFF_FEATURE_COLS])
            added_texts.append(add_s)
            labels.append(lbl)

    X_s = scaler.transform(np.array(struct_rows, dtype=float))
    X_t = vectorizer.transform(added_texts)
    probs = clf.predict_proba(hstack([csr_matrix(X_s), X_t]))[:, 1]
    metrics = compute_binary_metrics(np.array(labels, dtype=int), probs, threshold)
    metrics["note"] = (
        "Zero-shot sentence-level transfer check on WETBench tst_en_default "
        "(excluding all base_revids from paragraph train/val splits)."
    )
    return metrics


def main():
    aligned_by_base, cleaning_stats = load_wetbench_paragraphs()
    all_base_ids = sorted(aligned_by_base.keys())
    print(
        f"Loaded WETBench paragraphs: {len(all_base_ids)} unique base Wikipedia revisions, "
        f"{cleaning_stats['llm_rows_raw']} raw LLM rows across 4 generators "
        f"(dropped {cleaning_stats['llm_empty_dropped']} empty, "
        f"stripped markdown on {cleaning_stats['llm_markdown_stripped']})."
    )

    # Step 2: Strict group-aware 70/15/15 split by base Wikipedia revision ID
    print("\nStep 2: Creating group-aware 70/15/15 split by base_revid...")
    train_base_ids, val_base_ids, test_base_ids = split_ids_70_15_15(all_base_ids, seed=RANDOM_SEED)

    assert len(train_base_ids & val_base_ids) == 0, "base_revid leaked between train and val!"
    assert len(train_base_ids & test_base_ids) == 0, "base_revid leaked between train and test!"
    assert len(val_base_ids & test_base_ids) == 0, "base_revid leaked between val and test!"

    X_tr_num, tr_added, _, y_tr, _ = build_aligned_split(
        train_base_ids, aligned_by_base, seed=RANDOM_SEED, cleaning_stats=cleaning_stats
    )
    X_va_num, va_added, _, y_va, _ = build_aligned_split(
        val_base_ids, aligned_by_base, seed=RANDOM_SEED + 10, cleaning_stats=cleaning_stats
    )
    X_te_num, te_added, te_after, y_te, te_records = build_aligned_split(
        test_base_ids, aligned_by_base, seed=RANDOM_SEED + 20, cleaning_stats=cleaning_stats
    )

    print(
        f"1:1 aligned splits ready (0 base_revid overlap): "
        f"train={len(y_tr)} (human={int(np.sum(y_tr == 0))}, ai={int(np.sum(y_tr == 1))}), "
        f"val={len(y_va)} (human={int(np.sum(y_va == 0))}, ai={int(np.sum(y_va == 1))}), "
        f"test={len(y_te)} (human={int(np.sum(y_te == 0))}, ai={int(np.sum(y_te == 1))})"
    )

    # Step 3: Fit StandardScaler + Added-Words TF-IDF once, tune C & freeze threshold on validation
    print("\nStep 3: Training Track B Diff Model (13 structural features + added-words TF-IDF)...")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_num)
    X_va_scaled = scaler.transform(X_va_num)
    X_te_scaled = scaler.transform(X_te_num)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=10000,
        sublinear_tf=True,
    )
    X_tr_txt = vectorizer.fit_transform(tr_added)
    X_va_txt = vectorizer.transform(va_added)
    X_te_txt = vectorizer.transform(te_added)

    X_tr_comb = hstack([csr_matrix(X_tr_scaled), X_tr_txt])
    X_va_comb = hstack([csr_matrix(X_va_scaled), X_va_txt])
    X_te_comb = hstack([csr_matrix(X_te_scaled), X_te_txt])

    candidate_c_values = [0.25, 0.5, 1.0, 2.0, 4.0]
    best_clf = None
    best_c = None
    frozen_threshold = 0.50
    best_val_metrics = None

    for c_val in candidate_c_values:
        clf = LogisticRegression(max_iter=1000, C=c_val, random_state=RANDOM_SEED)
        clf.fit(X_tr_comb, y_tr)
        val_probs = clf.predict_proba(X_va_comb)[:, 1]
        cand_t, cand_m = select_validation_threshold(y_va, val_probs, max_fpr=0.10)
        print(
            f"  C={c_val:<4}: val AUC={cand_m['roc_auc']:.4f}, val F1={cand_m['f1']:.4f}, "
            f"val P={cand_m['precision']:.4f}, val R={cand_m['recall']:.4f}, "
            f"val FPR={cand_m['fpr']:.4f}, Brier={cand_m['brier_score']:.4f} @ thr={cand_t:.2f}"
        )
        if best_val_metrics is None or cand_m["f1"] > best_val_metrics["f1"]:
            best_clf = clf
            best_c = c_val
            frozen_threshold = cand_t
            best_val_metrics = cand_m

    print(f"Selected C={best_c} and FROZEN threshold={frozen_threshold:.2f} (val FPR <= 0.10).")

    # Also fit structural-only ablation (B1) using the exact same validation rule
    best_struct_clf = LogisticRegression(max_iter=1000, C=best_c, random_state=RANDOM_SEED)
    best_struct_clf.fit(X_tr_scaled, y_tr)
    struct_val_probs = best_struct_clf.predict_proba(X_va_scaled)[:, 1]
    struct_thr, _ = select_validation_threshold(y_va, struct_val_probs, max_fpr=0.10)

    # Step 4: Evaluate Track B + Ablations on held-out WETBench paragraph test set
    print("\nStep 4: Evaluating frozen Track B model and ablations on held-out WETBench test set...")
    te_probs = best_clf.predict_proba(X_te_comb)[:, 1]
    te_overall = compute_binary_metrics(y_te, te_probs, frozen_threshold)
    te_ci = cluster_bootstrap_ci(y_te, te_probs, te_records, frozen_threshold, n_boot=1000, seed=RANDOM_SEED)

    # Structural-only ablation on same test set
    te_struct_probs = best_struct_clf.predict_proba(X_te_scaled)[:, 1]
    te_struct_metrics = compute_binary_metrics(y_te, te_struct_probs, struct_thr)
    te_struct_metrics["frozen_threshold"] = struct_thr

    # Track A text-only zero-shot comparison on the exact same WETBench test after-texts
    track_a_detector, track_a_ver, track_a_thr, _ = load_detector()
    track_a_comparison = None
    if track_a_detector is not None:
        ta_probs = np.array(track_a_detector.predict_scores(te_after), dtype=float)
        track_a_comparison = compute_binary_metrics(y_te, ta_probs, track_a_thr)
        track_a_comparison["model_version"] = track_a_ver
        track_a_comparison["threshold_used"] = track_a_thr

    # Within-size-band metrics (<8, 8-24, 25-74, 75+) so we verify performance inside matched edit sizes
    by_size_band = {}
    for band in ("<8", "8–24", "25–74", "75+"):
        idx = [i for i, rec in enumerate(te_records) if rec["size_band"] == band]
        if len(idx) == 0:
            continue
        by_size_band[band] = compute_binary_metrics(y_te[idx], te_probs[idx], frozen_threshold)

    # Per-LLM breakdown across ALL 4 generators on the held-out test base_revids (~1,620 LLM edits)
    X_all_llm_num, all_llm_added, all_llm_records = build_all_llm_test_pool(test_base_ids, aligned_by_base)
    X_all_llm_comb = hstack([
        csr_matrix(scaler.transform(X_all_llm_num)),
        vectorizer.transform(all_llm_added),
    ])
    all_llm_probs = best_clf.predict_proba(X_all_llm_comb)[:, 1]

    by_generator_all_test = {}
    for gen_name in LLM_GENERATORS:
        g_scores = [float(p) for rec, p in zip(all_llm_records, all_llm_probs) if rec["model"] == gen_name]
        if len(g_scores) == 0:
            continue
        g_arr = np.array(g_scores, dtype=float)
        flagged = int(np.sum(g_arr >= frozen_threshold))
        by_generator_all_test[gen_name] = {
            "count": len(g_scores),
            "flagged": flagged,
            "recall": round(flagged / len(g_scores), 4),
            "avg_score": round(float(np.mean(g_arr)), 4),
        }

    print(
        f"WETBench Test (1:1 aligned, n={te_overall['n_total']}): "
        f"AUC={te_overall['roc_auc']:.4f} {te_ci['roc_auc_95ci']} | "
        f"P={te_overall['precision']:.4f} | R={te_overall['recall']:.4f} {te_ci['recall_95ci']} | "
        f"F1={te_overall['f1']:.4f} | FPR={te_overall['fpr']:.4f} {te_ci['fpr_95ci']} | "
        f"Brier={te_overall['brier_score']:.4f} | ECE={te_overall['ece_10bin']:.4f}"
    )
    print(f"  Ablation B1 (structural diff only) : AUC={te_struct_metrics['roc_auc']:.4f}, F1={te_struct_metrics['f1']:.4f}, R={te_struct_metrics['recall']:.4f}, FPR={te_struct_metrics['fpr']:.4f}")
    if track_a_comparison is not None:
        print(f"  Track A (text-only zero-shot)      : AUC={track_a_comparison['roc_auc']:.4f}, R={track_a_comparison['recall']:.4f}, FPR={track_a_comparison['fpr']:.4f}")
    for band in ("<8", "8–24", "25–74", "75+"):
        if band in by_size_band:
            bm = by_size_band[band]
            print(
                f"  Size band {band:5s} (n={bm['n_total']:3d}, h={bm['n_human']:3d}, ai={bm['n_ai']:3d}): "
                f"AUC={bm['roc_auc']}, R={bm['recall']:.4f}, FPR={bm['fpr']:.4f}"
            )

    # Step 5: Extract interpretable weights & drift baseline stats
    print("\nStep 5: Extracting structural weights, top added-word terms, and drift baseline...")
    n_struct = len(DIFF_FEATURE_COLS)
    coefs = best_clf.coef_[0]
    structural_weights = []
    for idx, col_name in enumerate(DIFF_FEATURE_COLS):
        structural_weights.append({
            "feature": col_name,
            "weight": round(float(coefs[idx]), 4),
            "train_mean": round(float(scaler.mean_[idx]), 4),
            "train_std": round(float(scaler.scale_[idx]), 4),
        })
    structural_weights.sort(key=lambda item: abs(item["weight"]), reverse=True)

    feat_names = vectorizer.get_feature_names_out()
    text_coefs = coefs[n_struct:]
    top_ai_idx = np.argsort(text_coefs)[-15:][::-1]
    top_hu_idx = np.argsort(text_coefs)[:15]
    top_ai_terms = [{"term": str(feat_names[i]), "weight": round(float(text_coefs[i]), 4)} for i in top_ai_idx]
    top_hu_terms = [{"term": str(feat_names[i]), "weight": round(float(text_coefs[i]), 4)} for i in top_hu_idx]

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
        "added_vocab_size": int(len(vectorizer.vocabulary_)),
        "wetbench_test_human_scores": summarize_scores(te_probs[y_te == 0]),
        "wetbench_test_ai_scores": summarize_scores(te_probs[y_te == 1]),
    }

    # Step 6: Sentence-level neutrality transfer check (tst_en_default)
    sentence_transfer = evaluate_sentence_subset_transfer(
        scaler, vectorizer, best_clf, frozen_threshold, train_base_ids | val_base_ids
    )
    print(
        f"WETBench sentence-level check (n={sentence_transfer['n_total']}): "
        f"AUC={sentence_transfer['roc_auc']}, P={sentence_transfer['precision']:.4f}, "
        f"R={sentence_transfer['recall']:.4f}, FPR={sentence_transfer['fpr']:.4f}"
    )

    # Step 7: Save scikit-learn bundle, portable pure-Python diff model, and metadata
    print("\nStep 7: Saving Track B diff model artifacts and metadata...")
    joblib_bundle = {
        "model_version": MODEL_VERSION,
        "frozen_threshold": frozen_threshold,
        "feature_cols": list(DIFF_FEATURE_COLS),
        "scaler": scaler,
        "vectorizer": vectorizer,
        "classifier": best_clf,
    }
    joblib.dump(joblib_bundle, DEFAULT_DIFF_JOBLIB_PATH, compress=3)
    export_portable_diff_model(
        scaler=scaler,
        vectorizer=vectorizer,
        classifier=best_clf,
        feature_cols=DIFF_FEATURE_COLS,
        out_path=DEFAULT_DIFF_PORTABLE_PATH,
        model_version=MODEL_VERSION,
        frozen_threshold=frozen_threshold,
    )

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": RANDOM_SEED,
        "task": "Wikipedia neutrality revision detection (before/after aligned human vs LLM diffs)",
        "dataset": "cs928346/WETBench (English neutrality subset: mWNC + mgt/tst_en_paragraphs_*)",
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "pipeline_config": {
            "structural_features": list(DIFF_FEATURE_COLS),
            "added_text_vectorizer": "TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=10000, sublinear_tf=True)",
            "classifier": f"LogisticRegression(max_iter=1000, C={best_c})",
            "selected_c": best_c,
            "intercept": round(float(best_clf.intercept_[0]), 4),
            "added_vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "frozen_threshold": frozen_threshold,
        "threshold_selection_rule": "Maximize validation F1 subject to validation FPR <= 0.10",
        "dataset_cleaning": cleaning_stats,
        "splits": {
            "strategy": "Group-aware 70/15/15 split by base Wikipedia revision ID (exact 1:1 paired human vs LLM, zero-change pairs excluded)",
            "disjoint_base_revids": True,
            "train_base_revids_list": sorted(train_base_ids),
            "val_base_revids_list": sorted(val_base_ids),
            "test_base_revids_list": sorted(test_base_ids),
            "train_rows": {"human": int(np.sum(y_tr == 0)), "ai": int(np.sum(y_tr == 1))},
            "val_rows": {"human": int(np.sum(y_va == 0)), "ai": int(np.sum(y_va == 1))},
            "test_rows": {"human": int(np.sum(y_te == 0)), "ai": int(np.sum(y_te == 1))},
        },
        "wetbench_validation": best_val_metrics,
        "wetbench_test": {
            "overall_1to1": te_overall,
            "cluster_bootstrap_95ci": te_ci,
            "by_size_band": by_size_band,
            "by_generator_all_heldout": by_generator_all_test,
            "structural_only_ablation": te_struct_metrics,
            "track_a_text_only_comparison": track_a_comparison,
            "sentence_level_transfer_check": sentence_transfer,
        },
        "top_features": {
            "structural_weights": structural_weights,
            "ai_leaning_added_terms": top_ai_terms,
            "human_leaning_added_terms": top_hu_terms,
        },
        "drift_baseline": drift_baseline,
    }

    with open(DEFAULT_DIFF_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write("\n")

    joblib_kb = round(os.path.getsize(DEFAULT_DIFF_JOBLIB_PATH) / 1024.0, 1)
    portable_kb = round(os.path.getsize(DEFAULT_DIFF_PORTABLE_PATH) / 1024.0, 1)
    print(f"Saved diff joblib  : {DEFAULT_DIFF_JOBLIB_PATH} ({joblib_kb} KB)")
    print(f"Saved diff portable: {DEFAULT_DIFF_PORTABLE_PATH} ({portable_kb} KB)")
    print(f"Saved diff metadata: {DEFAULT_DIFF_METADATA_PATH}")


if __name__ == "__main__":
    main()
