"""
Track A Text Baseline for The Edit Between.

Trains a TF-IDF + Logistic Regression detector on held-out Wikipedia passages
from szyszy/GEN (human vs ai_edited), freezes the decision threshold on the
validation split, evaluates on the held-out GEN test split (overall + by edit
size, category, model, and optional ai_generated comparison), and runs a
separate external transfer test on ONE-Lab/MixSet.

Saves:
  - ml/ai_detector.joblib   (scikit-learn Pipeline ready for Spark streaming)
  - ml/model_metadata.json  (frozen threshold, offline metrics, top terms, drift baseline)

Run from the repository root:
    python3 ml/train_text_baseline.py
"""

import json
import os
import random
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

# Let Python find ml/preprocessing.py whether run from repo root or ml/
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import WORD_RE, extract_diff_features, normalize_prose

RANDOM_SEED = 42
MODEL_VERSION = "tfidf-v1"
MODEL_OUT_PATH = os.path.join(current_dir, "ai_detector.joblib")
METADATA_OUT_PATH = os.path.join(current_dir, "model_metadata.json")

# Standard Wikipedia footer section titles that appear on ~98% of GEN human rows
# but are usually dropped by LLMs during rewriting. Stripping them symmetrically
# stops the classifier from using a footer-presence shortcut.
WIKI_FOOTER_HEADINGS = {
    "references",
    "external links",
    "see also",
    "further reading",
    "notes",
    "sources",
    "bibliography",
}


def clean_corpus_text(text, is_ai=False):
    """Clean GEN or MixSet passage text symmetrically before vectorization.

    Returns (cleaned_text, flags_dict) where flags_dict tracks whether a
    chain-of-thought prefix or Wikipedia footer was stripped.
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
    # Keep only the final rewritten passage after 'assistantfinal'; drop truncated
    # reasoning-only rows that never reached 'assistantfinal'.
    if is_ai:
        if "assistantfinal" in working:
            working = working.split("assistantfinal", 1)[1]
            flags["stripped_cot"] = True
        elif working.lstrip().lower().startswith("analysis"):
            flags["dropped_truncated_cot"] = True
            return "", flags

    # Strip trailing Wikipedia footer sections line by line once we have body prose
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
        "ai_edited_footers_stripped": 0,
        "ai_edited_kept": 0,
        "ai_generated_total_raw": 0,
        "ai_generated_cot_stripped": 0,
        "ai_generated_truncated_cot_dropped": 0,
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
                "prompt": row.get("prompt", ""),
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
            if not cleaned:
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
                "edit_ratio": row.get("edit_ratio"),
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
            if not cleaned:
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


def build_stratified_split(pids, human_by_pid, edits_by_pid, seed):
    """Build a balanced split from a set of prompt_ids.

    Includes every human passage in pids and 1 sampled AI edit per
    (model, target_ratio) cell (= 9 edits per paired prompt_id).
    """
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
            "kind": "human",
            "model": "human",
            "edit_category": None,
            "target_ratio": None,
            "edit_ratio_bin": None,
            "size_band": None,
        })

        if pid in edits_by_pid:
            # Group edits by (model, target_ratio) so all 3 LLMs and 3 ratios are balanced
            cells = {}
            for edit_row in edits_by_pid[pid]:
                cell_key = (edit_row["model"], edit_row["target_ratio"])
                if cell_key not in cells:
                    cells[cell_key] = []
                cells[cell_key].append(edit_row)

            for cell_key in sorted(cells.keys()):
                chosen = rng.choice(cells[cell_key])
                texts.append(chosen["text"])
                labels.append(1)
                records.append({
                    "prompt_id": pid,
                    "label": 1,
                    "kind": "ai_edited",
                    "model": chosen["model"],
                    "edit_category": chosen["edit_category"],
                    "target_ratio": chosen["target_ratio"],
                    "edit_ratio_bin": chosen["edit_ratio_bin"],
                    "edit_ratio": chosen["edit_ratio"],
                })

    return texts, np.array(labels, dtype=int), records


def compute_binary_metrics(y_true, probs, threshold):
    """Compute precision, recall, F1, FPR, ROC-AUC, and confusion counts."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    if (precision + recall) > 0:
        f1 = float(2.0 * precision * recall / (precision + recall))
    else:
        f1 = 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_true, probs))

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
    }


def select_validation_threshold(y_val, val_probs, max_fpr=0.10):
    """Pick the threshold on validation data that maximizes F1 with FPR <= max_fpr."""
    best_threshold = 0.50
    best_f1 = -1.0
    best_metrics = None

    # First pass: stay at or below max_fpr so human Wikipedia editors are rarely misflagged
    for step in range(30, 86):
        t = round(step / 100.0, 2)
        m = compute_binary_metrics(y_val, val_probs, t)
        if m["fpr"] <= max_fpr and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_threshold = t
            best_metrics = m

    # Fallback if no threshold satisfied max_fpr
    if best_metrics is None:
        for step in range(25, 86):
            t = round(step / 100.0, 2)
            m = compute_binary_metrics(y_val, val_probs, t)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_threshold = t
                best_metrics = m

    return best_threshold, best_metrics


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
        scores = groups[key]
        flagged = 0
        for s in scores:
            if s >= threshold:
                flagged += 1
        summary[key] = {
            "count": len(scores),
            "flagged": flagged,
            "recall": round(flagged / len(scores), 4) if len(scores) > 0 else 0.0,
            "avg_score": round(float(np.mean(scores)), 4) if len(scores) > 0 else 0.0,
        }
    return summary


def compute_oov_rate(vectorizer, texts):
    """Compute average fraction of alphabetic words not found in the TF-IDF vocabulary."""
    vocab = vectorizer.vocabulary_
    rates = []
    for text in texts:
        tokens = WORD_RE.findall((text or "").lower())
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
    """Evaluate the frozen Wikipedia text model on ONE-Lab/MixSet and report genre differences."""
    print("\nStep 6: Running external transfer evaluation on ONE-Lab/MixSet...")
    train_path = hf_hub_download(repo_id="ONE-Lab/MixSet", filename="Mixset_train.json", repo_type="dataset")
    test_path = hf_hub_download(repo_id="ONE-Lab/MixSet", filename="Mixset_test.json", repo_type="dataset")

    with open(train_path, "r", encoding="utf-8") as f:
        mix_rows = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        mix_rows.extend(json.load(f))

    # MixSet has 12 categories:
    # - 8 categories rewrite Human-Written Text (HWT) using GPT-4 or Llama-2
    # - 2 categories (MGT_polish_token, MGT_polish_sentence) are Machine-Generated Text
    #   revised by humans
    # - 2 categories (2llama_humanize, gpt4_humanize) are LLM-humanized AI drafts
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
    hwt_by_genre = {}
    seen_hwt = set()
    for row in mix_rows:
        if row["mixset_category"] not in ai_rewrite_cats:
            continue
        orig = row["original"]
        if orig in seen_hwt:
            continue
        seen_hwt.add(orig)
        cleaned, _ = clean_corpus_text(orig, is_ai=False)
        genre = row["category"]
        if genre not in hwt_by_genre:
            hwt_by_genre[genre] = []
        hwt_by_genre[genre].append(cleaned)

    hwt_texts = []
    for genre in sorted(hwt_by_genre.keys()):
        for txt in hwt_by_genre[genre]:
            hwt_texts.append(txt)

    hwt_probs = pipe.predict_proba(hwt_texts)[:, 1]
    hwt_flagged = int(np.sum(hwt_probs >= threshold))

    hwt_genre_breakdown = {}
    for genre in sorted(hwt_by_genre.keys()):
        g_probs = pipe.predict_proba(hwt_by_genre[genre])[:, 1]
        g_flagged = int(np.sum(g_probs >= threshold))
        hwt_genre_breakdown[genre] = {
            "count": len(g_probs),
            "flagged": g_flagged,
            "fpr": round(g_flagged / len(g_probs), 4),
            "avg_score": round(float(np.mean(g_probs)), 4),
        }

    # 2. Direct AI rewrites of human text (2llama_* and gpt4_* rewrite/polish/complete)
    direct_ai_texts = []
    direct_ai_cats = []
    for row in mix_rows:
        if row["mixset_category"] in ai_rewrite_cats:
            cleaned, _ = clean_corpus_text(row["revised"], is_ai=False)
            direct_ai_texts.append(cleaned)
            direct_ai_cats.append(row["mixset_category"])

    direct_ai_probs = pipe.predict_proba(direct_ai_texts)[:, 1]
    direct_ai_flagged = int(np.sum(direct_ai_probs >= threshold))
    direct_auc = float(
        roc_auc_score(
            [0] * len(hwt_probs) + [1] * len(direct_ai_probs),
            np.concatenate([hwt_probs, direct_ai_probs]),
        )
    )

    direct_by_cat = {}
    for cat_name in sorted(ai_rewrite_cats):
        cat_scores = []
        for c, s in zip(direct_ai_cats, direct_ai_probs):
            if c == cat_name:
                cat_scores.append(float(s))
        c_flagged = sum(1 for s in cat_scores if s >= threshold)
        direct_by_cat[cat_name] = {
            "count": len(cat_scores),
            "flagged": c_flagged,
            "recall": round(c_flagged / len(cat_scores), 4),
            "avg_score": round(float(np.mean(cat_scores)), 4),
        }

    # 3. Pure AI drafts (MGT originals before human revision)
    seen_mgt = set()
    mgt_orig_texts = []
    for row in mix_rows:
        if row["mixset_category"] in human_revised_ai_cats:
            orig = row["original"]
            if orig not in seen_mgt:
                seen_mgt.add(orig)
                cleaned, _ = clean_corpus_text(orig, is_ai=False)
                mgt_orig_texts.append(cleaned)

    mgt_orig_probs = pipe.predict_proba(mgt_orig_texts)[:, 1]
    mgt_orig_flagged = int(np.sum(mgt_orig_probs >= threshold))

    # 4. Human-revised AI drafts (MGT_polish_token and MGT_polish_sentence)
    hu_rev_items = []
    for row in mix_rows:
        if row["mixset_category"] in human_revised_ai_cats:
            orig_clean, _ = clean_corpus_text(row["original"], is_ai=False)
            rev_clean, _ = clean_corpus_text(row["revised"], is_ai=False)
            hu_rev_items.append({
                "id": str(row.get("id")),
                "mixset_category": row["mixset_category"],
                "genre": row["category"],
                "changed": orig_clean != rev_clean,
                "original_preview": orig_clean[:280],
                "revised_preview": rev_clean[:280],
                "text": rev_clean,
            })

    hu_rev_texts = [item["text"] for item in hu_rev_items]
    hu_rev_probs = pipe.predict_proba(hu_rev_texts)[:, 1]
    hu_rev_flagged = int(np.sum(hu_rev_probs >= threshold))
    hu_rev_auc = float(
        roc_auc_score(
            [0] * len(hwt_probs) + [1] * len(hu_rev_probs),
            np.concatenate([hwt_probs, hu_rev_probs]),
        )
    )

    # Also compute non-zero-change subset and split by token vs sentence polish
    hu_rev_changed_scores = []
    hu_rev_by_cat = {}
    scored_hu_rev_items = []
    for item, score in zip(hu_rev_items, hu_rev_probs):
        score_f = float(score)
        if item["changed"]:
            hu_rev_changed_scores.append(score_f)
        cat = item["mixset_category"]
        if cat not in hu_rev_by_cat:
            hu_rev_by_cat[cat] = []
        hu_rev_by_cat[cat].append(score_f)
        scored_hu_rev_items.append((score_f, item))

    hu_rev_cat_summary = {}
    for cat in sorted(hu_rev_by_cat.keys()):
        scores = hu_rev_by_cat[cat]
        c_flagged = sum(1 for s in scores if s >= threshold)
        hu_rev_cat_summary[cat] = {
            "count": len(scores),
            "flagged": c_flagged,
            "recall": round(c_flagged / len(scores), 4),
            "avg_score": round(float(np.mean(scores)), 4),
        }

    # Save 3 lowest-scoring changed human-revised AI examples for README §05 inspection
    scored_hu_rev_items.sort(key=lambda pair: pair[0])
    low_scoring_examples = []
    for score_f, item in scored_hu_rev_items:
        if not item["changed"]:
            continue
        low_scoring_examples.append({
            "id": item["id"],
            "mixset_category": item["mixset_category"],
            "genre": item["genre"],
            "ai_score": round(score_f, 4),
            "original_preview": item["original_preview"],
            "revised_preview": item["revised_preview"],
            "explanation": explain_text_prediction(pipe, item["text"], top_k=5),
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
    llm_hu_flagged = int(np.sum(llm_hu_probs >= threshold))

    changed_flagged = sum(1 for s in hu_rev_changed_scores if s >= threshold)

    return {
        "corpus_note": (
            "MixSet contains non-Wikipedia genres (blogs, emails, game reviews, news, "
            "paper abstracts, speeches, and QA LLM outputs). Because the model was trained "
            "only on Wikipedia passages, genre shift raises baseline scores on non-encyclopedic "
            "human text; differences cannot be attributed to human revision alone."
        ),
        "pure_human_hwt": {
            "count": int(len(hwt_probs)),
            "flagged": hwt_flagged,
            "fpr": round(hwt_flagged / len(hwt_probs), 4),
            "avg_score": round(float(np.mean(hwt_probs)), 4),
            "by_genre": hwt_genre_breakdown,
        },
        "direct_ai_rewrites": {
            "count": int(len(direct_ai_probs)),
            "flagged": direct_ai_flagged,
            "recall": round(direct_ai_flagged / len(direct_ai_probs), 4),
            "avg_score": round(float(np.mean(direct_ai_probs)), 4),
            "roc_auc_vs_mixset_hwt": round(direct_auc, 4),
            "by_category": direct_by_cat,
        },
        "pure_mgt_before_human_revision": {
            "count": int(len(mgt_orig_probs)),
            "flagged": mgt_orig_flagged,
            "recall": round(mgt_orig_flagged / len(mgt_orig_probs), 4),
            "avg_score": round(float(np.mean(mgt_orig_probs)), 4),
            "genres": ["NarrativeQA_LLMs", "SQuAD1_LLMs", "TruthfulQA_LLMs"],
        },
        "human_revised_ai": {
            "count": int(len(hu_rev_probs)),
            "flagged": hu_rev_flagged,
            "recall": round(hu_rev_flagged / len(hu_rev_probs), 4),
            "avg_score": round(float(np.mean(hu_rev_probs)), 4),
            "roc_auc_vs_mixset_hwt": round(hu_rev_auc, 4),
            "changed_only_count": int(len(hu_rev_changed_scores)),
            "changed_only_flagged": int(changed_flagged),
            "changed_only_recall": round(changed_flagged / len(hu_rev_changed_scores), 4),
            "by_category": hu_rev_cat_summary,
            "lowest_scoring_examples": low_scoring_examples,
        },
        "llm_humanized_ai_note": {
            "categories": sorted(llm_humanize_cats),
            "count": int(len(llm_hu_probs)),
            "flagged": llm_hu_flagged,
            "flagged_share": round(llm_hu_flagged / len(llm_hu_probs), 4),
            "avg_score": round(float(np.mean(llm_hu_probs)), 4),
        },
    }


def main():
    human_by_pid, edits_by_pid, generated_by_pid, cleaning_stats = load_gen_wikipedia()
    print(
        f"Loaded GEN Wikipedia: {len(human_by_pid)} human passages, "
        f"{cleaning_stats['ai_edited_kept']} clean ai_edited passages "
        f"across {len(edits_by_pid)} prompt_ids "
        f"(stripped CoT on {cleaning_stats['ai_edited_cot_stripped']}, "
        f"dropped {cleaning_stats['ai_edited_truncated_cot_dropped']} truncated CoT rows, "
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

    X_train, y_train, _ = build_stratified_split(train_pids, human_by_pid, edits_by_pid, seed=RANDOM_SEED)
    X_val, y_val, _ = build_stratified_split(val_pids, human_by_pid, edits_by_pid, seed=RANDOM_SEED + 10)
    X_test, y_test, test_records = build_stratified_split(test_pids, human_by_pid, edits_by_pid, seed=RANDOM_SEED + 20)

    print(
        f"Splits ready (0 prompt_id overlap): "
        f"train={len(y_train)} (human={int(np.sum(y_train == 0))}, ai={int(np.sum(y_train == 1))}), "
        f"val={len(y_val)} (human={int(np.sum(y_val == 0))}, ai={int(np.sum(y_val == 1))}), "
        f"test={len(y_test)} (human={int(np.sum(y_test == 0))}, ai={int(np.sum(y_test == 1))})"
    )

    # Step 3: Fit TF-IDF + Logistic Regression and select C + frozen threshold on validation only
    print("\nStep 3: Training TF-IDF + Logistic Regression and tuning on validation...")
    candidate_c_values = [1.0, 2.0, 3.0]
    best_pipe = None
    best_c = None
    frozen_threshold = 0.50
    best_val_metrics = None

    for c_val in candidate_c_values:
        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=c_val,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ])
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        cand_t, cand_metrics = select_validation_threshold(y_val, val_probs, max_fpr=0.10)
        print(
            f"  C={c_val}: val AUC={cand_metrics['roc_auc']:.4f}, "
            f"val F1={cand_metrics['f1']:.4f}, val P={cand_metrics['precision']:.4f}, "
            f"val R={cand_metrics['recall']:.4f}, val FPR={cand_metrics['fpr']:.4f} "
            f"@ threshold={cand_t:.2f}"
        )

        if best_val_metrics is None or cand_metrics["f1"] > best_val_metrics["f1"]:
            best_pipe = pipe
            best_c = c_val
            frozen_threshold = cand_t
            best_val_metrics = cand_metrics

    print(f"Selected C={best_c} and FROZEN threshold={frozen_threshold:.2f} (validation FPR <= 0.10).")

    # Step 4: Evaluate on held-out GEN test split (balanced sample + size/category/model breakdowns)
    print("\nStep 4: Evaluating frozen model on held-out GEN Wikipedia test set...")
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_overall = compute_binary_metrics(y_test, test_probs, frozen_threshold)

    # Also compute size_band (8-24, 25-74, 75+) for each positive test edit vs its human seed
    for rec, text in zip(test_records, X_test):
        if rec["label"] == 1:
            human_seed = human_by_pid[rec["prompt_id"]]["text"]
            diff_feats = extract_diff_features(human_seed, text, clean_input=False)
            rec["size_band"] = diff_feats["size_band"] or "<8"

    test_by_target_ratio = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "target_ratio")
    test_by_ratio_bin = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "edit_ratio_bin")
    test_by_size_band = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "size_band")
    test_by_category = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "edit_category")
    test_by_model = compute_recall_breakdown(test_records, test_probs, frozen_threshold, "model")

    print(
        f"GEN Test (balanced, n={test_overall['n_total']}): "
        f"AUC={test_overall['roc_auc']:.4f} | P={test_overall['precision']:.4f} | "
        f"R={test_overall['recall']:.4f} | F1={test_overall['f1']:.4f} | "
        f"FPR={test_overall['fpr']:.4f} "
        f"(TP={test_overall['tp']}, FP={test_overall['fp']}, TN={test_overall['tn']}, FN={test_overall['fn']})"
    )

    # Full held-out recall breakdown across ALL edits of the 30 test prompt_ids (no subsampling variance)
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
    full_flagged = int(np.sum(full_test_edit_probs >= frozen_threshold))
    full_heldout_edits = {
        "count": len(full_test_edit_probs),
        "flagged": full_flagged,
        "recall": round(full_flagged / len(full_test_edit_probs), 4),
        "avg_score": round(float(np.mean(full_test_edit_probs)), 4),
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
    print(
        f"GEN Test (all held-out ai_edited on test prompt_ids, n={full_heldout_edits['count']}): "
        f"Recall={full_heldout_edits['recall']:.4f}, avg_score={full_heldout_edits['avg_score']:.4f}"
    )

    # Optional comparison on held-out GEN ai_generated (same 150 test prompt_ids)
    test_gen_texts = []
    for pid in sorted(test_pids):
        if pid in generated_by_pid:
            for gen_row in generated_by_pid[pid]:
                test_gen_texts.append(gen_row["text"])
    test_gen_probs = best_pipe.predict_proba(test_gen_texts)[:, 1]
    test_gen_flagged = int(np.sum(test_gen_probs >= frozen_threshold))
    test_human_probs = test_probs[y_test == 0]
    gen_vs_human_auc = float(
        roc_auc_score(
            [0] * len(test_human_probs) + [1] * len(test_gen_probs),
            np.concatenate([test_human_probs, test_gen_probs]),
        )
    )
    ai_generated_comparison = {
        "count": int(len(test_gen_probs)),
        "flagged": test_gen_flagged,
        "recall": round(test_gen_flagged / len(test_gen_probs), 4),
        "avg_score": round(float(np.mean(test_gen_probs)), 4),
        "roc_auc_vs_test_human": round(gen_vs_human_auc, 4),
    }
    print(
        f"GEN Test optional ai_generated (n={ai_generated_comparison['count']}): "
        f"Recall={ai_generated_comparison['recall']:.4f}, "
        f"AUC vs test human={ai_generated_comparison['roc_auc_vs_test_human']:.4f}"
    )

    # Step 5: Extract top model terms and reference drift baseline stats
    print("\nStep 5: Extracting top contributing terms and drift baseline stats...")
    vectorizer = best_pipe.named_steps["tfidf"]
    classifier = best_pipe.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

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
        "gen_test_oov_rate": compute_oov_rate(vectorizer, X_test),
        "gen_test_human_oov_rate": compute_oov_rate(
            vectorizer, [t for t, lbl in zip(X_test, y_test) if lbl == 0]
        ),
        "gen_test_human_scores": summarize_scores(test_human_probs),
        "gen_test_ai_scores": summarize_scores(test_ai_probs),
        "gen_test_combined_scores": summarize_scores(test_probs),
    }

    # Step 6: External transfer evaluation on ONE-Lab/MixSet
    mixset_results = evaluate_mixset_transfer(best_pipe, frozen_threshold)
    print(
        f"MixSet Transfer @ frozen threshold={frozen_threshold:.2f}: "
        f"Pure Human FPR={mixset_results['pure_human_hwt']['fpr']:.4f} "
        f"(avg={mixset_results['pure_human_hwt']['avg_score']:.4f}) | "
        f"Direct AI Recall={mixset_results['direct_ai_rewrites']['recall']:.4f} "
        f"(AUC={mixset_results['direct_ai_rewrites']['roc_auc_vs_mixset_hwt']:.4f}) | "
        f"MGT Orig Recall={mixset_results['pure_mgt_before_human_revision']['recall']:.4f} | "
        f"Human-Revised AI Recall={mixset_results['human_revised_ai']['recall']:.4f} "
        f"(AUC={mixset_results['human_revised_ai']['roc_auc_vs_mixset_hwt']:.4f})"
    )

    # Step 7: Save model and metadata
    print("\nStep 7: Saving model and metadata...")
    joblib.dump(best_pipe, MODEL_OUT_PATH, compress=3)

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": RANDOM_SEED,
        "pipeline_config": {
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True)",
            "classifier": f"LogisticRegression(max_iter=1000, C={best_c}, class_weight='balanced')",
            "selected_c": best_c,
            "vocab_size": int(len(vectorizer.vocabulary_)),
        },
        "frozen_threshold": frozen_threshold,
        "threshold_selection_rule": "Maximize validation F1 subject to validation FPR <= 0.10",
        "dataset_cleaning": cleaning_stats,
        "splits": {
            "strategy": "Group-aware 70/15/15 split by prompt_id (stratified across paired and human-only prompt_ids)",
            "disjoint_prompt_ids": True,
            "train_prompt_ids": len(train_pids),
            "val_prompt_ids": len(val_pids),
            "test_prompt_ids": len(test_pids),
            "train_rows": {"human": int(np.sum(y_train == 0)), "ai_edited": int(np.sum(y_train == 1))},
            "val_rows": {"human": int(np.sum(y_val == 0)), "ai_edited": int(np.sum(y_val == 1))},
            "test_rows": {"human": int(np.sum(y_test == 0)), "ai_edited": int(np.sum(y_test == 1))},
        },
        "gen_validation": best_val_metrics,
        "gen_test": {
            "overall": test_overall,
            "by_target_ratio": test_by_target_ratio,
            "by_edit_ratio_bin": test_by_ratio_bin,
            "by_size_band": test_by_size_band,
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

    model_size_kb = round(os.path.getsize(MODEL_OUT_PATH) / 1024.0, 1)
    print(f"Saved model   : {MODEL_OUT_PATH} ({model_size_kb} KB)")
    print(f"Saved metadata: {METADATA_OUT_PATH}")
    print("\nTop 10 AI-leaning terms   :", [item["term"] for item in top_ai_terms[:10]])
    print("Top 10 Human-leaning terms:", [item["term"] for item in top_human_terms[:10]])


if __name__ == "__main__":
    main()
