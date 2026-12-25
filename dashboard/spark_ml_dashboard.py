import json
import math
import os
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("Bot-marked", "Unflagged", "Unknown")
COLORS = ("#7c3aed", "#0f766e", "#a1a1aa")
BANDS = ("8–24", "25–74", "75+")
FILES = {
    "scores": "scored_edits/scores.jsonl",
    "score_windows": "window_metrics/latest_score_windows.json",
    "windows": "window_metrics/latest_windows.json",
    "sliding": "window_metrics/latest_sliding.json",
    "sessions": "window_metrics/latest_sessions.json",
    "drift": "window_metrics/latest_drift.json",
    "stages": "stage_counts.jsonl",
    "batches": "batch_metrics.jsonl",
    "failures": "scored_edits/failed_revisions.jsonl",
}


def read_file(path, default):
    try:
        with path.open(encoding="utf-8") as source:
            if path.suffix == ".jsonl":
                value = [json.loads(line) for line in source if line.strip()]
            else:
                value = json.load(source)
        if not isinstance(value, type(default)):
            raise ValueError("Unexpected output format")
        if isinstance(value, list) and any(not isinstance(row, dict) for row in value):
            raise ValueError("Expected record objects")
        return value, None
    except FileNotFoundError:
        return default, None
    except (OSError, ValueError) as exc:
        return default, f"{path.name}: {exc}"


def actor(bot):
    if bot is True:
        return GROUPS[0]
    if bot is False:
        return GROUPS[1]
    return GROUPS[2]


def number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("No results available yet.")


def section_heading(number, title):
    st.markdown(
        f'<div class="section-label"><div class="section-number">{number}</div>'
        f'<div class="section-title" role="heading" aria-level="2">{title}</div></div>',
        unsafe_allow_html=True,
    )


def interpretation_key(items, note=None, title="Interpretation key"):
    entries = "".join(
        f'<div class="key-item"><strong>{escape(label)}</strong><span>{escape(description)}</span></div>'
        for label, description in items
    )
    detail = f'<div class="key-note">{escape(note)}</div>' if note else ""
    st.markdown(
        f'<div class="interpretation-key" role="note"><div class="key-title">{escape(title)}</div>'
        f'<div class="key-grid">{entries}</div>{detail}</div>',
        unsafe_allow_html=True,
    )


def filter_legend():
    st.markdown(
        '<div class="filter-legend"><div class="filter-guide">'
        '<strong>Editor flags</strong><ul>'
        '<li><span class="revision-tag tag-editor">Bot-marked</span> Wikipedia identifies this action as automated.</li>'
        '<li><span class="revision-tag tag-editor">Unflagged</span> Wikipedia records the bot flag as “No”. The edit may come from a person or an unflagged automated account.</li>'
        '<li><span class="revision-tag tag-editor">Unknown</span> The event has no usable bot flag.</li>'
        '</ul><small>These flags describe reported automation. AI authorship remains unknown.</small></div>'
        '<div class="filter-guide"><strong>Size of the text change</strong><ul>'
        '<li><span class="revision-tag tag-size">8–24</span> Small edit: 8 to 24 changed prose words.</li>'
        '<li><span class="revision-tag tag-size">25–74</span> Medium edit: 25 to 74 changed prose words.</li>'
        '<li><span class="revision-tag tag-size">75+</span> Large edit: 75 or more changed prose words.</li>'
        '</ul><small>Size is based on ordinary article text, after filtering common wiki markup. For example, 12 words removed and 20 added counts as 20 words (8–24). Changes below eight words are excluded from this sample.</small></div></div>',
        unsafe_allow_html=True,
    )


def revision_readout(row):
    readings = []
    for label, score_key, threshold_key in (("Track A", "ai_score", "threshold"),
                                             ("Track B", "diff_score", "diff_threshold")):
        score, threshold = row.get(score_key), row.get(threshold_key)
        if score is None:
            readings.append((label, "Score unavailable for this revision."))
        elif threshold is None:
            readings.append((label, f"Score {number(score)}. No decision threshold was supplied."))
        else:
            relation = "at or above" if score >= threshold else "below"
            readings.append((label, f"{number(score)} is {relation} its {number(threshold, 2)} threshold."))
    interpretation_key(readings, title="Reading this revision")
    st.markdown(
        '<div class="model-guide threshold-guide"><strong>Where do the thresholds come from?</strong>'
        '<p>A threshold is the score that triggers a flag. Each model flags scores at or above its own threshold.</p>'
        '<div class="guide-grid">'
        '<div class="guide-panel guide-a"><b>Track A · 0.82 on GEN</b>'
        'We tested the model on Wikipedia passages and AI rewrites. We checked false alarms on full human passages '
        'and on short extracts of 15 and 40 words.</div>'
        '<div class="guide-panel guide-b"><b>Track B · 0.66 on WETBench</b>'
        'We tested the model on human and AI edits that aimed to make Wikipedia paragraphs more neutral. '
        'The model compared each paragraph before and after the edit.</div></div>'
        '<p>We tried several cutoffs on labeled examples held aside for validation. For each model, we kept the '
        'cutoff that best balanced finding AI edits and avoiding false alarms (F1), with at most 10% of human '
        'examples flagged in each check. We fixed those cutoffs before testing. The cards above show the cutoffs used for this run.</p>'
        '<p>A flag means the edit crossed the cutoff. The score alone leaves authorship uncertain.</p></div>',
        unsafe_allow_html=True,
    )


def score_card(column, title, score, threshold, high, version, tone):
    with column:
        with st.container(key=f"model-score-{tone}"):
            st.metric(title, number(score))
            if score is None:
                st.markdown('<span class="score-indicator score-unavailable">Score unavailable</span>', unsafe_allow_html=True)
                if version and threshold is not None:
                    st.caption(f"{version} · threshold {number(threshold, 2)}")
                return
            width = max(0, min(100, 100 * score))
            marker = ""
            if threshold is not None:
                position = max(0, min(100, 100 * threshold))
                marker = f'<span class="score-threshold" style="left:{position}%"><span>Cutoff {number(threshold, 2)}</span></span>'
            if high is True:
                status, state = "At or above threshold", "above"
            elif high is False:
                status, state = "Below threshold", "below"
            else:
                status, state = "Scored", "unavailable"
            st.markdown(
                f'<div class="score-meter {tone}" role="img" aria-label="Score {number(score)}, threshold {number(threshold, 2)}">'
                f'<span class="score-fill" style="width:{width}%"></span>{marker}</div>'
                f'<div class="score-scale"><span>0</span><span>1</span></div>'
                f'<span class="score-indicator score-{state}">{status}</span>',
                unsafe_allow_html=True,
            )
            st.caption(f"{version or 'Model'} · threshold {number(threshold, 2)}")


def explanation(value):
    if not value:
        st.caption("No explanation available.")
        return
    if not isinstance(value, dict):
        st.write(value)
        return
    labels = {
        "ai_leaning_terms": "AI-leaning terms", "human_leaning_terms": "Human-leaning terms",
        "top_structural_features": "Structural features", "ai_leaning_added_terms": "AI-leaning added terms",
        "human_leaning_added_terms": "Human-leaning added terms",
    }
    weights = []
    for entries in value.values():
        if isinstance(entries, list):
            for item in entries:
                weight = item[1] if isinstance(item, (list, tuple)) and len(item) == 2 else item.get("contribution") if isinstance(item, dict) else None
                if isinstance(weight, (int, float)) and math.isfinite(weight):
                    weights.append(abs(weight))
    scale = max(weights, default=0) or 1
    for label, entries in value.items():
        if not entries:
            continue
        st.markdown(f"**{labels.get(label, label.replace('_', ' ').capitalize())}**")
        if isinstance(entries, list) and all(isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], (int, float)) and math.isfinite(item[1]) for item in entries):
            bars = []
            for feature, weight in entries:
                width = abs(weight) / scale * 100
                tone = "positive" if weight >= 0 else "negative"
                bars.append(
                    f'<div class="contribution-row"><span class="contribution-term">{escape(str(feature))}</span>'
                    f'<span class="contribution-track"><span class="contribution-fill {tone}" style="width:{width}%"></span></span>'
                    f'<span class="contribution-value">{weight:+.4f}</span></div>'
                )
            st.markdown(f'<div class="contribution-list">{"".join(bars)}</div>', unsafe_allow_html=True)
            with st.expander("Contribution values"):
                table([{"Feature": term, "Contribution": weight} for term, weight in entries])
        elif isinstance(entries, list) and all(isinstance(item, dict) for item in entries):
            table(entries)
        else:
            st.write(entries)


def show_scores(rows):
    section_heading("01", "Scored Wikipedia revisions")
    if not rows:
        st.info("Waiting for sampled revisions from Spark.")
        return
    with st.container(key="score-overview"):
        a, b, c = st.columns(3)
        a.metric("Stored revisions", f"{len(rows):,}")
        b.metric("Track A scored", f"{sum(row.get('ai_score') is not None for row in rows):,}")
        c.metric("Track B scored", f"{sum(row.get('diff_score') is not None for row in rows):,}")
    interpretation_key((
        ("Stored revisions", "Text changes collected and retained by the streaming system."),
        ("Scored revisions", "Text changes for which a machine-learning model produced a score."),
        ("Live / replay", "Live records arrive from Wikipedia. Replay records come from a saved or synthetic test sample."),
    ))
    left, right = st.columns(2)
    groups = left.multiselect("Editor flag", GROUPS, default=GROUPS, key="score_groups")
    bands = right.multiselect("Size bands", BANDS, default=BANDS, key="score_bands")
    filter_legend()
    rows = [row for row in rows if actor(row.get("bot")) in groups and row.get("size_band") in bands]
    rows.sort(key=lambda row: row.get("event_ts") or "", reverse=True)
    if not rows:
        st.info("No scored revisions match these filters.")
        return
    recent = rows[:100]
    by_key = {row.get("score_key") or str(row.get("new_revision")): row for row in recent}
    selected = st.selectbox("Inspect a revision", list(by_key), format_func=lambda key: (
        f"{by_key[key].get('event_ts') or 'Unknown time'} · "
        f"{by_key[key].get('title') or 'Untitled'} · {actor(by_key[key].get('bot'))} · "
        f"{by_key[key].get('new_revision')}"
    ))
    row = by_key[selected]
    with st.container(key="diff-panel"):
        st.subheader(row.get("title") or "Untitled article")
        flag = actor(row.get("bot"))
        st.markdown(
            '<div class="revision-meta">'
            f'<span class="revision-time">{escape(str(row.get("event_ts") or "Unknown event time"))}</span>'
            f'<span class="revision-tag tag-editor">{flag}</span>'
            f'<span class="revision-tag tag-size">{escape(str(row.get("size_band") or "Unknown size"))}</span>'
            f'<span class="revision-tag tag-source">{escape(str(row.get("source") or "Unknown source"))}</span>'
            '</div>', unsafe_allow_html=True,
        )
        editor, summary = st.columns((1, 2))
        with editor:
            st.caption("Editor")
            st.text(row.get("user") or "Unavailable")
        with summary:
            st.caption("Edit summary")
            st.text(row.get("comment") or "Unavailable")
        old, new = row.get("old_revision"), row.get("new_revision")
        if str(row.get("event_id") or "").startswith("fixture-edit-between-"):
            st.caption("Synthetic replay example with fictional page and revision IDs.")
        elif type(old) is int and type(new) is int and old > 0 and new > 0:
            st.link_button("Open Wikipedia revision comparison", f"https://en.wikipedia.org/w/index.php?diff={new}&oldid={old}")
        st.markdown(
            '<div class="model-guide"><strong>How each model reads a revision</strong>'
            '<div class="guide-grid">'
            '<div class="guide-panel guide-a"><b>Track A · How does the new text read?</b>'
            '<div class="guide-flow"><span>After</span> → <span>Word choices</span> → <span>Score</span></div>'
            'Track A looks for writing patterns in the revised passage.</div>'
            '<div class="guide-panel guide-b"><b>Track B · What changed?</b>'
            '<div class="guide-flow"><span>Before</span> + <span>After</span> → <span>Score</span></div>'
            'Track B compares the two versions, including words added and changes in length.</div>'
            '<div class="guide-panel"><b>How to read the score</b>'
            '<div class="guide-scale"><span>0</span><span>1</span></div>'
            '<div class="guide-range"><span>More human-like</span><span>More AI-like</span></div>'
            'The dark tick on each score bar marks that model’s cutoff.</div></div>'
            '<div class="guide-legend"><span class="score-indicator score-below">Below cutoff</span>'
            '<span class="score-indicator score-above">At or above cutoff</span>'
            '<span class="score-indicator score-unavailable">Score unavailable</span>'
            '<span>Both scores describe patterns in the text. Who wrote it remains unknown.</span></div></div>',
            unsafe_allow_html=True,
        )
        a, b = st.columns(2)
        score_card(a, "Track A · text", row.get("ai_score"), row.get("threshold"),
                   row.get("high_score"), row.get("model_version"), "violet")
        score_card(b, "Track B · revision", row.get("diff_score"), row.get("diff_threshold"),
                   row.get("diff_high_score"), row.get("diff_model_version"), "teal")
        revision_readout(row)
        a, b, c = st.columns(3)
        a.metric("Removed prose words", number(row.get("removed_words"), 0), help="Estimated prose words removed or replaced in the full comparison.")
        b.metric("Added prose words", number(row.get("added_words"), 0), help="Estimated prose words added or replacing old text in the full comparison.")
        c.metric("Out-of-vocabulary rate", percent(row.get("oov_rate")), help="Percentage of Track A word tokens absent from its training vocabulary.")
        if row.get("skip_reason"):
            st.caption(f"Track A skip reason: {row['skip_reason']}")
        if row.get("diff_skip_reason"):
            reasons = {
                "model_unavailable": "The revision model is unavailable.",
                "missing_before_or_after_prose": "Track B needs readable text on both sides of the edit.",
                "unchanged_prose": "The two excerpts contain identical prose after cleaning.",
            }
            st.caption(reasons.get(row["diff_skip_reason"], row["diff_skip_reason"]))
        mode = st.radio("Revision text", ("Raw excerpts", "Cleaned prose"), horizontal=True)
        st.caption("Raw excerpts retain changed source text where possible. Cleaned prose shows the model input after wiki markup removal. Each excerpt is limited to 1,600 characters.")
        before, after = st.columns(2)
        suffix = "_clean_text" if mode == "Cleaned prose" else "_text"
        with before:
            with st.container(key="revision-before"):
                st.markdown("**Before**")
                st.text(row.get("before" + suffix) or "No text on this side.")
        with after:
            with st.container(key="revision-after"):
                st.markdown("**After**")
                st.text(row.get("after" + suffix) or "No text on this side.")
        st.caption("Missing scores may result from insufficient usable prose or a model that has not yet produced a score.")
    interpretation_key((
        ("Positive contribution (+)", "A word or feature pushes the model toward its AI-like class."),
        ("Negative contribution (−)", "A word or feature pushes the model toward its human-like class."),
        ("Magnitude and value", "Larger absolute contributions have more influence on the model logit. Structural value reports the measured feature itself."),
    ), "Bar lengths show absolute contribution on a shared scale within each model explanation. Purple raises the AI-like score and green lowers it. Values use log-odds units.", title="Reading the model explanations")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Track A · word contributions")
        explanation(row.get("explanation"))
    with b:
        st.markdown("#### Track B · revision features")
        explanation(row.get("diff_explanation"))
    st.markdown("#### Recent revisions")
    table([{"Event time": row.get("event_ts"), "Article": row.get("title"), "Editor": actor(row.get("bot")),
            "Size band": row.get("size_band"), "Track A": row.get("ai_score"), "Track B": row.get("diff_score"),
            "Revision": row.get("new_revision")} for row in recent])


def window_rows(rows):
    return [{**row, "start": row["window"]["start"], "end": row["window"]["end"],
             "editor": actor(row.get("bot")), "status": row.get("status", "unknown")}
            for row in rows if isinstance(row.get("window"), dict) and row["window"].get("start") and row["window"].get("end")]


def display_chart(chart):
    chart = chart.configure_view(stroke=None).configure_axis(
        labelColor="#64607a", titleColor="#4c4668", gridColor="#eae6f2",
        domainColor="#dcd7ec", tickColor="#dcd7ec", labelPadding=6, titlePadding=10,
    ).configure_legend(labelColor="#4c4668", titleColor="#4c4668", symbolSize=85)
    st.altair_chart(chart, use_container_width=True)


def window_chart(rows, field, title, score=False):
    rows = [row for row in rows if row.get(field) is not None]
    if not rows:
        st.info(f"Waiting for {title.lower()} data.")
        return
    frame = pd.DataFrame(rows)
    axis = alt.Axis(format=".0%") if field == "high_score_share" else alt.Axis(format=".1f") if score else alt.Axis(format="d", tickMinStep=1)
    y = alt.Y(f"{field}:Q", title=title, axis=axis, scale=alt.Scale(domain=[0, 1]) if score else alt.Scale(zero=True))
    tooltips = [alt.Tooltip("start:N", title="Window start (UTC)"), alt.Tooltip("end:N", title="Window end (UTC)"),
                alt.Tooltip("editor:N", title="Editor flag"), alt.Tooltip("status:N", title="Status"),
                alt.Tooltip(f"{field}:Q", title=title, format=".3f" if score else ",.0f")]
    if "scored_count" in frame.columns:
        tooltips.append(alt.Tooltip("scored_count:Q", title="Scored revisions"))
    chart = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(filled=True, size=48), strokeWidth=2.6).encode(
        x=alt.X("start:T", title="Event time (UTC)", scale=alt.Scale(type="utc"), axis=alt.Axis(tickCount=6)), y=y,
        color=alt.Color("editor:N", title="Editor flag", scale=alt.Scale(domain=list(GROUPS), range=list(COLORS))),
        strokeDash=alt.StrokeDash("status:N", title="Window status"), tooltip=tooltips,
    ).properties(height=240)
    display_chart(chart)


def show_score_windows(rows):
    section_heading("02", "Bot-marked and unflagged edits")
    interpretation_key((
        ("Mean model score", "Sum of available scores ÷ number of scored revisions in this five-minute bucket."),
        ("Share above threshold", "Flagged revisions ÷ scored revisions, using the selected model and threshold."),
        ("Scored count", "Sample size behind the comparison. A few edits can produce a large change in the mean."),
        ("Window status", "Provisional windows can change; closed windows have passed Spark's event-time watermark."),
    ), "Compare the same model, threshold and edit-size band. Violet represents bot-marked edits, teal unflagged, and grey unknown. The revision watermark defaults to 15 minutes.")
    rows = window_rows(rows)
    models = sorted({str(row.get("model_version") or "Unknown") for row in rows})
    if not models:
        st.info("Waiting for score windows.")
        return
    a, b, c = st.columns(3)
    model = a.selectbox("Model version", models)
    versions = [row for row in rows if str(row.get("model_version") or "Unknown") == model]
    thresholds = sorted({row.get("threshold") for row in versions if row.get("threshold") is not None})
    threshold = b.selectbox("Threshold", thresholds or [None], format_func=lambda value: number(value, 2))
    band = c.selectbox("Size band", BANDS)
    filter_legend()
    rows = [row for row in versions if row.get("threshold") == threshold and row.get("size_band") == band]
    for row in rows:
        if "avg_ai_score" not in row:
            row["avg_ai_score"] = row.get("avg_diff_score", row.get("avg_score"))
        if "high_score_share" not in row:
            row["high_score_share"] = row.get("diff_high_score_share")
    mean, high = st.columns(2)
    with mean:
        window_chart(rows, "avg_ai_score", "Mean model score", score=True)
    with high:
        window_chart(rows, "high_score_share", "Share above threshold", score=True)
    window_chart(rows, "scored_count", "Scored revision count")
    table([{"Start (UTC)": row.get("start"), "End (UTC)": row.get("end"), "Editor flag": row.get("editor"),
            "Status": row.get("status"), "Prose candidates": row.get("prose_count"), "Scored": row.get("scored_count"),
            "Flagged": row.get("high_score_count"), "Flagged share": percent(row.get("high_score_share")),
            "Mean score": row.get("avg_ai_score")} for row in rows])
    st.caption("Prose candidates include revisions without an available model score. A blank mean or share indicates no scored observations in that bucket.")


def show_stream_windows(windows, sliding, sessions):
    section_heading("03", "Stream windows and repeat bursts")
    interpretation_key((
        ("Tumbling · 5 minutes", "14:00–14:05 → 14:05–14:10. Each valid edit belongs to one fixed bucket."),
        ("Sliding · 10 minutes", "14:00–14:10 → 14:02–14:12. Overlapping buckets reveal moving trends."),
        ("Session · 2 minutes", "14:00 edit → 14:01 edit → 14:03 session end. A new burst begins after a two-minute inactivity gap."),
    ), "These charts count validated, deduplicated English Wikipedia article edits before revision sampling. Spark closes windows according to event time. Raw windows use a two-minute watermark.",
                       title="How Spark groups time")
    st.markdown("#### Five-minute tumbling windows")
    st.caption("Non-overlapping event-time buckets of English Wikipedia article edits.")
    window_chart(window_rows(windows), "edit_count", "Edits per window")
    st.markdown("#### Ten-minute sliding windows")
    st.caption("Overlapping windows advancing every two minutes. Each chart uses Spark's raw-event watermark status.")
    window_chart(window_rows(sliding), "edit_count", "Edits per window")
    st.markdown("#### Two-minute repeat-edit sessions")
    st.caption("Closed sessions containing at least two edits on the same article. End includes the inactivity gap; the three editor counts sum to the session edit count.")
    rows = [{"Article": row.get("title"), "Start": row.get("session_window", {}).get("start"),
             "End": row.get("session_window", {}).get("end"), "Edits": row.get("edit_count"),
             "Bot-marked": row.get("bot_edits"), "Unflagged": row.get("human_edits"),
             "Unknown": row.get("unknown_bot_edits"), "Status": row.get("status")} for row in sessions]
    table(sorted(rows, key=lambda row: row["Start"] or "", reverse=True)[:100])


def total(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) if values else None


def show_drift(report):
    if not report:
        st.info("Waiting for live drift metrics.")
        return
    st.caption(f"{report.get('model_version') or 'Model'} · updated {report.get('updated_at_utc') or '—'}")
    is_diff = report.get("reference_dataset") == "WETBench"
    reference = "WETBench" if is_diff else "GEN"
    vocabulary = ("Edit features", "Track B uses the size and structure of the change and the words added.")
    if not is_diff:
        vocabulary = ("OOV drift", "Compare the share of unseen Track A word tokens with the pooled GEN test baseline.")
    interpretation_key((
        ("Mean score shift", f"Compare the capture mean with the human and AI examples in {reference}."),
        vocabulary,
        ("Bot anomalies", "Bot-marked revisions at or above the model threshold. Examine the edit summary and changed text for context."),
    ), "Differences can reflect vocabulary, topics, edit lengths or task changes. The default replay fixture uses synthetic examples. Live edits have unknown AI authorship.")
    a, b, c = st.columns(3)
    a.metric("Capture mean score", number(report.get("live_mean_score")))
    if is_diff:
        b.metric("At or above threshold", percent(report.get("live_high_score_share")))
    else:
        b.metric("Capture OOV rate", percent(report.get("live_mean_oov_rate")))
    c.metric("Scored revisions", number(report.get("live_scored_count"), 0))
    comparisons = [{"Measure": "Mean score", "Capture": number(report.get("live_mean_score")),
            "Human reference": number(report.get("baseline_human_mean_score")),
            "AI reference": number(report.get("baseline_ai_mean_score"))}]
    if not is_diff:
        comparisons[0]["Pooled reference"] = "—"
        comparisons.append({"Measure": "OOV rate", "Capture": percent(report.get("live_mean_oov_rate")),
                            "Human reference": "—", "AI reference": "—", "Pooled reference": percent(report.get("baseline_oov_rate"))})
    table(comparisons)
    if is_diff:
        st.caption("Track B alerts require at least five scored revisions and a mean above the WETBench AI reference mean.")
    if report.get("model_version") == "tfidf-v1":
        st.caption("Track A alerts require at least five scored revisions. OOV alerts when the increase exceeds 15 percentage points. Score drift alerts when the mean exceeds the offline AI reference mean.")
    if report.get("oov_drift_alert"):
        st.warning("Out-of-vocabulary rate has increased relative to the offline baseline.")
    if report.get("score_shift_alert"):
        st.warning("Mean live score exceeds the offline AI baseline.")
    st.markdown("#### High-scoring bot-marked revisions")
    st.caption(f"{number(report.get('high_scoring_bot_anomaly_count'), 0)} flagged revisions. Inspect their summaries and prose before interpreting the scores.")
    for row in report.get("high_scoring_bot_anomalies", []):
        with st.expander(f"{row.get('title') or 'Untitled'} · score {number(row.get('ai_score', row.get('diff_score')))}"):
            st.text(f"Editor: {row.get('user') or 'Unavailable'}")
            st.text(f"Edit summary: {row.get('comment') or 'Unavailable'}")
            st.text(row.get("after_clean_preview") or "No preview available.")
            explanation(row.get("diff_explanation") or row.get("explanation"))


def show_health(stages, batches, scores, failures, drift):
    section_heading("04", "Pipeline health and live drift")
    st.markdown("#### Raw event reconciliation")
    fields = (("Received", "received"), ("Valid article edits", "valid_enwiki_edits"),
              ("Filtered traffic", "filtered_non_enwiki"), ("Invalid · DLQ", "invalid_total"))
    cols = st.columns(4)
    for col, (label, field) in zip(cols, fields):
        col.metric(label, number(total(stages, field), 0))
    interpretation_key((
        ("Valid", "English article edits with usable timestamps and distinct positive revision IDs."),
        ("Filtered", "Other languages, namespaces or types of Wikipedia activity outside the analysis criteria."),
        ("Invalid · DLQ", "Malformed records or missing essential fields. Spark stores these separately for inspection in its dead-letter output."),
    ), "Received = valid + filtered + invalid, before deduplication. Revision retrieval operates on a sampled subset.", title="Reading the raw-event reconciliation")
    if stages:
        counts = [{"Stage": label, "Records": total(stages, field)} for label, field in fields[1:]]
        chart = alt.Chart(pd.DataFrame(counts)).mark_bar(cornerRadiusEnd=6, size=18).encode(
            y=alt.Y("Stage:N", title=None, sort=[label for label, _ in fields[1:]]),
            x=alt.X("Records:Q", title="Raw records", scale=alt.Scale(zero=True),
                    axis=alt.Axis(format=",d", tickMinStep=1, tickCount=6)),
            color=alt.Color("Stage:N", scale=alt.Scale(domain=[label for label, _ in fields[1:]],
                                                        range=["#0f766e", "#a78bfa", "#d2a74e"]), legend=None),
            tooltip=["Stage:N", alt.Tooltip("Records:Q", format=",.0f")],
        ).properties(height=128)
        display_chart(chart)
        st.caption("Valid, filtered and invalid records reconcile to the received raw-event count before deduplication.")
    st.markdown("#### Sampled revisions")
    attempted, fetched, usable = (total(batches, field) for field in ("attempted", "fetched", "usable_prose"))
    delays = [row["end_to_end_delay"] for row in scores if row.get("end_to_end_delay") is not None]
    a, b, c, d = st.columns(4)
    a.metric("Retrieval attempts", number(attempted, 0))
    b.metric("Diff success", percent(ratio(fetched or 0, attempted)))
    c.metric("Prose yield · per fetched", percent(ratio(usable or 0, fetched)))
    d.metric("Mean live delay", f"{number(ratio(sum(delays), len(delays)), 1)} s" if delays else "—")
    interpretation_key((
        ("Attempted → fetched", "Diff success = fetched comparisons ÷ attempted retrievals."),
        ("Fetched → usable prose", "Prose yield = stored prose candidates ÷ fetched comparisons. Some candidates still lack sufficient model input."),
        ("Live delay", "Average seconds from the source event time until Spark processes a stored revision. Replay delays are unavailable."),
    ), "Use the per-editor table to assess retrieval success and sample availability for each group.", title="Reading the revision metrics")
    group_rows = []
    for label, prefix in (("Bot-marked", "bot"), ("Unflagged", "human"), ("Unknown", "unknown_bot")):
        group_attempted = total(batches, prefix + "_attempted")
        group_fetched = total(batches, prefix + "_fetched")
        group_usable = total(batches, prefix + "_usable")
        group_rows.append({"Editor flag": label, "Attempted": group_attempted, "Fetched": group_fetched,
                           "Usable prose": group_usable, "Diff success": percent(ratio(group_fetched or 0, group_attempted)),
                           "Prose yield": percent(ratio(group_usable or 0, group_fetched))})
    table(group_rows)
    st.caption("Revision outcomes describe the sampled population. Replay latency is excluded by Spark.")
    with st.expander(f"Failed revision retrievals ({len(failures)})"):
        table(failures[-100:][::-1])
    st.markdown("#### Model drift")
    if drift.get("model_version") or "live_scored_count" in drift:
        show_drift(drift)
        if isinstance(drift.get("track_b"), dict):
            st.divider()
            show_drift(drift["track_b"])
    else:
        reports = [value for value in drift.values() if isinstance(value, dict) and "live_scored_count" in value]
        if reports:
            for report in reports:
                show_drift(report)
        else:
            show_drift({})


def benchmark_row(name, metadata, metrics):
    return {"Model": name, "Test examples": metrics.get("n_total"), "ROC AUC": metrics.get("roc_auc"),
            "Threshold": metadata.get("frozen_threshold", metrics.get("threshold_used")),
            "Precision": metrics.get("precision"), "Recall": metrics.get("recall"),
            "F1": metrics.get("f1"), "False positive rate": metrics.get("fpr")}


def show_benchmarks(text, diff):
    section_heading("05", "Offline model benchmarks")
    st.caption("Controlled evaluation on published datasets. The live stream has no equivalent AI-authorship ground truth.")
    interpretation_key((
        ("ROC AUC", "How reliably the model ranks labeled AI above human examples. 0.5 = chance ranking, 1 = perfect ranking."),
        ("Precision", "Of flagged test examples, the proportion labeled AI."),
        ("Recall", "Of all AI-labeled test examples, the proportion flagged."),
        ("False positive rate", "Of all human-labeled examples, the proportion incorrectly flagged."),
        ("F1 and threshold", "F1 balances precision and recall. The threshold is chosen on validation data and frozen for test evaluation."),
    ), "Compare benchmark results within the same dataset and evaluation protocol. The frozen thresholds define flags, while AUC uses the ranking across thresholds.")
    with st.container(key="benchmark-gen"):
        st.subheader("GEN · Wikipedia rewrite detection")
        gen = text.get("gen_test", {}).get("overall", {})
        if gen:
            st.metric("Track A ROC AUC", number(gen.get("roc_auc")))
            table([benchmark_row("Track A · tfidf-v1", text, gen)])
        else:
            st.info("GEN metadata unavailable.")
        st.caption("GEN tests Track A on held-out Wikipedia passages and controlled AI rewrites. Higher AUC means better separation of these labeled classes.")
    with st.container(key="benchmark-mixset"):
        st.subheader("MixSet · Zero-shot transfer and human revision")
        mix = text.get("mixset_transfer", {})
        if mix:
            human = mix.get("pure_human_hwt", {})
            direct = mix.get("direct_ai_rewrites", {})
            revised = mix.get("human_revised_ai", {})
            table([{"Category": "Pure human", "Examples": human.get("count"), "Mean score": human.get("avg_score"), "Flagged share": human.get("fpr")},
                   {"Category": "Direct AI rewrite", "Examples": direct.get("count"), "Mean score": direct.get("avg_score"), "Flagged share": direct.get("recall")},
                   {"Category": "Human-revised AI", "Examples": revised.get("unique_count"), "Mean score": revised.get("avg_score"), "Flagged share": revised.get("recall")}])
            st.caption("MixSet tests transfer to a different dataset. Flagged share is the false positive rate for pure human text and recall for the AI-derived groups.")
            st.caption(mix.get("corpus_note", ""))
            st.caption(revised.get("genre_mismatch_warning", ""))
            with st.expander("Low-scoring human-revised AI examples"):
                for example in revised.get("lowest_scoring_examples", [])[:3]:
                    st.markdown(f"**{example.get('mixset_category', 'Example')} · score {number(example.get('ai_score'))}**")
                    a, b = st.columns(2)
                    with a:
                        st.caption("Original")
                        st.text(example.get("original_preview", ""))
                    with b:
                        st.caption("After human revision")
                        st.text(example.get("revised_preview", ""))
                    explanation(example.get("explanation"))
        else:
            st.info("MixSet metadata unavailable.")
    with st.container(key="benchmark-wetbench"):
        st.subheader("WETBench · English neutrality revisions")
        wet = diff.get("wetbench_test", {})
        if wet:
            track_b = wet.get("overall_1to1", {})
            track_a = wet.get("track_a_text_only_comparison", {})
            a, b = st.columns(2)
            a.metric("Track B ROC AUC", number(track_b.get("roc_auc")))
            b.metric("Track A ROC AUC", number(track_a.get("roc_auc")))
            if track_a.get("roc_auc") is not None and track_b.get("roc_auc") is not None:
                aucs = pd.DataFrame([{"Track": "Track A", "AUC": track_a["roc_auc"]},
                                     {"Track": "Track B", "AUC": track_b["roc_auc"]}])
                bars = alt.Chart(aucs).mark_bar(cornerRadiusEnd=6, size=20).encode(
                    y=alt.Y("Track:N", title=None, sort=["Track A", "Track B"]),
                    x=alt.X("AUC:Q", title="ROC AUC", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=6)),
                    color=alt.Color("Track:N", scale=alt.Scale(domain=["Track A", "Track B"], range=["#9270d3", "#62a78b"]), legend=None),
                    tooltip=["Track:N", alt.Tooltip("AUC:Q", format=".3f")],
                )
                reference = alt.Chart(pd.DataFrame([{"Chance": 0.5}])).mark_rule(color="#867b9d", strokeDash=[4, 4]).encode(x=alt.X("Chance:Q", title=None))
                display_chart((bars + reference).properties(height=92))
                st.caption("The dashed line marks chance-level ranking (AUC 0.5). Both bars use the same WETBench test set and scale.")
            table([benchmark_row("Track B · diff-v1", diff, track_b), benchmark_row("Track A · tfidf-v1", text, track_a)])
            st.caption("WETBench compares both tracks on the same aligned human and LLM neutrality edits. Track B was trained for these changes. Track A transfers its text-only GEN model to this task.")
        else:
            st.info("WETBench metadata unavailable.")


st.set_page_config(page_title="Wikipedia Revision Analysis and Machine Learning", layout="wide")
st.markdown("""
<style>
.stApp {
    background:radial-gradient(ellipse at 92% 3%,#eee8fb 0%,transparent 34%),#f7f6fb;
    color:#1e1b2e;
}
.st-key-hero, .st-key-feed-status, .st-key-diff-panel,
.st-key-benchmark-gen, .st-key-benchmark-mixset, .st-key-benchmark-wetbench,
[data-testid="stMetric"] {
    background:linear-gradient(155deg,#fff 45%,#fbfaff); color:#1e1b2e;
    border:1px solid #e1dced; border-radius:16px;
    box-shadow:0 3px 14px rgba(62,42,100,.045),0 1px 3px rgba(62,42,100,.035);
}
.st-key-hero, .st-key-feed-status, .st-key-diff-panel,
.st-key-benchmark-gen, .st-key-benchmark-mixset, .st-key-benchmark-wetbench {padding:1.1rem 1.3rem;}
.st-key-hero {
    background:radial-gradient(ellipse at 92% -16%,#e5dafb 0%,transparent 58%),linear-gradient(120deg,#fff 3%,#f3edff 100%);
    margin-bottom:.2rem; padding:1.35rem 1.55rem; border-color:#dcd2ef;
}
.st-key-hero h1 {color:#261b39; font-size:clamp(1.85rem,3.2vw,2.7rem); line-height:1.15; letter-spacing:-.045em; padding:.15rem 0 .25rem;}
.st-key-hero p {color:#4c4668; max-width:86ch; font-size:1rem; line-height:1.62;}
.hero-kicker {display:inline-block; padding:.3rem .75rem; border-radius:999px; background:#ede9fe; color:#5b21b6; font-weight:700; font-size:.78rem; border:1px solid #dfd5f7;}
.pipeline-map {display:flex; align-items:center; flex-wrap:wrap; gap:.4rem; margin:.1rem 0 .3rem;}
.pipeline-node {display:grid; gap:.16rem; padding:.48rem .7rem; border:1px solid #e4dbf3; border-radius:10px; background:rgba(255,255,255,.82); flex:1 1 7rem; min-width:0;}
.pipeline-node strong {font-size:.8rem; color:#46386a; font-weight:700;}
.pipeline-node small {font-size:.69rem; color:#716881; line-height:1.32;}
.pipeline-node:last-child {background:#e8f4eb; border-color:#d0e7d6;}
.pipeline-arrow {color:#9e87cd; font-size:1.06rem; font-weight:600; flex:none;}
.st-key-feed-status {padding:.8rem 1.15rem 1.1rem;}
.feed-grid {display:grid; grid-template-columns:1.25fr 1fr; gap:1rem; align-items:center;}
.feed-item {display:grid; gap:.3rem; min-width:0;}
.feed-label {font-size:.77rem; font-weight:650; color:#6b6280;}
.feed-value {font-size:.97rem; font-weight:650; color:#322744; overflow-wrap:anywhere;}
.feed-refresh {display:flex; align-items:center; gap:.45rem;}
.refresh-dot {width:.48rem; height:.48rem; flex:none; border-radius:50%; background:#4d9d76; box-shadow:0 0 0 4px #e4f3e8;}
.feed-rate {font-size:.73rem; font-weight:500; color:#797086;}
[data-testid="stMetric"] {padding:.78rem 1rem;}
[data-testid="stMetricLabel"] {color:#514962; font-weight:600;}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums; letter-spacing:-.035em; color:#302447;}
.st-key-score-overview [data-testid="stMetric"] {border-top:3px solid #b7a0e3;}
.st-key-score-overview [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {border-top-color:#9070d2;}
.st-key-score-overview [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {border-top-color:#85bba5;}
[data-testid="stTabs"] [role="tablist"] {gap:clamp(.65rem,2vw,1.35rem);}
[data-testid="stTabs"] [role="tab"] {color:#4c4668; font-weight:700; transition:color .15s ease;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTab"][data-selected], [data-testid="stTab"][data-selected] p,
[data-testid="stTab"][data-hovered] {color:#6d28d9 !important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTab"][data-selected] .react-aria-SelectionIndicator {background-color:#7c3aed !important;}
.section-label {display:flex; align-items:center; gap:.7rem; margin:.2rem 0 .78rem;}
.section-number {display:inline-grid; place-items:center; width:2rem; height:2rem; flex:none; border-radius:11px; background:#eee8fb; color:#5b21b6; font-weight:750; font-size:.88rem; border:1px solid #e4daf6;}
.section-title {min-width:0; flex:1; color:#261b39; font-size:clamp(1.1rem,2vw,1.44rem); font-weight:700; line-height:1.22;}
.interpretation-key {background:linear-gradient(120deg,#f7f3ff,#fdfcff); border:1px solid #e6dff2; border-left:3px solid #b6a0dd; border-radius:12px; padding:.68rem .82rem; margin-bottom:.45rem;}
.key-title {display:flex; align-items:center; gap:.45rem; color:#5b4590; font-size:.8rem; font-weight:750; margin:0 0 .58rem;}
.key-title::before {content:""; width:.22rem; height:.85rem; border-radius:4px; background:#a78bda; flex:none;}
.key-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr)); gap:.55rem;}
.key-item {display:grid; align-content:start; gap:.22rem; border:1px solid #ebe5f5; border-radius:9px; padding:.45rem .6rem; background:rgba(255,255,255,.86);}
.key-item strong {font-size:.77rem; font-weight:700; color:#46386a; line-height:1.35;}
.key-item span {font-size:.75rem; color:#625a73; line-height:1.48;}
.key-note {font-size:.74rem; line-height:1.5; color:#625a73; margin-top:.66rem; padding-top:.56rem; border-top:1px solid #e8e1f3;}
.revision-meta {display:flex; align-items:center; flex-wrap:wrap; gap:.45rem; margin:.05rem 0 .2rem;}
.revision-time {color:#716881; font-size:.79rem; margin-right:.25rem; font-variant-numeric:tabular-nums;}
.revision-tag, .score-indicator {display:inline-flex; align-items:center; border-radius:7px; padding:.24rem .55rem; font-size:.75rem; font-weight:650; border:1px solid transparent;}
.filter-legend {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.7rem; margin-bottom:.45rem;}
.filter-guide {background:#fff; border:1px solid #e6e1ee; border-radius:11px; padding:.7rem .85rem; color:#514962; font-size:.8rem; line-height:1.55;}
.filter-guide > strong {color:#46386a; font-size:.85rem;}
.filter-guide ul {list-style:none; margin:.48rem 0; padding:0; display:grid; gap:.3rem;}
.filter-guide li {font-size:.77rem; line-height:1.5;}
.filter-guide .revision-tag {margin-right:.25rem; padding:.13rem .38rem;}
.filter-guide small {display:block; color:#716881; font-size:.72rem;}
.tag-editor, .score-below {background:#e2f2dc; color:#355b39; border-color:#c9e4c3;}
.tag-size, .score-above {background:#f9edc9; color:#725b27; border-color:#efdfa8;}
.tag-source, .score-unavailable {background:#ede9f7; color:#625477; border-color:#e1daee;}
.st-key-model-score-violet, .st-key-model-score-teal {padding:.9rem 1rem; min-height:14.25rem; border-radius:14px; border:1px solid #e1dced;}
.st-key-model-score-violet {background:linear-gradient(145deg,#f9f6ff,#f1ebfc);}
.st-key-model-score-teal {background:linear-gradient(145deg,#f5faf7,#eaf5ef); border-color:#dcebe1;}
:is(.st-key-model-score-violet,.st-key-model-score-teal) [data-testid="stMetric"] {background:transparent; box-shadow:none; border:0; padding:0;}
.score-threshold span {position:absolute; bottom:100%; left:50%; transform:translateX(-50%); white-space:nowrap; font-size:.86rem; font-weight:650; color:#423957;}
.score-meter {height:.64rem; background:rgba(78,55,126,.13); position:relative; border-radius:999px; margin:1.6rem 0 0;}
.score-fill {height:100%; display:block; border-radius:inherit; background:linear-gradient(90deg,#c7b5ee,#8965d4);}
.score-meter.teal .score-fill {background:linear-gradient(90deg,#b8dfc7,#4d9d76);}
.score-threshold {position:absolute; top:-.2rem; bottom:-.2rem; width:2px; background:#514666; border-radius:2px; transform:translateX(-1px);}
.score-scale {display:flex; justify-content:space-between; color:#81778e; font-size:.67rem; font-variant-numeric:tabular-nums; margin:.32rem 0 .65rem;}
.st-key-revision-before, .st-key-revision-after {padding:.85rem 1rem; border-radius:12px; min-height:7rem;}
.st-key-revision-before {background:#f7f4fd; border:1px solid #e5dcf4; border-left:3px solid #b9a2e3;}
.st-key-revision-after {background:#f2f8f3; border:1px solid #dcebe1; border-left:3px solid #8bc4a7;}
.st-key-revision-before p, .st-key-revision-after p {letter-spacing:.005em;}
.contribution-list {display:grid; gap:.55rem; padding:.65rem .8rem; background:#fff; border:1px solid #e5dfef; border-radius:11px;}
.contribution-row {display:grid; grid-template-columns:minmax(5rem,1fr) minmax(3rem,1.3fr) 4.1rem; align-items:center; gap:.7rem;}
.contribution-term {color:#373047; font-size:.82rem; overflow-wrap:anywhere;}
.contribution-track {height:.48rem; background:#f0edf5; border-radius:999px; overflow:hidden;}
.contribution-fill {display:block; height:100%; border-radius:999px;}
.contribution-fill.positive {background:linear-gradient(90deg,#c7b5ee,#8965d4);}
.contribution-fill.negative {background:linear-gradient(90deg,#c1dfc8,#55a17a);}
.contribution-value {font-size:.76rem; text-align:right; color:#514962; font-variant-numeric:tabular-nums;}
[data-testid="stMultiSelect"] :is([data-tag], [data-baseweb="tag"]) {
    background:#e2f2dc !important; color:#355b39 !important; border:1px solid #c9e4c3;
}
.st-key-score_bands :is([data-tag], [data-baseweb="tag"]),
[data-testid="stMultiSelect"] [data-tag]:is([aria-label="8–24"], [aria-label="25–74"], [aria-label="75+"]) {
    background:#f9edc9 !important; color:#725b27 !important; border-color:#efdfa8;
}
[data-testid="stMultiSelect"] :is([data-tag], [data-baseweb="tag"]) :is(span, svg, button) {color:inherit !important;}
[data-testid="stMultiSelect"] [data-focus-within]:has([data-testid="stMultiSelectTagsContainer"]) {border-color:#9c85d4 !important;}
[data-testid="stMultiSelect"] [data-tag]:focus-visible {box-shadow:0 0 0 2px #9c85d4 !important;}
[data-testid="stSelectbox"] [data-focus-within] {border-color:#9c85d4 !important;}
[data-testid="stRadio"] label[data-selected] [class*="ex50key4"],
[data-testid="stRadioOption"][data-selected] [class*="ex50key4"] {background:#9270d3 !important; border-color:#9270d3 !important;}
[data-testid="stDataFrame"] {border-radius:11px; overflow:hidden;}
[data-testid="stVegaLiteChart"] {background:#fff; border:1px solid #e6e1ee; border-radius:12px; box-shadow:0 2px 9px rgba(62,42,100,.04);}
[data-testid="stExpander"] details {border-color:#e1dced; border-radius:11px; background:#fff;}
[data-testid="stLinkButton"] a {border-color:#d6c9ef; color:#5b4590; background:#f9f6ff; border-radius:9px;}
[data-testid="stLinkButton"] a:hover {color:#5b21b6; border-color:#b9a2e3; background:#f1eafa;}
[data-testid="stText"] {white-space:pre-wrap; overflow-wrap:anywhere;}
.model-guide {background:#f5f2fc; border:1px solid #ded5ef; border-radius:12px; padding:1rem; margin-bottom:.8rem; color:#423957;}
.model-guide > strong {font-size:1.18rem; color:#352458;}
.threshold-guide .guide-grid {grid-template-columns:repeat(2,minmax(0,1fr));}
.threshold-guide p {font-size:1rem; line-height:1.55; margin:.6rem 0 0; color:#423957;}
@media (max-width: 980px) {
    .threshold-guide .guide-grid {grid-template-columns:1fr;}
}
.guide-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin:.8rem 0;}
.guide-panel {background:white; border:1px solid #e1dced; border-top:4px solid #9183ae; border-radius:6px; padding:.9rem; font-size:.96rem; line-height:1.45;}
.guide-panel b {display:block; font-size:1.04rem; color:#302447;}
.guide-a {border-top-color:#9070d2;}
.guide-b {border-top-color:#52a681;}
.guide-flow,.guide-scale,.guide-range,.guide-legend {display:flex; align-items:center; gap:.45rem; flex-wrap:wrap;}
.guide-flow {margin:.75rem 0; font-weight:650;}
.guide-flow span {padding:.32rem .55rem; background:#eee8fb; border-radius:4px; color:#563b8c;}
.guide-b .guide-flow span {background:#e2f2e8; color:#235f47;}
.guide-scale,.guide-range {justify-content:space-between; font-weight:600;}
.guide-scale {margin-top:.55rem; gap:.7rem;}
.guide-scale::before {content:""; order:1; flex:1; height:.5rem; background:linear-gradient(90deg,#e1d9f6,#7450ba);}
.guide-scale span:last-child {order:2;}
.guide-range {font-size:.87rem; margin-bottom:.55rem;}
.guide-legend {gap:.65rem; font-size:.92rem;}
.guide-legend .score-indicator {font-size:.88rem; border-radius:5px;}
.guide-legend .score-unavailable {background:#ececf0; color:#494955; border-color:#dadbe1;}
@media (max-width: 980px) {
    .guide-grid {grid-template-columns:1fr;}
}
@media (max-width: 720px) {
    .st-key-hero, .st-key-feed-status, .st-key-diff-panel,
    .st-key-benchmark-gen, .st-key-benchmark-mixset, .st-key-benchmark-wetbench {padding:.8rem;}
    .feed-grid {grid-template-columns:1fr; gap:.65rem;}
    .key-grid {grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));}
    .filter-legend {grid-template-columns:1fr;}
    .pipeline-arrow {display:none;}
    .pipeline-node {flex:1 1 7rem;}
    .contribution-row {grid-template-columns:minmax(3rem,1fr) minmax(2rem,1fr) 3.7rem; gap:.4rem;}
}
</style>
""", unsafe_allow_html=True)

with st.container(key="hero"):
    st.markdown('<span class="hero-kicker">Step 4 · Streaming ML</span>', unsafe_allow_html=True)
    st.title("Wikipedia Revision Analysis and Machine Learning")
    st.markdown(
        "Explore sampled English Wikipedia revisions, compare **text-based** and **revision-based** model scores, "
        "and follow editing activity through the streaming pipeline."
    )
    st.markdown(
        '<div class="pipeline-map" aria-label="Streaming architecture">'
        '<div class="pipeline-node"><strong>Wikimedia</strong><small>Recent changes</small></div><span class="pipeline-arrow" aria-hidden="true">→</span>'
        '<div class="pipeline-node"><strong>Kafka</strong><small>Raw events + revision retrieval</small></div><span class="pipeline-arrow" aria-hidden="true">→</span>'
        '<div class="pipeline-node"><strong>Spark</strong><small>Validation + event-time windows</small></div><span class="pipeline-arrow" aria-hidden="true">→</span>'
        '<div class="pipeline-node"><strong>ML inference</strong><small>Track A + Track B scores</small></div><span class="pipeline-arrow" aria-hidden="true">→</span>'
        '<div class="pipeline-node"><strong>Dashboard</strong><small>Results + explanations</small></div></div>',
        unsafe_allow_html=True,
    )

output_path = Path(st.sidebar.text_input("Spark output folder", value=os.getenv("OUTPUT_BASE", "output"))).expanduser()
if not output_path.is_absolute():
    output_path = ROOT / output_path
st.sidebar.caption("Select output/live or output/replay if Spark writes to a separate capture folder.")


@st.fragment(run_every="3s")
def dashboard():
    data = {}
    errors = []
    for name, filename in FILES.items():
        data[name], error = read_file(output_path / filename, {} if name == "drift" else [])
        if error:
            errors.append(error)
    text, text_error = read_file(ROOT / "ml/model_metadata.json", {})
    diff, diff_error = read_file(ROOT / "ml/diff_model_metadata.json", {})
    errors.extend(error for error in (text_error, diff_error) if error)
    with st.container(key="feed-status"):
        source = output_path.relative_to(ROOT) if output_path.is_relative_to(ROOT) else output_path
        st.markdown(
            '<div class="feed-grid">'
            '<div class="feed-item"><span class="feed-label">Spark output</span>'
            f'<span class="feed-value">{escape(str(source))}</span></div>'
            '<div class="feed-item"><span class="feed-label">Dashboard refresh</span>'
            f'<div class="feed-refresh"><span class="refresh-dot"></span><span class="feed-value">{datetime.now(timezone.utc):%H:%M:%S} UTC</span>'
            '<span class="feed-rate">· every 3 seconds</span></div></div></div>',
            unsafe_allow_html=True,
        )
    if not output_path.is_dir():
        st.info("Waiting for Spark to create the selected output folder.")
    for error in errors:
        st.warning(error)
    tabs = st.tabs(("Live Scored Diffs", "Bot vs Unflagged", "Stream Windows", "Pipeline Health & Drift", "Offline Benchmarks"))
    with tabs[0]:
        show_scores(data["scores"])
    with tabs[1]:
        show_score_windows(data["score_windows"])
    with tabs[2]:
        show_stream_windows(data["windows"], data["sliding"], data["sessions"])
    with tabs[3]:
        show_health(data["stages"], data["batches"], data["scores"], data["failures"], data["drift"])
    with tabs[4]:
        show_benchmarks(text, diff)


dashboard()
