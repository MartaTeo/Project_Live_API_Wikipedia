import json
import time
import urllib.request
from collections import Counter, deque
import streamlit as st

st.set_page_config(page_title="Wikipedia Live Pulse", layout="wide")

st.markdown("""
<style>
  .stApp { background-color: #f6f5fa; color: #1e1b2e; }
  div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dcd7ec;
    border-radius: 8px;
    padding: 0.8rem 1rem;
  }
  .card-box {
    background: #ffffff;
    border: 1px solid #dcd7ec;
    border-radius: 8px;
    padding: 1.1rem 1.25rem;
  }
  .bar-row { margin-bottom: 0.85rem; }
  .bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.88rem;
    font-weight: 600;
    color: #1e1b2e;
  }
  .bar-desc {
    font-size: 0.77rem;
    color: #64607a;
    margin-bottom: 0.25rem;
  }
  .bar-track {
    width: 100%;
    height: 11px;
    background: #ede9fe;
    border-radius: 6px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    background: #7c3aed;
    border-radius: 6px;
    transition: width 0.3s ease;
  }
  .bar-fill-soft { background: #a78bfa; }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    font-size: 0.8rem;
    color: #4c4668;
    margin-top: 0.5rem;
  }
  .legend-item { display: inline-flex; align-items: center; gap: 0.35rem; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .vhist-wrap {
    display: flex;
    justify-content: center;
    align-items: flex-end;
    gap: 1.25rem;
    height: 110px;
    padding-top: 0.5rem;
    border-bottom: 1.5px solid #dcd7ec;
  }
  .vhist-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 44px;
    height: 100%;
    justify-content: flex-end;
  }
  .vhist-bar {
    width: 28px;
    border-radius: 4px 4px 0 0;
    transition: height 0.3s ease;
  }
  .vhist-pct { font-size: 0.72rem; font-weight: 700; color: #1e1b2e; margin-bottom: 0.2rem; }
  .vhist-labels {
    display: flex;
    justify-content: center;
    gap: 1.25rem;
    margin-top: 0.35rem;
    font-size: 0.75rem;
    font-weight: 600;
    color: #64607a;
  }
  .vhist-labels span { width: 44px; text-align: center; }
</style>
""", unsafe_allow_html=True)

st.title("Wikipedia Live Stream Pulse")
st.caption("Real-time Wikimedia `recentchange` SSE monitor — action labels, explanations & live trends")

URL = "https://stream.wikimedia.org/v2/stream/recentchange"
HEADERS = {"User-Agent": "M2-IASO-Live-Dashboard/1.0 (student-project)"}

ACTION_INFO = {
    "edit": ("Modification to an existing Wikipedia page", "#6d28d9"),
    "categorize": ("Category tag added or removed (mostly bots)", "#a78bfa"),
    "log": ("Admin/system action (delete, block, file upload)", "#64748b"),
    "new": ("Creation of a brand-new page", "#c084fc"),
}

LANG_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "ja": "Japanese", "zh": "Chinese", "pl": "Polish", "nl": "Dutch",
    "ar": "Arabic", "tr": "Turkish", "uk": "Ukrainian", "cs": "Czech",
    "sv": "Swedish", "ko": "Korean", "vi": "Vietnamese", "fa": "Persian",
    "hu": "Hungarian", "fi": "Finnish", "no": "Norwegian", "da": "Danish",
    "he": "Hebrew", "id": "Indonesian", "ca": "Catalan", "el": "Greek",
    "commons": "Commons (Media)", "wikidata": "Wikidata",
}

kpi_placeholder = st.empty()
charts_placeholder = st.empty()
vhist_placeholder = st.empty()
trend_placeholder = st.empty()
delta_placeholder = st.empty()
edit_analysis_placeholder = st.empty()
feed_placeholder = st.empty()
windows_placeholder = st.empty()
lang_placeholder = st.empty()

types_count = Counter({"edit": 0, "categorize": 0, "log": 0, "new": 0})
tick_count = Counter({"edit": 0, "categorize": 0, "log": 0, "new": 0})
actor_count = Counter({"Human": 0, "Bot": 0})
label_actor = {k: {"Human": 0, "Bot": 0} for k in ACTION_INFO}
wiki_edits = Counter()
edit_stats = {"total_edits": 0, "minor": 0, "anon": 0, "no_comment": 0, "abs_bytes": 0}
top_additions = []
top_deletions = []
history = deque(maxlen=30)
delta_history = deque(maxlen=30)
byte_events = deque()  # (timestamp, delta_b)
lang_events = deque()  # (timestamp, lang)
tick_added = 0
tick_deleted = 0
recent_events = deque(maxlen=8)
total = 0
start_time = time.time()
last_ui_update = 0.0


def render_action_bars(t_counts, l_actor, total_count):
    rows = []
    for label, count in t_counts.items():
        pct = (count / total_count * 100) if total_count else 0.0
        h_cnt = l_actor[label]["Human"]
        b_cnt = l_actor[label]["Bot"]
        h_pct = (h_cnt / total_count * 100) if total_count else 0.0
        b_pct = (b_cnt / total_count * 100) if total_count else 0.0
        desc = ACTION_INFO[label][0]
        rows.append(
            f'<div class="bar-row">'
            f'  <div class="bar-label"><span>{label}</span><span>{count:,} ({pct:.1f}%)</span></div>'
            f'  <div class="bar-desc">{desc}</div>'
            f'  <div class="bar-track" style="display:flex;">'
            f'    <div style="width:{h_pct:.1f}%;height:100%;background:#7c3aed;transition:width 0.3s ease;"></div>'
            f'    <div style="width:{b_pct:.1f}%;height:100%;background:#c4b5fd;transition:width 0.3s ease;"></div>'
            f'  </div>'
            f'</div>'
        )
    legend = (
        '<div class="legend" style="margin-top:0.4rem;">'
        '  <span class="legend-item"><span class="dot" style="background:#7c3aed"></span>Human</span>'
        '  <span class="legend-item"><span class="dot" style="background:#c4b5fd"></span>Bot</span>'
        '</div>'
    )
    return f'<div class="card-box">{"".join(rows)}{legend}</div>'


def render_bars(items, total_count, soft=False, with_desc=False):
    fill_cls = "bar-fill bar-fill-soft" if soft else "bar-fill"
    rows = []
    for label, count in items:
        pct = (count / total_count * 100) if total_count else 0.0
        desc_html = f'<div class="bar-desc">{ACTION_INFO[label][0]}</div>' if with_desc and label in ACTION_INFO else ""
        rows.append(
            f'<div class="bar-row">'
            f'  <div class="bar-label"><span>{label}</span><span>{count:,} ({pct:.1f}%)</span></div>'
            f'  {desc_html}'
            f'  <div class="bar-track"><div class="{fill_cls}" style="width:{pct:.1f}%"></div></div>'
            f'</div>'
        )
    return f'<div class="card-box">{"".join(rows)}</div>'


def render_svg_trend(hist):
    w, h, pad = 820, 190, 24
    if len(hist) < 2:
        return '<div class="card-box" style="color:#64607a;font-size:0.88rem;">Collecting live time-series points...</div>'

    max_val = max(max(pt.get(k, 0) for k in ACTION_INFO) for pt in hist)
    max_val = max(max_val, 5)
    n = len(hist)

    grid_lines = ""
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = h - pad - frac * (h - 2 * pad)
        grid_lines += f'<line x1="{pad}" y1="{y:.1f}" x2="{w - pad}" y2="{y:.1f}" stroke="#ede9fe" stroke-width="1"/>'

    polylines = ""
    for label, (_, color) in ACTION_INFO.items():
        pts = []
        for i, pt in enumerate(hist):
            x = pad + (i / (n - 1)) * (w - 2 * pad)
            y = h - pad - (pt.get(label, 0) / max_val) * (h - 2 * pad)
            pts.append(f"{x:.1f},{y:.1f}")
        polylines += f'<polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" points="{" ".join(pts)}"/>'

    legend = "".join(
        f'<span class="legend-item"><span class="dot" style="background:{color}"></span>{label}</span>'
        for label, (_, color) in ACTION_INFO.items()
    )

    return (
        f'<div class="card-box">'
        f'  <svg viewBox="0 0 {w} {h}" style="width:100%;height:190px;display:block;">'
        f'    {grid_lines}'
        f'    <line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#dcd7ec" stroke-width="1.5"/>'
        f'    {polylines}'
        f'  </svg>'
        f'  <div class="legend">{legend}<span style="margin-left:auto;color:#64607a;">Events per ~1s tick (max: {max_val})</span></div>'
        f'</div>'
    )


def render_vertical_hist(label, counts):
    tot = counts["Human"] + counts["Bot"]
    h_pct = (counts["Human"] / tot * 100) if tot else 0.0
    b_pct = (counts["Bot"] / tot * 100) if tot else 0.0
    return (
        f'<div class="card-box" style="text-align:center;">'
        f'  <div style="font-weight:700;font-size:0.95rem;color:#1e1b2e;margin-bottom:0.25rem;">{label}</div>'
        f'  <div class="vhist-wrap">'
        f'    <div class="vhist-col">'
        f'      <div class="vhist-pct">{h_pct:.0f}%</div>'
        f'      <div class="vhist-bar" style="height:{max(h_pct * 0.8, 2):.1f}%;background:#7c3aed;"></div>'
        f'    </div>'
        f'    <div class="vhist-col">'
        f'      <div class="vhist-pct">{b_pct:.0f}%</div>'
        f'      <div class="vhist-bar" style="height:{max(b_pct * 0.8, 2):.1f}%;background:#c4b5fd;"></div>'
        f'    </div>'
        f'  </div>'
        f'  <div class="vhist-labels"><span>Human</span><span>Bot</span></div>'
        f'</div>'
    )


def render_delta_svg(d_hist):
    w, h, pad = 820, 180, 24
    if len(d_hist) < 2:
        return '<div class="card-box" style="color:#64607a;font-size:0.88rem;">Collecting byte-delta evolution...</div>'

    max_val = max(max(pt["added"], pt["deleted"]) for pt in d_hist)
    max_val = max(max_val, 500)
    mid_y = h / 2
    half_h = (h - 2 * pad) / 2
    n = len(d_hist)
    bar_w = max((w - 2 * pad) / n * 0.6, 6)

    bars = ""
    for i, pt in enumerate(d_hist):
        x = pad + (i / max(n - 1, 1)) * (w - 2 * pad) - bar_w / 2
        add_h = (pt["added"] / max_val) * half_h
        del_h = (pt["deleted"] / max_val) * half_h
        if add_h > 0:
            bars += f'<rect x="{x:.1f}" y="{mid_y - add_h:.1f}" width="{bar_w:.1f}" height="{add_h:.1f}" rx="2" fill="#7c3aed"/>'
        if del_h > 0:
            bars += f'<rect x="{x:.1f}" y="{mid_y:.1f}" width="{bar_w:.1f}" height="{del_h:.1f}" rx="2" fill="#c4b5fd"/>'

    return (
        f'<div class="card-box">'
        f'  <svg viewBox="0 0 {w} {h}" style="width:100%;height:180px;display:block;">'
        f'    <line x1="{pad}" y1="{mid_y}" x2="{w - pad}" y2="{mid_y}" stroke="#dcd7ec" stroke-width="1.5"/>'
        f'    {bars}'
        f'  </svg>'
        f'  <div class="legend">'
        f'    <span class="legend-item"><span class="dot" style="background:#7c3aed"></span>Bytes Added (+)</span>'
        f'    <span class="legend-item"><span class="dot" style="background:#c4b5fd"></span>Bytes Deleted (-)</span>'
        f'    <span style="margin-left:auto;color:#64607a;">Peak per ~1s tick: {max_val:,} B</span>'
        f'  </div>'
        f'</div>'
    )


req = urllib.request.Request(URL, headers=HEADERS)

with urllib.request.urlopen(req, timeout=30) as resp:
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue

        e = json.loads(line[6:])
        etype = e.get("type", "other")
        if etype in types_count:
            types_count[etype] += 1
            tick_count[etype] += 1

        actor = "Bot" if e.get("bot") else "Human"
        actor_count[actor] += 1
        if etype in label_actor:
            label_actor[etype][actor] += 1
        total += 1

        length = e.get("length") or {}
        delta_b = None
        if length.get("new") is not None and length.get("old") is not None:
            delta_b = length["new"] - length["old"]
            byte_events.append((time.time(), delta_b))
            if delta_b >= 0:
                tick_added += delta_b
            else:
                tick_deleted += abs(delta_b)

        wiki = e.get("server_name", "")
        title = e.get("title", "")
        if wiki:
            parts = wiki.split(".")
            code = parts[1] if parts[0] == "www" and len(parts) > 1 else parts[0]
            if code not in {"commons", "wikidata", "meta", "species", "incubator", "mediawiki"}:
                lang = LANG_NAMES.get(code, code.upper())
                lang_events.append((time.time(), lang, actor))

        if etype == "edit":
            wiki_edits[wiki] += 1
            edit_stats["total_edits"] += 1
            if e.get("minor"):
                edit_stats["minor"] += 1
            user = e.get("user", "")
            if user and (user.replace(".", "").isdigit() or ":" in user):
                edit_stats["anon"] += 1
            if not (e.get("comment") or "").strip():
                edit_stats["no_comment"] += 1
            if delta_b is not None:
                edit_stats["abs_bytes"] += abs(delta_b)
                entry = (delta_b, wiki, title, user)
                if delta_b > 0:
                    top_additions.append(entry)
                    top_additions.sort(key=lambda x: x[0], reverse=True)
                    top_additions = top_additions[:3]
                elif delta_b < 0:
                    top_deletions.append(entry)
                    top_deletions.sort(key=lambda x: x[0])
                    top_deletions = top_deletions[:3]

        ts = e.get("meta", {}).get("dt", "")[11:19]
        wiki = e.get("server_name", "")
        title = e.get("title", "")
        if wiki:
            parts = wiki.split(".")
            code = parts[1] if parts[0] == "www" and len(parts) > 1 else parts[0]
            if code not in {"commons", "wikidata", "meta", "species", "incubator", "mediawiki"}:
                lang = LANG_NAMES.get(code, code.upper())
                lang_events.append((time.time(), lang, actor))
        recent_events.appendleft(f"[{ts}] {wiki:<20} | {actor:<5} | {etype:<10} | {title}")

        now = time.time()
        if now - last_ui_update >= 1.0:
            last_ui_update = now
            elapsed = max(now - start_time, 0.1)
            eps = total / elapsed

            history.append(dict(tick_count))
            tick_count.clear()
            delta_history.append({"added": tick_added, "deleted": tick_deleted})
            tick_added = 0
            tick_deleted = 0

            h_pct = (actor_count["Human"] / total) * 100
            b_pct = (actor_count["Bot"] / total) * 100

            with kpi_placeholder.container():
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Events", f"{total:,}")
                c2.metric("Speed", f"{eps:.1f} / sec")
                c3.metric("Humans", f"{actor_count['Human']:,}", f"{h_pct:.1f}%")
                c4.metric("Bots", f"{actor_count['Bot']:,}", f"{b_pct:.1f}%")

            with charts_placeholder.container():
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("4 Action Labels")
                    st.markdown(render_action_bars(types_count, label_actor, total), unsafe_allow_html=True)
                with col2:
                    st.subheader("Humans vs. Bots")
                    st.markdown(render_bars([("Human", actor_count["Human"]), ("Bot", actor_count["Bot"])], total, soft=True), unsafe_allow_html=True)

            with vhist_placeholder.container():
                st.subheader("Human / Bot Ratio per Action")
                cols = st.columns(4)
                for col, lbl in zip(cols, ACTION_INFO.keys()):
                    with col:
                        st.markdown(render_vertical_hist(lbl, label_actor[lbl]), unsafe_allow_html=True)

            with trend_placeholder.container():
                st.subheader("Action Labels Over Time (Live)")
                st.markdown(render_svg_trend(list(history)), unsafe_allow_html=True)

            with delta_placeholder.container():
                st.subheader("Edit Direction: Bytes Added vs. Deleted Over Time")
                st.markdown(render_delta_svg(list(delta_history)), unsafe_allow_html=True)

            with edit_analysis_placeholder.container():
                st.subheader("In-Depth Edit Analysis")
                ea1, ea2, ea3 = st.columns(3)
                te = max(edit_stats["total_edits"], 1)
                with ea1:
                    top_w = wiki_edits.most_common(5)
                    st.markdown(
                        '<div class="card-box"><div style="font-weight:700;margin-bottom:0.5rem;">Top Edited Wikis</div>'
                        + "".join(
                            f'<div class="bar-row" style="margin-bottom:0.5rem;">'
                            f'  <div class="bar-label" style="font-size:0.8rem;"><span>{w}</span><span>{c/te*100:.0f}%</span></div>'
                            f'  <div class="bar-track" style="height:8px;"><div class="bar-fill" style="width:{c/te*100:.1f}%"></div></div>'
                            f'</div>'
                            for w, c in top_w
                        )
                        + '<div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#64607a;margin-top:0.2rem;"><span>0%</span><span>50%</span><span>100%</span></div></div>',
                        unsafe_allow_html=True,
                    )
                with ea2:
                    risk_items = [
                        ("Minor edits", edit_stats["minor"] / te * 100),
                        ("Anonymous IP", edit_stats["anon"] / te * 100),
                        ("Empty comment", edit_stats["no_comment"] / te * 100),
                    ]
                    st.markdown(
                        '<div class="card-box"><div style="font-weight:700;margin-bottom:0.5rem;">Edit Risk &amp; Quality Signals</div>'
                        + "".join(
                            f'<div class="bar-row" style="margin-bottom:0.5rem;">'
                            f'  <div class="bar-label" style="font-size:0.8rem;"><span>{lbl}</span><span>{pct:.1f}%</span></div>'
                            f'  <div class="bar-track" style="height:8px;"><div class="bar-fill bar-fill-soft" style="width:{pct:.1f}%"></div></div>'
                            f'</div>'
                            for lbl, pct in risk_items
                        )
                        + '<div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#64607a;margin-top:0.2rem;"><span>0%</span><span>50%</span><span>100%</span></div></div>',
                        unsafe_allow_html=True,
                    )
                with ea3:
                    add_html = "".join(f'<div style="font-size:0.8rem;margin-bottom:0.2rem;"><b>+{d:,}B</b> &bull; {w} &bull; {t[:28]}</div>' for d, w, t, _ in top_additions) or '<div style="font-size:0.8rem;color:#64607a;">None yet</div>'
                    del_html = "".join(f'<div style="font-size:0.8rem;margin-bottom:0.2rem;"><b>{d:,}B</b> &bull; {w} &bull; {t[:28]}</div>' for d, w, t, _ in top_deletions) or '<div style="font-size:0.8rem;color:#64607a;">None yet</div>'
                    st.markdown(
                        f'<div class="card-box">'
                        f'  <div style="font-weight:700;margin-bottom:0.35rem;">Largest Additions</div>{add_html}'
                        f'  <div style="font-weight:700;margin:0.55rem 0 0.35rem;">Largest Deletions</div>{del_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            with feed_placeholder.container():
                st.subheader("Latest Live Events")
                st.code("\n".join(recent_events), language="text")

            with windows_placeholder.container():
                st.subheader("Time-Windowed Bytes Added & Deleted")
                cutoff_5m = now - 300
                while byte_events and byte_events[0][0] < cutoff_5m:
                    byte_events.popleft()

                w_data = []
                for w_label, secs in [("Last 30 Seconds", 30), ("Last 1 Minute", 60), ("Last 5 Minutes", 300)]:
                    w_cut = now - secs
                    w_add = sum(d for t, d in byte_events if t >= w_cut and d >= 0)
                    w_del = sum(abs(d) for t, d in byte_events if t >= w_cut and d < 0)
                    w_data.append((w_label, w_add, w_del))

                w_max = max(max(a, d) for _, a, d in w_data)
                w_max = max(w_max, 100)

                w_cols = st.columns(3)
                for col, (w_label, w_add, w_del) in zip(w_cols, w_data):
                    a_h = (w_add / w_max) * 80
                    d_h = (w_del / w_max) * 80
                    with col:
                        st.markdown(
                            f'<div class="card-box" style="text-align:center;">'
                            f'  <div style="font-weight:700;margin-bottom:0.35rem;color:#6d28d9;">{w_label}</div>'
                            f'  <div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#64607a;"><span>0 B</span><span>max {w_max:,} B</span></div>'
                            f'  <div class="vhist-wrap">'
                            f'    <div class="vhist-col">'
                            f'      <div class="vhist-pct">+{w_add:,}B</div>'
                            f'      <div class="vhist-bar" style="height:{max(a_h, 2):.1f}%;background:#7c3aed;"></div>'
                            f'    </div>'
                            f'    <div class="vhist-col">'
                            f'      <div class="vhist-pct">-{w_del:,}B</div>'
                            f'      <div class="vhist-bar" style="height:{max(d_h, 2):.1f}%;background:#c4b5fd;"></div>'
                            f'    </div>'
                            f'  </div>'
                            f'  <div class="vhist-labels"><span>Added</span><span>Deleted</span></div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            with lang_placeholder.container():
                st.subheader("Language Share by Time Window (Human vs. Bot)")
                while lang_events and lang_events[0][0] < cutoff_5m:
                    lang_events.popleft()

                for actor_lbl, bar_cls in [("Human", "bar-fill"), ("Bot", "bar-fill bar-fill-soft")]:
                    st.markdown(f"**{actor_lbl} Edits**")
                    l_cols = st.columns(3)
                    for col, (w_label, secs) in zip(l_cols, [("Last 30 Seconds", 30), ("Last 1 Minute", 60), ("Last 5 Minutes", 300)]):
                        w_cut = now - secs
                        w_langs = Counter(l for t, l, a in lang_events if t >= w_cut and a == actor_lbl)
                        w_tot = max(sum(w_langs.values()), 1)
                        bars_html = "".join(
                            f'<div class="bar-row" style="margin-bottom:0.45rem;">'
                            f'  <div class="bar-label" style="font-size:0.8rem;"><span>{lg}</span><span>{cnt / w_tot * 100:.1f}%</span></div>'
                            f'  <div class="bar-track" style="height:8px;"><div class="{bar_cls}" style="width:{cnt / w_tot * 100:.1f}%"></div></div>'
                            f'</div>'
                            for lg, cnt in w_langs.most_common(5)
                        ) or '<div style="font-size:0.8rem;color:#64607a;">Waiting for events...</div>'
                        with col:
                            st.markdown(
                                f'<div class="card-box">'
                                f'  <div style="font-weight:700;margin-bottom:0.5rem;color:#6d28d9;">{w_label}</div>'
                                f'  {bars_html}'
                                f'  <div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#64607a;margin-top:0.2rem;"><span>0%</span><span>50%</span><span>100%</span></div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
