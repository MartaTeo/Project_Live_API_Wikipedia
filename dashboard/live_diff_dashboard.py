import json
import os
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import quote, urlencode

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.page_activity import EDITION_MINUTES, PATTERNS, PageActivity
from pilot_diff import BANDS, GROUPS, STREAM, enrich

LABELS = dict(zip(GROUPS, ("Bot-marked", "Unflagged")))
EDITION_NAMES = {
    "als": "Alemannic", "ar": "Arabic", "be": "Belarusian", "be-tarask": "Belarusian (Taraškievica)",
    "ca": "Catalan", "ceb": "Cebuano", "cs": "Czech", "de": "German", "el": "Greek",
    "en": "English", "eo": "Esperanto", "es": "Spanish", "eu": "Basque", "fa": "Persian",
    "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "kn": "Kannada", "ko": "Korean",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sco": "Scots", "simple": "Simple English", "sv": "Swedish", "tr": "Turkish",
    "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese",
    "zh-min-nan": "Southern Min", "zh-yue": "Cantonese",
}
MIN_EDITION_FLAGS = 10

LIVE_STATE_VERSION = 3
WINDOW_MINUTES = 5
MIN_SAMPLE_GAP = 3
REQUEST_GAP = 2
BACKOFF_SECONDS = 120
CONTACT = os.environ.get(
    "WIKIMEDIA_CONTACT", "https://github.com/MartaTeo/Project_Live_API_Wikipedia"
)


class LiveDiffs:
    def __init__(self):
        self.lock = threading.Lock()
        self.headers = {"User-Agent": f"TheEditBetweenLiveDiffs/1.0 ({CONTACT})"}
        self.minutes = {}
        self.activity = PageActivity()
        self.jobs = {group: deque() for group in GROUPS}
        self.next_sample = dict.fromkeys(GROUPS, 0)
        self.recent = deque(maxlen=50)
        self.seen = OrderedDict()
        self.active_until = 0
        self.backoff_until = 0
        self.stream_backoff_until = 0
        self.stream_status = "Connecting to Wikimedia"
        self.last_event = None
        self.preferred_group = GROUPS[0]
        threading.Thread(target=self.read_stream, daemon=True).start()
        threading.Thread(target=self.fetch_diffs, daemon=True).start()

    def active(self):
        return time.monotonic() < self.active_until

    def snapshot(self):
        now = time.time()
        minute = int(now // 60)
        with self.lock:
            self.active_until = time.monotonic() + 45
            self.minutes = {key: counts for key, counts in self.minutes.items() if key >= minute - WINDOW_MINUTES + 1}
            totals = Counter()
            for counts in self.minutes.values():
                totals.update(counts)
            return (
                totals,
                [row for row in self.recent if row["minute"] >= minute - WINDOW_MINUTES + 1],
                self.stream_status,
                self.last_event,
                max(0, round(self.backoff_until - time.monotonic())),
                minute,
            )

    def accept(self, event):
        if (
            event.get("server_name") != "en.wikipedia.org"
            or event.get("namespace") != 0
            or event.get("type") != "edit"
            or type(event.get("bot")) is not bool
        ):
            return
        revision = event.get("revision") or {}
        old, new = revision.get("old"), revision.get("new")
        if any(type(value) is not int or value < 1 for value in (old, new)) or old == new:
            return

        group = GROUPS[0] if event["bot"] else GROUPS[1]
        now = time.monotonic()
        minute = int(time.time() // 60)
        with self.lock:
            if new in self.seen:
                return
            self.seen[new] = None
            if len(self.seen) > 10_000:
                self.seen.popitem(last=False)
            counts = self.minutes.setdefault(minute, Counter())
            counts[group, "eligible"] += 1
            if now < self.backoff_until:
                counts[group, "backoff"] += 1
            elif now < self.next_sample[group]:
                counts[group, "limited"] += 1
            elif len(self.jobs[group]) >= 2:
                counts[group, "queue_full"] += 1
            else:
                self.next_sample[group] = now + MIN_SAMPLE_GAP
                self.jobs[group].append({
                    "old_revision": old,
                    "new_revision": new,
                    "title": str(event.get("title") or "Untitled article")[:220],
                    "minute": minute,
                    "sampled_at": now,
                })
                counts[group, "sampled"] += 1

    def read_stream(self):
        headers = {**self.headers, "Accept": "text/event-stream"}
        while True:
            if not self.active() or time.monotonic() < self.stream_backoff_until:
                time.sleep(1)
                continue
            try:
                with urlopen(Request(STREAM, headers=headers), timeout=12) as stream:
                    with self.lock:
                        self.stream_status = "Connected"
                    for raw in stream:
                        if not self.active():
                            break
                        if raw.startswith(b"data:"):
                            try:
                                event = json.loads(raw[5:])
                            except ValueError:
                                continue
                            with self.lock:
                                self.last_event = time.time()
                            self.activity.record(event)
                            self.accept(event)
                    else:
                        with self.lock:
                            self.stream_status = "Feed closed · reconnecting"
            except (OSError, URLError) as exc:
                delay = BACKOFF_SECONDS if isinstance(exc, HTTPError) and exc.code in (429, 503) else 5
                with self.lock:
                    self.stream_status = f"Feed reconnecting · {exc}"
                    self.stream_backoff_until = time.monotonic() + delay
            time.sleep(1)

    def next_job(self):
        with self.lock:
            if not self.active() or time.monotonic() < self.backoff_until:
                return None
            other = GROUPS[1] if self.preferred_group == GROUPS[0] else GROUPS[0]
            for group in (self.preferred_group, other):
                if self.jobs[group]:
                    self.preferred_group = GROUPS[1] if group == GROUPS[0] else GROUPS[0]
                    return group, self.jobs[group].popleft()
            return None

    def fetch_diffs(self):
        while True:
            job = self.next_job()
            if job is None:
                time.sleep(0.25)
                continue
            group, entry = job
            if time.monotonic() - entry["sampled_at"] > 30:
                with self.lock:
                    counts = self.minutes.get(entry["minute"])
                    if counts is not None:
                        counts[group, "expired"] += 1
                continue
            row, backoff = enrich(entry, self.headers, include_excerpts=True)
            row["group"] = group
            row["duration"] = time.monotonic() - entry["sampled_at"]
            with self.lock:
                if backoff:
                    self.backoff_until = time.monotonic() + BACKOFF_SECONDS
                counts = self.minutes.get(entry["minute"])
                if counts is not None:
                    counts[group, row["status"]] += 1
                    if row.get("size_band"):
                        counts[group, row["size_band"]] += 1
                    self.recent.appendleft(row)
            time.sleep(REQUEST_GAP)


@st.cache_resource
def cached_live_source(state_version):
    return LiveDiffs()


def live_source():
    return cached_live_source(LIVE_STATE_VERSION)


def ratio(numerator, denominator):
    return f"{numerator:,}/{denominator:,} · {numerator / denominator:.1%}" if denominator else "—"


def clock(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%H:%M:%S UTC")


def section_heading(number, title):
    st.markdown(
        f'<div class="section-label"><span>{number}</span><h2>{title}</h2></div>',
        unsafe_allow_html=True,
    )


def show_funnel(counts):
    section_heading("01", "Revision sampling and selection")
    stages = ("Eligible article edits", "Selected for retrieval", "Revisions retrieved", "Prose candidates")
    rows = []
    for group, label in LABELS.items():
        eligible = counts[group, "eligible"]
        queued = counts[group, "sampled"]
        fetched = counts[group, "fetched"]
        failed = counts[group, "failed"]
        prose = sum(counts[group, band] for band in BANDS)
        rows.append((label, ((eligible, None), (queued, eligible), (fetched, fetched + failed), (prose, fetched))))

    cells = []
    for index, stage in enumerate(stages):
        values = []
        for label, totals in rows:
            numerator, denominator = totals[index]
            value = f"{numerator:,}" if denominator is None else ratio(numerator, denominator)
            track = ""
            if denominator:
                width = round(100 * numerator / denominator, 1)
                track = f'<div class="funnel-track"><span style="width:{width}%"></span></div>'
            values.append(f'<div class="funnel-value"><small>{label}</small><strong>{value}</strong>{track}</div>')
        cells.append(f'<div class="funnel-row"><b>{stage}</b>{"".join(values)}</div>')
    st.markdown(f'<div class="funnel-grid">{"".join(cells)}</div>', unsafe_allow_html=True)
    st.caption("Selection rate uses eligible edits. Retrieval success uses completed requests. The prose share uses retrieved revisions.")
    limited = sum(counts[group, "limited"] + counts[group, "queue_full"] + counts[group, "backoff"] for group in GROUPS)
    expired = sum(counts[group, "expired"] for group in GROUPS)
    failed = sum(counts[group, "failed"] for group in GROUPS)
    pending = sum(counts[group, "sampled"] - counts[group, "fetched"] - counts[group, "failed"] - counts[group, "expired"] for group in GROUPS)
    st.caption(f"{limited:,} skipped by sampling or capacity · {pending:,} queued or fetching · {failed:,} fetch failures · {expired:,} expired in queue")

def show_pairs(counts):
    section_heading("02", "Comparison by edit size")
    pairs = {band: min(counts[group, band] for group in GROUPS) for band in BANDS}
    st.metric("Potential size-matched pairs", sum(pairs.values()))
    st.table({
        "Size band (words)": BANDS,
        **{label: [counts[group, band] for band in BANDS] for group, label in LABELS.items()},
        "Possible pairs": list(pairs.values()),
    })
    if not sum(pairs.values()):
        st.info("No size band currently contains prose candidates from both groups.")
    st.caption("The possible pair count is the smaller of the two group counts in each band. Edits matched by size may still differ in topic, task, and source text.")


def show_diffs(rows):
    section_heading("03", "Sampled revisions")
    choice = st.radio("Show", ("All sampled edits", "Prose candidates", "Other retrieved revisions", "Retrieval failures"), horizontal=True)
    visible = rows
    if choice == "Prose candidates":
        visible = [row for row in rows if row.get("size_band")]
    elif choice == "Other retrieved revisions":
        visible = [row for row in rows if row["status"] == "fetched" and not row.get("size_band")]
    elif choice == "Retrieval failures":
        visible = [row for row in rows if row["status"] == "failed"]
    if not visible:
        st.info("No edits match this view in the current window.")
    for row in visible[:6]:
        outcome = "Fetch failed" if row["status"] == "failed" else "Prose candidate" if row.get("size_band") else "Prose criterion unmet"
        label = f"{LABELS[row['group']]} · {outcome} · Revision {row['new_revision']}"
        with st.expander(label, expanded=False):
            st.text(row["title"])
            url = f"https://en.wikipedia.org/w/index.php?diff={row['new_revision']}&oldid={row['old_revision']}"
            st.link_button("View full revision comparison", url)
            if row["status"] == "failed":
                st.text(row["error"])
                continue
            st.caption(f"{row['removed_words']} removed · {row['added_words']} added · {row['duration']:.1f} s from queue to result")
            before, after = st.columns(2)
            before.markdown("**Before · changed lines**")
            before.text(row["before"] or "No deleted lines")
            after.markdown("**After · changed lines**")
            after.text(row["after"] or "No added lines")


@st.fragment(run_every="2s")
def diff_dashboard():
    counts, rows, status, last_event, backoff, minute = live_source().snapshot()
    with st.container(key="feed-status"):
        stream_col, window_col = st.columns(2)
        stream_col.markdown("**Feed status**")
        stream_col.text(status)
        stream_col.caption(f"Latest feed event · {clock(last_event) if last_event else 'Waiting for first event'}")
        window_col.markdown("**Rolling window**")
        window_col.text(f"Since {clock((minute - WINDOW_MINUTES + 1) * 60)}")
        window_col.caption("Four closed minute bins plus the current minute · Refreshes every two seconds")
    if backoff:
        st.warning(f"Diff requests are paused for another {backoff} seconds after Wikimedia requested backoff.")
    eligible = sum(counts[group, "eligible"] for group in GROUPS)
    sampled = sum(counts[group, "sampled"] for group in GROUPS)
    fetched = sum(counts[group, "fetched"] for group in GROUPS)
    prose = sum(counts[group, band] for group in GROUPS for band in BANDS)
    for col, label, value in zip(
        st.columns(4),
        ("Eligible edits", "Sampled", "Revisions retrieved", "Prose candidates"),
        (eligible, sampled, fetched, prose),
    ):
        col.metric(label, value, border=True)
    left, right = st.columns((1.1, 1))
    with left:
        with st.container(key="funnel-panel"):
            show_funnel(counts)
    with right:
        with st.container(key="pairs-panel"):
            show_pairs(counts)
    with st.container(key="diff-panel"):
        show_diffs(rows)


def actor_label(event):
    if event["bot"] is True:
        return event["bot_name"] or "Bot-marked account"
    return "Unflagged actor" if event["bot"] is False else "Actor flag unavailable"


def evidence_url(event):
    base = f"https://{event['wiki']}/wiki/"
    if event["revision"]:
        return f"{base}Special:Diff/{event['revision']}"
    if event["kind"] == "log":
        return f"{base}Special:Log?{urlencode({'page': event['title']})}"
    return f"{base}{quote(event['title'].replace(' ', '_'), safe='')}"


def edition_name(edition):
    name = EDITION_NAMES.get(edition)
    return f"{name} ({edition})" if name else f"{edition}.wikipedia.org"


def edition_breakdown(totals, editions):
    details = {
        edition: {
            "total": totals[edition, "events"],
            "bots": totals[edition, "bot"],
            "unknown": totals[edition, "unknown"],
            "actions": Counter(),
            "accounts": Counter(),
        }
        for edition in editions
    }
    for key, count in totals.items():
        if len(key) == 3 and key[0] in details:
            edition, kind, value = key
            if kind in {"account", "action"}:
                details[edition][f"{kind}s"][value] = count
    return details


def show_edition_detail(edition, details, examples):
    data = details[edition]
    total, bots, unknown = data["total"], data["bots"], data["unknown"]
    unflagged = total - bots - unknown
    known = bots + unflagged
    st.markdown(f"#### {edition_name(edition)}")
    for col, label, value in zip(
        st.columns(4),
        ("Page actions", "Bot-marked", "Unflagged", "Flag unavailable"),
        (total, bots, unflagged, unknown),
    ):
        col.metric(label, value, border=True)
    st.caption(f"Bot share · {ratio(bots, known)} of actions with a known flag")
    if known < MIN_EDITION_FLAGS:
        st.info("This edition has fewer than ten actions with known flags in the window. Its percentage can change sharply with the next few events.")
    if not bots:
        st.info("No bot-marked actions have been observed for this edition in the current window.")
        return

    actions = data["actions"].most_common()
    lead_action, lead_count = actions[0]
    st.markdown(
        f"The most frequent bot-marked action was **{lead_action}**, accounting for "
        f"**{ratio(lead_count, bots)}** of the edition’s bot-marked actions."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Bot-marked actions by type**")
        st.dataframe(
            [{"Action": action, "Events": count, "Share of bot actions": f"{count / bots:.1%}"}
             for action, count in actions],
            hide_index=True,
            width="stretch",
        )
    with right:
        st.markdown("**Account concentration**")
        leaders = data["accounts"].most_common(3)
        if leaders:
            st.dataframe(
                [{"Account": name, "Events": count, "Share of bot actions": f"{count / bots:.1%}"}
                 for name, count in leaders],
                hide_index=True,
                width="stretch",
            )
            account, count = leaders[0]
            other_editions = [
                edition_name(code) for code, other in details.items()
                if code != edition and other["accounts"][account]
            ]
            if count * 2 > bots:
                st.caption("One account contributed more than half of the bot-marked actions in this window. A batch from that account can substantially affect the edition’s bot share.")
            if other_editions:
                st.caption("The same account name appeared on " + ", ".join(sorted(other_editions)[:8]) + ".")
            st.link_button("View leading account’s contributions",
                           f"https://{edition}.wikipedia.org/wiki/Special:Contributions/{quote(account.replace(' ', '_'), safe='')}")
        else:
            st.caption("The feed did not provide account names for these events.")

    with st.expander("Recent bot-marked events and their sources", expanded=True):
        if not examples:
            st.caption("No recent examples are available in this window.")
        for event in examples[:5]:
            with st.container(border=True):
                left, right = st.columns((4, 1))
                left.text(event["title"])
                left.caption(f"{event['action']} · {actor_label(event)} · {clock(event['timestamp'])}")
                if event["summary"]:
                    left.text(event["summary"])
                evidence = "View revision" if event["revision"] else "View page log" if event["kind"] == "log" else "View page"
                right.markdown(f"[{evidence}]({evidence_url(event)})")


def edition_table(totals, editions, activity, cutoff):
    section_heading("02", "Bot activity across Wikipedia editions")
    st.markdown(
        "Compare how much activity each edition receives and what proportion is marked as automated. "
        "Select an edition to see which actions and accounts contribute to that proportion. "
        "The figures describe observed page actions in the current window."
    )
    if not editions:
        st.info("Waiting for page actions from Wikipedia.")
        return

    details = edition_breakdown(totals, editions)
    ranking = [{"code": code, **data} for code, data in details.items()]
    for row in ranking:
        row["known"] = row["total"] - row["unknown"]
        row["share"] = row["bots"] / row["known"] if row["known"] else None
    order = st.radio("Rank editions by", ("Page actions", "Bot-marked actions", "Bot share"), horizontal=True)
    if order == "Bot share":
        ranking = sorted(
            (row for row in ranking if row["known"] >= MIN_EDITION_FLAGS),
            key=lambda row: (row["share"], row["known"]),
            reverse=True,
        )
    else:
        metric = "bots" if order == "Bot-marked actions" else "total"
        ranking.sort(key=lambda row: (row[metric], row["total"]), reverse=True)
    if ranking:
        table = []
        for row in ranking[:12]:
            common = row["actions"].most_common(1)
            table.append({
                "Edition": edition_name(row["code"]),
                "Page actions": row["total"],
                "Bot-marked": row["bots"],
                "Known flags": row["known"],
                "Bot share": row["share"],
                "Most frequent bot action": f"{common[0][0]} ({common[0][1]:,})" if common else "—",
            })
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={"Bot share": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)},
        )
    else:
        st.info("No edition meets the ten-action minimum for the bot-share ranking.")
    st.caption(
        "Bot share is bot-marked actions divided by actions with known flags. "
        "The share ranking requires at least ten known flags. The table shows up to twelve editions."
    )

    selected = st.selectbox("Examine an edition", sorted(editions), index=None, format_func=edition_name, key="bot-edition")
    if selected in details:
        show_edition_detail(selected, details, activity.recent_bot_examples(selected, cutoff))

    with st.expander("Interpreting differences between editions"):
        st.markdown(
            "A high bot share can result from many automated actions, few unflagged actions, or both. "
            "For example, a high count of category changes shows that categorization contributed to the observed share. "
            "The event sources and account contributions can help establish whether the same task was repeated. "
            "Each row counts stream events, including category changes and page logs. An edition identifies a Wikipedia site "
            "serving a language or language variety. The stream records site activity and provides no information about an editor’s dialect or location."
        )
        st.markdown(
            "[Wikimedia edition directory](https://meta.wikimedia.org/wiki/List_of_Wikipedias) · "
            "[Common bot tasks](https://en.wikipedia.org/wiki/Wikipedia:Bots)"
        )

@st.fragment(run_every="2s")
def activity_dashboard():
    source = live_source()
    source.snapshot()
    totals, hits, cutoff = source.activity.snapshot()
    editions = sorted({key[0] for key in totals if key[1] == "events"})
    st.caption(f"Observed since {clock(cutoff)} · {EDITION_MINUTES} UTC minute bins including the current minute")
    section_heading("01", "Follow-up actions on the same page")
    st.markdown(
        "The timeline links two observed actions on the same Wikipedia page and shows the time between them. "
        "A match requires the same Wikipedia edition, namespace, and page title. "
        "For example, if an unflagged account edits a page at 14:02 and the next observed action on that page "
        "is a bot-marked edit at 14:04, the dashboard records a bot follow-up after two minutes. "
        "The sequence shows when the actions occurred. The linked revisions or logs provide evidence for "
        "investigating whether the second action was a response to the first."
    )
    st.caption(
        "The cards count matched sequences in the observation window. One pair of actions can count toward "
        "more than one pattern. Use the filters to review individual examples."
    )
    edition = st.selectbox("Timeline edition", ["All editions", *editions], key="timeline-edition")
    selected = editions if edition == "All editions" else [edition]
    definitions = (
        "The next observed action after an unflagged action is bot-marked and occurs within ten minutes.",
        "A page deletion appears in the log within ten minutes of the last observed edit or page creation.",
        "An edit reduces the page’s byte count within ten minutes of the last observed edit or page creation.",
        "The same bot-marked account performs two consecutive actions on the page less than one minute apart.",
    )
    for col, pattern, definition in zip(st.columns(4), PATTERNS, definitions):
        col.metric(pattern, sum(totals[code, pattern] for code in selected), border=True)
        col.caption(definition)
    pattern = st.selectbox("Timeline pattern", ["All patterns", *PATTERNS], key="timeline-pattern")
    visible = [hit for hit in hits if (pattern == "All patterns" or hit[1] == pattern)
               and (edition == "All editions" or hit[4]["edition"] == edition)]
    if not visible:
        st.info("No matching sequence observed in this window. The timeline fills as new page actions arrive.")
    for _, name, elapsed, first, second in visible[:8]:
        with st.container(border=True):
            left, right = st.columns((4, 1))
            left.markdown(f"**{name} · {second['edition']}**")
            left.text(second["title"])
            right.metric("Elapsed", f"{elapsed // 60}m {elapsed % 60:02d}s")
            first_col, second_col = st.columns(2)
            for column, event, label in ((first_col, first, "First action"), (second_col, second, "Follow-up")):
                change = f" · {event['delta']:+,} bytes" if event["delta"] is not None else ""
                column.text(f"{event['action']} · {actor_label(event)}{change}\n{clock(event['timestamp'])}")
                column.markdown(f"[{label}]({evidence_url(event)})")
    late = sum(totals[code, "late"] for code in selected)
    st.caption(f"{late:,} out-of-order page events excluded from sequence matching. Events with the same timestamp use stream order.")
    with st.expander("How the patterns are counted"):
        st.markdown("""
- **Bot follow-up.** The next observed page action is bot-marked, follows an unflagged action, and arrives less than ten minutes later. Unflagged is the closest visible proxy for a human action. It can include undisclosed automation.
- **Page deleted.** A page deletion log follows the last observed edit or creation in under ten minutes. **Page shrank** means a subsequent edit reduced the page’s byte count within that window. Byte loss alone leaves open which text was removed and whether it was part of the preceding edit.
- **Repeat bot action.** The same flagged account performs two consecutive actions on the page less than one minute apart. A sequence can satisfy more than one pattern.
- **Same page.** We match Wikipedia edition, namespace and normalized title. We include page edits, creations, categorization and page-related logs. Title moves and gaps in the feed can split a sequence. Time order gives evidence of a follow-up, and the linked revision or log can help explain it.
""")
    edition_table(totals, editions, source.activity, cutoff)


st.set_page_config(page_title="Wikipedia Page Activity and Revision Comparison", layout="wide")
st.markdown("""
<style>
.stApp {background:#f6f5fa; color:#1e1b2e;}
.st-key-hero, .st-key-feed-status, .st-key-funnel-panel, .st-key-pairs-panel, .st-key-diff-panel,
[data-testid="stMetric"] {
    background:#fff; color:#1e1b2e; border:1px solid #dcd7ec; border-radius:14px;
}
.st-key-hero, .st-key-feed-status, .st-key-funnel-panel, .st-key-pairs-panel, .st-key-diff-panel {
    padding:1.05rem 1.2rem;
}
.st-key-hero {background:linear-gradient(110deg,#fff 5%,#f3edff 100%); margin-bottom:.3rem;}
.st-key-hero h1 {color:#261b39; font-size:clamp(1.9rem,4vw,3.2rem); line-height:1.12; letter-spacing:-.036em;}
.st-key-hero p {color:#4c4668; max-width:80ch; font-size:1.04rem; line-height:1.62;}
.hero-kicker {display:inline-block; padding:.25rem .68rem; border-radius:999px; background:#ede9fe; color:#5b21b6; font-weight:700; font-size:.8rem;}
[data-testid="stTabs"] button {color:#4c4668; font-weight:700;}
[data-testid="stTabs"] button[aria-selected="true"] {color:#6d28d9;}
[data-testid="stTabs"] [role="tablist"] > div[data-baseweb="tab-highlight"] {background-color:#7c3aed;}
[data-testid="stMetric"] {padding:.8rem 1rem;}
.section-label {display:flex; align-items:center; gap:.68rem; margin:.1rem 0 .85rem;}
.section-label span {display:inline-grid; place-items:center; width:2.1rem; height:2.1rem; flex:none; border-radius:50%; background:#ede9fe; color:#5b21b6; font-weight:750;}
.section-label h2 {font-size:clamp(1.1rem,2vw,1.44rem); line-height:1.22; padding:0; margin:0;}
.funnel-grid {display:grid; gap:.55rem;}
.funnel-row {
    display:grid; grid-template-columns:minmax(0,1.1fr) repeat(2,minmax(0,1fr)); gap:.65rem;
    padding:.75rem .85rem; background:#f7f4fd; border:1px solid #ebe4f6; border-radius:10px;
}
.funnel-row > b {align-self:center; font-size:.87rem;}
.funnel-value {display:grid; gap:.2rem; min-width:0;}
.funnel-value small {font-size:.77rem; color:#64607a;}
.funnel-value strong {font-variant-numeric:tabular-nums; font-size:.9rem; overflow-wrap:anywhere;}
.funnel-track {height:7px; background:#ede9fe; border-radius:999px; overflow:hidden;}
.funnel-track span {display:block; height:100%; background:#7c3aed; border-radius:999px; transition:width .25s ease;}
.funnel-value:last-child .funnel-track span {background:#a78bfa;}
@media (max-width: 720px) {
    .st-key-hero, .st-key-funnel-panel, .st-key-pairs-panel, .st-key-diff-panel {padding:.8rem;}
    .funnel-row {grid-template-columns:repeat(2,minmax(0,1fr));}
    .funnel-row > b {grid-column:1 / -1;}
}
</style>
""", unsafe_allow_html=True)

with st.container(key="hero"):
    st.markdown('<span class="hero-kicker">Step 2 · Live analysis</span>', unsafe_allow_html=True)
    st.title("Wikipedia Page Activity and Revision Comparison")
    st.markdown(
        "This dashboard studies the order and timing of actions on Wikipedia pages. **Page Activity** tracks bot-marked "
        "follow-ups, page deletions, reductions in page size, and repeated bot actions. It compares observed bot activity "
        "across language editions. **Revision Comparison** retrieves the text changed in sampled English Wikipedia edits "
        "and estimates how many bot-marked and unflagged edits can be paired by size for evaluation."
    )

activity_tab, diff_tab = st.tabs(("Page Activity", "Revision Comparison"))
with activity_tab:
    activity_dashboard()
with diff_tab:
    st.markdown(
        "A revision comparison shows the lines added or removed between two versions of an article. This view tracks "
        "how many sampled comparisons contain prose changes and how many could be paired across the two groups. "
        "The bot flag records Wikimedia’s classification of the action. Whether generative AI was involved is unknown."
    )
    diff_dashboard()
    with st.expander("Revision comparison method and limitations", expanded=True):
        st.markdown("""
- **Eligibility.** English Wikipedia article edits must have two valid revision IDs and a known bot flag. Duplicate revision IDs are excluded.
- **Prose criterion.** A comparison qualifies if it contains at least eight added or removed prose words after filtering common wiki markup. This rule can miss small prose changes and retain some markup.
- **Sampling.** Each group may contribute at most one edit every three seconds. Each queue holds two edits, and the worker waits two seconds after each retrieval request. Edits during bursts may be underrepresented.
- **Time window.** Counts are grouped by the minute the dashboard received the edit. The current view reads directly from Wikimedia.
""")
    st.caption("Initial pilot · 34/34 revisions retrieved · 0/14 bot-marked and 3/20 unflagged prose candidates · 0 possible size-matched pairs.")
