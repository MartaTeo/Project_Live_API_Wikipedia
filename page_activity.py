import re
import threading
import time
from collections import Counter, OrderedDict, deque

FOLLOW_SECONDS = 600
REPEAT_SECONDS = 60
EDITION_MINUTES = 15
PAGE_LOGS = {"delete", "move", "protect", "patrol", "merge", "contentmodel", "stable", "review", "import", "upload"}
NON_LANGUAGE_SITES = {"www", "test", "test2", "nostalgia", "nost", "sep11", "ten"}
HOST = re.compile(r"([a-z0-9-]+)\.wikipedia\.org\Z")
PATTERNS = ("Bot followed an unflagged action", "Page deleted after editing", "Page shrank after editing", "Repeat bot action")


def normalize(event):
    match = HOST.fullmatch(event.get("server_name") or "")
    namespace = event.get("namespace")
    title = event.get("title")
    kind = event.get("type")
    timestamp = event.get("timestamp")
    if (
        not match or match[1] in NON_LANGUAGE_SITES or type(namespace) is not int or namespace < 0
        or not isinstance(title, str) or not title.strip()
        or type(timestamp) is not int or timestamp <= 0
    ):
        return None
    log_type = event.get("log_type")
    log_action = event.get("log_action")
    if kind not in {"edit", "new", "categorize"} and (kind != "log" or log_type not in PAGE_LOGS):
        return None
    deletion = kind == "log" and log_type == "delete" and log_action == "delete"
    labels = {"new": "Created page", "edit": "Edited page", "categorize": "Changed category"}
    action = "Deleted page" if deletion else labels.get(kind, f"{log_type}/{log_action or 'log'}")
    lengths = event.get("length") or {}
    old, new = lengths.get("old"), lengths.get("new")
    delta = new - old if type(old) is int and type(new) is int else None
    revision = (event.get("revision") or {}).get("new")
    bot = event.get("bot")
    return {
        "edition": match[1],
        "wiki": match[0],
        "namespace": namespace,
        "title": " ".join(title.replace("_", " ").split()),
        "kind": kind,
        "action": action,
        "timestamp": timestamp,
        "bot": bot if type(bot) is bool else None,
        "bot_name": str(event.get("user") or "")[:160] if bot is True else "",
        "delta": delta,
        "revision": revision if type(revision) is int and revision > 0 else None,
        "event_id": event.get("id") if type(event.get("id")) is int else None,
        "deletion": deletion,
    }


class PageActivity:
    def __init__(self):
        self.lock = threading.Lock()
        self.pages = OrderedDict()
        self.seen = OrderedDict()
        self.hits = deque(maxlen=400)
        self.minutes = {}
        self.bot_examples = {}

    def record(self, payload):
        event = normalize(payload)
        if event is None:
            return
        now = time.time()
        minute = int(now // 60)
        edition = event["edition"]
        key = (edition, event["namespace"], event["title"])
        event_id = (edition, event["event_id"])
        with self.lock:
            if event["event_id"] is not None:
                if event_id in self.seen:
                    return
                self.seen[event_id] = None
                if len(self.seen) > 30_000:
                    self.seen.popitem(last=False)
            counts = self.minutes.setdefault(minute, Counter())
            counts[edition, "events"] += 1
            if event["bot"] is True:
                counts[edition, "bot"] += 1
                counts[edition, "action", event["action"]] += 1
                if edition not in self.bot_examples:
                    self.bot_examples[edition] = deque(maxlen=12)
                example = {**event, "summary": str(payload.get("comment") or "")[:360]}
                self.bot_examples[edition].appendleft((now, example))
                if event["bot_name"]:
                    counts[edition, "account", event["bot_name"]] += 1
            elif event["bot"] is None:
                counts[edition, "unknown"] += 1
            previous, content, _ = self.pages.get(key, (None, None, now))
            if previous and event["timestamp"] < previous["timestamp"]:
                counts[edition, "late"] += 1
                return
            if previous and event["bot"] is True:
                if previous["bot"] is False:
                    self.add_hit(counts, PATTERNS[0], previous, event, FOLLOW_SECONDS)
                elif event["bot_name"] and event["bot_name"] == previous["bot_name"]:
                    self.add_hit(counts, PATTERNS[3], previous, event, REPEAT_SECONDS)
            if content and event["deletion"]:
                self.add_hit(counts, PATTERNS[1], content, event, FOLLOW_SECONDS)
            elif content and event["kind"] == "edit" and event["delta"] is not None and event["delta"] < 0:
                self.add_hit(counts, PATTERNS[2], content, event, FOLLOW_SECONDS)
            if event["kind"] in {"edit", "new"}:
                content = event
            elif event["deletion"] or event["action"].startswith("move/"):
                content = None
            self.pages[key] = (event, content, now)
            self.pages.move_to_end(key)
            while self.pages and (len(self.pages) > 30_000 or now - next(iter(self.pages.values()))[2] > FOLLOW_SECONDS + 30):
                self.pages.popitem(last=False)
            for expired in [item for item in self.minutes if item < minute - EDITION_MINUTES + 1]:
                del self.minutes[expired]

    def add_hit(self, counts, pattern, first, second, limit):
        elapsed = second["timestamp"] - first["timestamp"]
        if 0 <= elapsed < limit:
            counts[second["edition"], pattern] += 1
            self.hits.appendleft((time.time(), pattern, elapsed, first, second))

    def snapshot(self):
        minute = int(time.time() // 60)
        cutoff = (minute - EDITION_MINUTES + 1) * 60
        with self.lock:
            totals = Counter()
            for current, counts in self.minutes.items():
                if current * 60 >= cutoff:
                    totals.update(counts)
            hits = [hit for hit in self.hits if hit[0] >= cutoff]
        return totals, hits, cutoff

    def recent_bot_examples(self, edition, cutoff):
        with self.lock:
            return [
                event for received_at, event in self.bot_examples.get(edition, ())
                if received_at >= cutoff
            ]
