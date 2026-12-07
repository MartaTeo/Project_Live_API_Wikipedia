import json
import time
import urllib.request
from collections import Counter

URL = "https://stream.wikimedia.org/v2/stream/recentchange"
HEADERS = {"User-Agent": "M2-IASO-DataStreaming-Explorer/1.0 (student-project)"}
MAX_EVENTS = 30

req = urllib.request.Request(URL, headers=HEADERS)

events = []
start = time.time()

print(f"Connecting to {URL} (capturing {MAX_EVENTS} events)...")
with urllib.request.urlopen(req, timeout=20) as resp:
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if line.startswith("data: "):
            payload = json.loads(line[6:])
            events.append(payload)
            if len(events) >= MAX_EVENTS:
                break

elapsed = time.time() - start

print("\n--- SAMPLE RAW RECORD (1st event) ---")
print(json.dumps(events[0], indent=2, ensure_ascii=False))

types = Counter(e.get("type") for e in events)
bots = Counter(bool(e.get("bot")) for e in events)
wikis = Counter(e.get("server_name") for e in events)
deltas = [
    (e["length"]["new"] - e["length"]["old"])
    for e in events
    if isinstance(e.get("length"), dict)
    and e["length"].get("new") is not None
    and e["length"].get("old") is not None
]

print("\n--- STREAM BEHAVIOR SUMMARY ---")
print(f"Captured {len(events)} events in {elapsed:.2f}s ({len(events)/elapsed:.1f} events/sec)")
print(f"Event types: {dict(types)}")
print(f"Bot vs Human: bots={bots[True]}, humans={bots[False]}")
print(f"Top wikis: {wikis.most_common(5)}")
if deltas:
    print(f"Byte deltas (min/avg/max): {min(deltas)} / {sum(deltas)/len(deltas):.1f} / {max(deltas)}")