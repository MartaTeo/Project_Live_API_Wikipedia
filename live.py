import json
import urllib.request

URL = "https://stream.wikimedia.org/v2/stream/recentchange"
HEADERS = {"User-Agent": "M2-IASO-Live-Viewer/1.0 (student-project)"}

req = urllib.request.Request(URL, headers=HEADERS)
print("Listening to live Wikimedia edits (press Ctrl+C to stop)...\n")

try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue

            e = json.loads(line[6:])
            ts = e.get("meta", {}).get("dt", "")[11:19]  # HH:MM:SS
            wiki = e.get("server_name", "unknown")
            etype = e.get("type", "?")
            actor = "BOT" if e.get("bot") else "HUMAN"
            title = e.get("title", "")

            length = e.get("length") or {}
            if length.get("new") is not None and length.get("old") is not None:
                delta = f"{length['new'] - length['old']:+d}B"
            else:
                delta = "N/A"

            print(f"[{ts}] {wiki:<20} | {actor:<5} | {etype:<10} | {delta:>7} | {title}")
except KeyboardInterrupt:
    print("\nStopped.")