# The Edit Between

### A Wikipedia edit can carry a bot flag. Can its prose carry a trace of AI?

![01 Offline experiment](https://img.shields.io/badge/01-OFFLINE_EXPERIMENT-6C3DAD?style=for-the-badge)
![02 Live stream](https://img.shields.io/badge/02-LIVE_STREAM-007C70?style=for-the-badge)
![Replay verified](https://img.shields.io/badge/STATUS-REPLAY_VERIFIED-007C70?style=for-the-badge)

> **The question**  
> Can we recognize AI rewrites on held-out Wikipedia passages? How does it perform on MixSet’s published human-revised AI examples? Which ordinary bot edits receive similar scores?

A person can submit AI-revised prose from an ordinary account. A registered bot can make a repetitive edit that also scores highly. We’ll show the actual diff alongside the score so we can see what the detector responds to.

| 📡 **What exists** | 🔬 **What we’ll test** | 🖥️ **What we’ll show** |
| :--- | :--- | :--- |
| Two trained models and a dashboard that displays both scores on replay. | How often routine bot edits score highly in a live sample. | Before-and-after text, model scores and comparisons by edit size and time window. |

**Prototype snapshot:** **26.4 events/s** · **11 bot-marked (37%)** · **19 unflagged (63%)**. These 30 events span several Wikimedia projects and action types. The study will count English Wikipedia prose edits separately. [Original snapshot](exploration/wiki_stream_overview.html#snapshot)

---

## 01 · Teach the model what an AI rewrite looks like

**GEN gives us the original Wikipedia passage and controlled AI rewrites.** We hold out related passages together, freeze the threshold, then test it on AI drafts that were already revised and released in MixSet. Training and evaluation use published datasets. The live pipeline fetches, filters and scores Wikimedia edits automatically.

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontSize":"17px","fontFamily":"system-ui, sans-serif"},"flowchart":{"nodeSpacing":42,"rankSpacing":48,"padding":16}}}%%
flowchart LR
    A["<b>GEN · Wikipedia</b><br/>Original passages<br/>and AI rewrites"] --> B["<b>TRAIN</b><br/>Split by source<br/>Fit text baseline"] --> C["<b>FREEZE</b><br/>Model + threshold"]
    C --> D["<b>CHALLENGE</b><br/>MixSet<br/>Published revision examples"]
    W["<b>WETBench</b><br/>Matched revisions<br/>for a diff model"] --> C
    classDef data fill:#ECE0FF,stroke:#6C3DAD,stroke-width:3px,color:#251238
    classDef fit fill:#DDD7FF,stroke:#4A389B,stroke-width:3px,color:#22174A
    classDef test fill:#FFE6B9,stroke:#A34A06,stroke-width:3px,color:#442006
    class A,W data
    class B,C fit
    class D test
```

> [!IMPORTANT]
> **The two models see different evidence.** The text baseline sees the final passage. A diff model sees what changed and needs real before-and-after revisions for both classes.

---

## 02 · Follow a Wikipedia edit through the live pipeline

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontSize":"18px","fontFamily":"system-ui, sans-serif","lineColor":"#225C53"},"flowchart":{"nodeSpacing":56,"rankSpacing":44,"padding":26,"wrappingWidth":480}}}%%
flowchart TD
    A["<b>WIKIMEDIA EVENTSTREAMS</b><br/>An edit arrives with revision IDs, event time and a bot flag"]
    B["<b>KAFKA · RAW EVENTS</b><br/>Preserve the original event so it can be replayed"]
    C["Spark validates raw events and groups edits by event time"]
    D["Revision worker samples edits and fetches both versions from MediaWiki"]
    R["Kafka revisions topic"]
    E["Spark cleans the text and scores Track A"]
    M["ML scorer adds Track B and writes a dashboard copy"]
    F["Streamlit displays both scores, diffs and windows"]
    A ==> B ==> C
    B ==> D ==> R ==> E ==> M ==> F
    C ==> M
    classDef source fill:#D6F5EE,stroke:#007C70,stroke-width:3px,color:#092D28
    classDef transport fill:#DDEBFF,stroke:#245CA4,stroke-width:3px,color:#112B4D
    classDef compute fill:#FFE4C9,stroke:#B25418,stroke-width:3px,color:#442008
    classDef enrich fill:#FFF3CB,stroke:#9B6F10,stroke-width:3px,color:#3E2C0A
    classDef display fill:#F5DFFC,stroke:#883DA0,stroke-width:3px,color:#3C1945
    class A source
    class B,R transport
    class C,E,M compute
    class D enrich
    class F display
```

> [!NOTE]
> **Read the dashboard in two steps.** The bot flag identifies edits Wikimedia marked as automated. The score measures resemblance to labeled AI rewrites. We’ll compare the groups and inspect examples. The live feed gives us no verified AI-authorship labels.

---

## 03 · Know your labels

| Dataset and label | What the label means | Role |
|---|---|---|
| **GEN · `human`** | Original reference text in the corpus. | Human-text reference for the text-only baseline. |
| **GEN · `ai_edited`** | An LLM revised human text for a task such as clarity or concision. | Main AI-rewrite examples. Join to the reference by `prompt_id`. |
| **GEN · `ai_generated`** | An LLM drafted a fresh passage for a related prompt. | Optional comparison for full generation. |
| **WETBench · neutrality subset** | Wikipedia neutrality edits and controlled model outputs for the same task. | Use the English neutrality subset to build aligned human and LLM revision pairs if the source text and revision task match. |
| **MixSet · human-revised AI** | Previously collected examples of AI drafts revised by people. | Test the text-only baseline on a different corpus and report those results separately. |
| **Wikimedia · `bot` flag** | A true flag marks a bot event. A false flag means the event is unflagged. | Group live scores. Authorship of the changed prose remains unknown. |

### Two models, three evaluations

| Report separately | Task and test result |
|---|---|
| **GEN · general rewrites** | Track A reached 0.917 AUC on held-out Wikipedia passages. It reads the final text. |
| **MixSet · human-revised AI** | Track A flagged 14.5% of 526 human-revised AI examples at the same cutoff. The genres also changed, so we cannot isolate the effect of human revision. |
| **WETBench · neutrality revisions** | Track B reached 0.923 AUC on matched English revisions. Track A reached 0.596 on the same task. Seeing the original passage helped here. |

The [ML results](ml/README.md) include counts, thresholds and results by edit size. WETBench covers neutrality edits, a narrow task compared with the range of changes on Wikipedia.

<details>
<summary><strong>How we train, split and evaluate</strong></summary>

- **Text baseline.** Fit TF–IDF and logistic regression on GEN’s Wikipedia passages. Keep related versions together by article where possible and by prompt family at minimum.
- **Diff model.** Use paired human and AI revisions with an actual before and after in both groups. Compare rewrite length, word overlap and sentence counts. A zero-change human example would make the task artificially easy.
- **Holdout.** We split each training corpus 70/15/15 by prompt ID for GEN and base revision ID for WETBench. We chose the cutoffs on validation data before evaluating the test sets.
- **Transfer.** Compare performance on direct AI rewrites and MixSet’s human-revised AI text. Report the genre difference. Differences between corpora limit what we can attribute to human revision alone.

</details>

[GEN dataset](https://huggingface.co/datasets/szyszy/GEN) · [WETBench](https://huggingface.co/datasets/cs928346/WETBench) · [MixSet](https://huggingface.co/datasets/ONE-Lab/MixSet)

---

## 04 · Put the stream under pressure

<details open>
<summary><strong>Design choices and the tests that could prove them wrong</strong></summary>

| Course concept | Design choice | How we’ll tell if it works |
|---|---|---|
| **Topics, keys and partitions** | Keep raw Kafka events available for replay. Key page actions by wiki, namespace, and normalized title to keep observed page-local order within a partition. | Replay a capture and inspect per-partition counts. Check for skew when one page is unusually active. |
| **Offsets, recovery and replay** | Use a Spark checkpoint for each query. Run experiments with separate checkpoints and explicit starting offsets. Use wiki + revision ID + model version for idempotent writes of scores. | Stop and restart mid-capture. Compare unique revision counts and verify that replaying a batch does not inflate stored scores. |
| **Schema and cleaning** | Parse typed fields, preserve raw events and record why edits were excluded. Keep article edits with usable timestamps and revision IDs. Track malformed rows and diff failures explicitly. | Reconcile received, filtered, failed and scored records across stages. Exercise malformed, duplicate and missing-ID examples using replay. |
| **Event time, windows and late data** | Start with **five-minute tumbling windows** for comparable dashboard buckets and a **two-minute watermark** as a pilot setting. Carry source timestamps through enrichment. | Inject delayed events on replay and observe which windows update. Tune the watermark against measured lag and verify the treatment of late arrivals. |
| **Throughput and backpressure** | Sample eligible edits before fetching diffs. Cap in-flight requests and retry within bounds. Report retrieval success by bot flag. | Compare input versus scored throughput, query lag and end-to-end delay. Check whether failures skew the comparison groups. |
| **Sinks and visualization** | Keep scored revision details for the example feed and window summaries for charts. Show provisional buckets separately from closed windows. | Reconcile each summary with the underlying scored edits. Check which charts update after a restart and late arrivals. |

</details>

[Wikimedia event fields](https://www.mediawiki.org/wiki/Manual:RCFeed/en) · [MediaWiki Compare API](https://www.mediawiki.org/wiki/API:Compare)

---

## 05 · Open the dashboard

Start with the before and after text in Live Scored Diffs. The explanations show which words or changes pushed each score up or down. In Bot vs Unflagged, compare edits within the same size band and check the counts before interpreting a percentage. A single flagged edit can dominate a small group.

Pipeline Health & Drift shows how much of the stream reached scoring. Offline Benchmarks gives the context for interpreting those scores. A routine bot edit can score highly even when the change is easy to explain by reading the diff.

| Dashboard number | Denominator or unit |
|---|---|
| Diff success | Successful retrievals ÷ attempted retrievals |
| Prose yield | Usable prose diffs ÷ successful retrievals |
| High-score share | Edits at or above the frozen threshold ÷ scored edits, per group |
| End-to-end delay | Seconds from Wikimedia event timestamp to stored score |

### Diff-enrichment pilot

The [one-minute live run](exploration/pilot_results.json) fetched all **34/34** sampled diffs. The prose filter kept **0/14** bot-marked diffs and **3/20 (15%)** unflagged diffs. That gives **zero size-matched pairs** in this run. The **30 comparable prose diffs per group** target remains open.

Click through [the pilot script](pilot_diff.py) or rerun it from the project directory. It only needs Python 3 and network access. Use an email or public project URL as the Wikimedia request contact.

```bash
python3 pilot_diff.py --contact https://github.com/MartaTeo/Project_Live_API_Wikipedia --seconds 60 --per-group 20 --output pilot_rerun.json
```

The script takes a seeded random sample within each bot-flag group and retrieves the old-to-new diff. Its conservative heuristic ignores common markup and counts candidates with at least eight added or removed prose words. It reports the smaller group count within each size band as the number of possible pairs. Size matching alone gives limited comparability across different edit tasks. For a longer capture, omit the two limits to use the 30-minute and 120-per-group defaults.

---

## 06 · Run the dashboards

From the directory containing the project scripts, use a Python environment with Streamlit installed.

```bash
python3 -m pip install streamlit
python3 -m streamlit run dashboard/live_dashboard.py
```

To capture a short source sample or follow edits in the terminal:

```bash
python3 exploration/explore_stream.py
python3 exploration/live.py
```

| Current files | Purpose |
|---|---|
| [`exploration/explore_stream.py`](exploration/explore_stream.py) | Samples 30 source events and summarizes their behavior. |
| [`exploration/live.py`](exploration/live.py) | Prints recent changes in the terminal. |
| [`dashboard/live_dashboard.py`](dashboard/live_dashboard.py) | Displays descriptive live metrics directly from Wikimedia. |
| [`exploration/wiki_stream_overview.html`](exploration/wiki_stream_overview.html) | Records the original architecture sketch and sample. |

### Open Step 2 · Live diffs

Run the second dashboard alongside the original on a different port (from the repository root):

```bash
python3 -m pip install 'streamlit>=1.51,<2'
PYTHONPATH=. python3 -m streamlit run dashboard/live_diff_dashboard.py --server.port 8502
```

[Step 2](dashboard/live_diff_dashboard.py) opens on **Page Activity**. Follow bot-marked actions after unflagged actions on the same page, page deletions or net byte decreases under ten minutes after the last edit or creation, and rapid repeats by the same bot. Use the linked revisions and logs to inspect each sequence. The edition overview ranks by page actions, bot-marked actions, or bot share. Select an edition to see its action breakdown, how much activity comes from its leading bot accounts, and recent events with source links. Percentages describe the observation window and must be read alongside counts.

The **Revision Comparison** tab shows which sampled English Wikipedia revisions were retrieved, which contain prose changes, and how many edits from the two groups could be paired by size. It also shows the sampled before-and-after lines. It refreshes every two seconds and uses five UTC minute bins based on arrival time. A bounded background worker samples both groups and backs off on API limits. Set `WIKIMEDIA_CONTACT` to override the project URL in the Wikimedia request contact. The dashboard shares the pilot’s diff and prose rules. It shows enrichment results before the Kafka, Spark, and ML integration.

### Check the replay

Start Docker Desktop. From the repository root, use the project Python environment with PySpark, Java 17 and the [dashboard dependencies](dashboard/requirements.txt). The [Kafka guide](kafka/README.md) and [Spark guide](spark/README.md) cover setup.

```bash
docker compose up -d --wait kafka
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build producer replay
CHECKPOINT_DIR=checkpoints/replay-check \
OUTPUT_BASE=output/replay-check \
RAW_TOPIC=wiki.replay.raw.v1 \
REVISIONS_TOPIC=wiki.replay.revisions.v1 \
STARTING_OFFSETS=earliest \
python3 spark/spark_streaming.py
```

Use a fresh checkpoint and output name for a new run. Once Spark stores the two revisions, stop it with Ctrl+C and run the following from the same checkout.

```bash
python3 ml/stream_diff.py output/replay-check
OUTPUT_BASE="$PWD/ml/output/replay-check" streamlit run dashboard/spark_ml_dashboard.py --server.port 8503
```

Open [localhost:8503](http://localhost:8503). We verified two stored revisions and two scores per model in a clean checkout. Both edits are from the synthetic Fixture Lake example. The [score breakdown](ml/README.md#track-b-on-a-stream-of-revisions) explains why the models disagree on revision 7003.

### Start the live stream

From the repository root (using the unified [`docker-compose.yml`](docker-compose.yml)):

```bash
docker compose --profile live up --build -d
docker compose --profile live logs -f producer revisions
```

Stop the replay dashboard with Ctrl+C if it still occupies port 8503. Run each command below in a separate terminal from the same checkout. Keep all three running during the capture.

```bash
CHECKPOINT_DIR=checkpoints/live OUTPUT_BASE=output/live python3 spark/spark_streaming.py
python3 ml/stream_diff.py output/live --watch
OUTPUT_BASE="$PWD/ml/output/live" streamlit run dashboard/spark_ml_dashboard.py --server.port 8503
```

Spark writes Track A to `output/live`. The ML process adds Track B under `ml/output/live`. If the dashboard shows zero Track B scores, check the selected folder and the scorer terminal first.

---

## 07 · Team responsibilities

| Owner | Scope |
|---|---|
| **Marta** | Kafka ingestion, revision retrieval, replay, dashboards and the standalone Track B scorer. |
| **Rares** | **Spark Structured Streaming** · Read from Kafka, validate and process events, and build the event-time aggregations. |
| **Marta + Rares** | **Streaming ML and evaluation** · Train and validate the model, integrate live scoring, and evaluate the results together. |

### What remains for submission

- ✅ **Done** · Explore the source and build a direct-feed dashboard prototype.
- ✅ **Done** · Run an initial diff-enrichment pilot and count comparable prose edits.
- [ ] Gather a larger matched prose sample before comparing live score distributions.
- [x] Train and evaluate both models.
- ✅ **Done** · Provide Kafka ingestion, sampled revision comparisons, and replay topics for the Spark handoff.
- ✅ **Done** · Connect Spark Structured Streaming to Kafka raw & revisions topics and verify replay, checkpoint restart, and late-event watermark handling.
- [x] Verify both scores in the dashboard on a clean-checkout replay using `python3 spark/spark_streaming.py`.
- [ ] Run the live capture and record counts, delays, examples and screenshots for the report.
- [ ] Submit the final code, README and `report.pdf` on `main`. Both partners work on individual branches and document their contributions with regular commits.
