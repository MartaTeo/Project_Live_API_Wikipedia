# The Edit Between

### A Wikipedia edit can carry a bot flag. Can its prose carry a trace of AI?

![01 Offline experiment](https://img.shields.io/badge/01-OFFLINE_EXPERIMENT-6C3DAD?style=for-the-badge)
![02 Live stream](https://img.shields.io/badge/02-LIVE_STREAM-007C70?style=for-the-badge)
![Status prototype](https://img.shields.io/badge/NOW-LIVE_FEED_PROTOTYPE-C35B22?style=for-the-badge)

> **The question**  
> Can we recognize AI rewrites on held-out Wikipedia passages? How does it perform on MixSet’s published human-revised AI examples? Which ordinary bot edits receive similar scores?

A person can submit AI-revised prose from an ordinary account. A registered bot can make a repetitive edit that also scores highly. We’ll show the actual diff alongside the score so we can see what the detector responds to.

| 📡 **What exists** | 🔬 **What we’ll test** | 🖥️ **What we’ll show** |
| :--- | :--- | :--- |
| A direct-feed Streamlit prototype. A recorded sample saw **30 events in 1.14 seconds**. | Whether the model holds up after human revision, and where ordinary bots confuse it. | Before-and-after text, model scores, and windowed comparisons of live edits. |

**Prototype snapshot:** **26.4 events/s** · **11 bot-marked (37%)** · **19 unflagged (63%)**. These 30 events span several Wikimedia projects and action types. The study will count English Wikipedia prose edits separately. [Original snapshot](wiki_stream_overview.html#snapshot)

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
    C["<b>SPARK · CHECK + SELECT</b><br/>Validate and deduplicate English Wikipedia article edits"]
    D["<b>MEDIAWIKI · FETCH THE DIFF</b><br/>Retrieve the before and after text for sampled edits"]
    E["<b>SPARK · SCORE + WINDOW</b><br/>Apply the frozen model and group scores by event time"]
    F["<b>STREAMLIT · INSPECT</b><br/>Show the diff, the score and event counts by window"]
    A ==> B ==> C ==> D ==> E ==> F
    classDef source fill:#D6F5EE,stroke:#007C70,stroke-width:3px,color:#092D28
    classDef transport fill:#DDEBFF,stroke:#245CA4,stroke-width:3px,color:#112B4D
    classDef compute fill:#FFE4C9,stroke:#B25418,stroke-width:3px,color:#442008
    classDef enrich fill:#FFF3CB,stroke:#9B6F10,stroke-width:3px,color:#3E2C0A
    classDef display fill:#F5DFFC,stroke:#883DA0,stroke-width:3px,color:#3C1945
    class A source
    class B transport
    class C,E compute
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

### Three evaluation tracks

| Report separately | Task and test result |
|---|---|
| **GEN · general rewrites** | Evaluate on held-out Wikipedia passages and their LLM rewrites. Report results by edit category or size where the sample supports it. |
| **MixSet · general rewrites after human revision** | Evaluate the text-only baseline on the published human-revised AI examples, using the corresponding comparison examples from MixSet. Report the external result alongside its genre differences. |
| **WETBench · neutrality revisions** | Evaluate the diff model on the English neutrality subset using aligned human and LLM revisions. Report results for this task on their own. |

Report counts and metrics per dataset. GEN and MixSet cover general rewriting, while this project uses WETBench specifically for neutrality revisions. Each result gets its own table or panel.

<details>
<summary><strong>How we train, split and evaluate</strong></summary>

- **Text baseline.** Fit TF–IDF and logistic regression on GEN’s Wikipedia passages. Keep related versions together by article where possible and by prompt family at minimum.
- **Diff model.** Use paired human and AI revisions with an actual before and after in both groups. Compare rewrite length, word overlap and sentence counts. A zero-change human example would make the task artificially easy.
- **Holdout.** Start with a proposed **70/15/15** split. Set the threshold on validation data. Report precision, recall and false-positive rate on the test set, with counts and a breakdown by edit size.
- **Transfer.** Compare performance on direct AI rewrites and MixSet’s human-revised AI text. Report the genre difference. Differences between corpora limit what we can attribute to human revision alone.

</details>

[GEN dataset](https://huggingface.co/datasets/szyszy/GEN) · [WETBench](https://huggingface.co/datasets/cs928346/WETBench) · [MixSet](https://huggingface.co/datasets/ONE-Lab/MixSet)

---

## 04 · Put the stream under pressure

<details open>
<summary><strong>Design choices and the tests that could prove them wrong</strong></summary>

| Course concept | Design choice | How we’ll tell if it works |
|---|---|---|
| **Topics, keys and partitions** | Keep raw Kafka events available for replay. Key article edits by wiki and page ID to keep page-local arrival order within a partition while distributing pages across partitions. | Replay a capture and inspect per-partition counts. Check for skew when one page is unusually active. |
| **Offsets, recovery and replay** | Use a Spark checkpoint for each query. Run experiments with separate checkpoints and explicit starting offsets. Use wiki + revision ID + model version for idempotent writes of scores. | Stop and restart mid-capture. Compare unique revision counts and verify that replaying a batch does not inflate stored scores. |
| **Schema and cleaning** | Parse typed fields, preserve raw events and record why edits were excluded. Keep article edits with usable timestamps and revision IDs. Track malformed rows and diff failures explicitly. | Reconcile received, filtered, failed and scored records across stages. Exercise malformed, duplicate and missing-ID examples using replay. |
| **Event time, windows and late data** | Start with **five-minute tumbling windows** for comparable dashboard buckets and a **two-minute watermark** as a pilot setting. Carry source timestamps through enrichment. | Inject delayed events on replay and observe which windows update. Tune the watermark against measured lag and verify the treatment of late arrivals. |
| **Throughput and backpressure** | Sample eligible edits before fetching diffs. Cap in-flight requests and retry within bounds. Report retrieval success by bot flag. | Compare input versus scored throughput, query lag and end-to-end delay. Check whether failures skew the comparison groups. |
| **Sinks and visualization** | Keep scored revision details for the example feed and window summaries for charts. Show provisional buckets separately from closed windows. | Reconcile each summary with the underlying scored edits. Check which charts update after a restart and late arrivals. |

</details>

[Wikimedia event fields](https://www.mediawiki.org/wiki/Manual:RCFeed/en) · [MediaWiki Compare API](https://www.mediawiki.org/wiki/API:Compare)

---

## 05 · Open the dashboard

1. **Show the edit.** Put before and after text side by side and reveal the score and Wikimedia bot flag.
2. **Zoom out.** Compare live score distributions for bot-marked and unflagged prose edits with similar change sizes. Show how many edits survived each filter.
3. **Make the detector explain itself through examples.** Inspect a high-scoring routine bot edit and a low-scoring human-revised AI example, if the data produces them. Compare those with the offline metrics to see where the detector's judgment breaks down.

| Dashboard number | Denominator or unit |
|---|---|
| Diff success | Successful retrievals ÷ attempted retrievals |
| Prose yield | Usable prose diffs ÷ successful retrievals |
| High-score share | Edits at or above the frozen threshold ÷ scored edits, per group |
| End-to-end delay | Seconds from Wikimedia event timestamp to stored score |

**First decision point.** Try a **30-minute pilot**. Aim for **30 usable prose diffs per bot-flag group** for an initial descriptive comparison. If prose bot edits are scarce, extend the capture and show routine bot changes as a distinct stress test. Record failures and exclusions so a percentage never hides a small or biased sample.

---

## 06 · Run the prototype

From the directory containing the project scripts, use a Python environment with Streamlit installed.

```bash
python3 -m pip install streamlit
python3 -m streamlit run live_dashboard.py
```

To capture a short source sample or follow edits in the terminal:

```bash
python3 explore_stream.py
python3 live.py
```

| Current files | Purpose |
|---|---|
| [`explore_stream.py`](explore_stream.py) | Samples 30 source events and summarizes their behavior. |
| [`live.py`](live.py) | Prints recent changes in the terminal. |
| [`live_dashboard.py`](live_dashboard.py) | Displays descriptive live metrics directly from Wikimedia. |
| [`wiki_stream_overview.html`](wiki_stream_overview.html) | Records the original architecture sketch and sample. |

### Final setup commands · before submission

Once the integrated entry points exist, document and verify these steps from a clean checkout, in this order.

1. Start the project’s services with Docker Compose (`docker compose up -d`, or `docker-compose up -d` for a legacy installation).
2. Document the Kafka broker address, topic names, and topic creation or verification commands. Add the exact command to launch the Wikimedia producer.
3. Add the exact `spark-submit` command, including the Spark–Kafka connector, the streaming job path, and the checkpoint and output settings.
4. Add the Streamlit command for the integrated dashboard and verify that a live edit reaches it.

The integrated Compose configuration and Kafka and Spark entry points are pending. The prototype commands above are available now.

---

## 07 · Team responsibilities

| Owner | Scope |
|---|---|
| **Marta** | **Kafka** · Ingest Wikimedia events, publish them to Kafka, and set up topics and replay. |
| **Rares** | **Spark Structured Streaming** · Read from Kafka, validate and process events, and build the event-time aggregations. |
| **Marta + Rares** | **Streaming ML and evaluation** · Train and validate the model, integrate live scoring, and evaluate the results together. |

### What remains for submission

- ✅ **Done** · Explore the source and build a direct-feed dashboard prototype.
- [ ] Pilot diff enrichment and count comparable prose edits.
- [ ] Train and evaluate the text baseline and revision comparison.
- [ ] Connect Kafka, Spark Structured Streaming, the model and the dashboard.
- [ ] Verify replay, restart behavior and late-event handling.
- [ ] Verify and document the Docker Compose, Kafka, `spark-submit`, and integrated dashboard commands from a clean checkout.
- [ ] Submit the final code, README and `report.pdf` on `main`. Both partners work on individual branches and document their contributions with regular commits.
