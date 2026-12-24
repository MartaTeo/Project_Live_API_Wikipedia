# Kafka pipeline

The live pipeline publishes Wikimedia page activity to two Kafka topics. The raw topic supports page sequences and comparisons across language editions. The revision topic adds sampled before-and-after text for the English Wikipedia prose study. Spark can consume either topic directly.

```text
Wikimedia recentchange
         |
         v
   Kafka raw topic  ------------------> Spark: page activity and edition analysis
         |
         v
   Revision worker --> Kafka revisions -> Spark: prose analysis and ML scoring
```

## Start the live pipeline

From the repository root (using the shared `docker-compose.yml`):

```bash
docker compose --profile live up --build -d
docker compose --profile live ps
docker compose --profile live logs -f producer revisions
```

Docker Compose starts a local broker with persistent storage, creates the topics, and runs both workers. The image includes Python and the Kafka client. The container build also uses the repository’s shared [diff helper](../pilot_diff.py). Include that file when sharing the Kafka implementation. Set `WIKIMEDIA_CONTACT` before startup to use your own email or public project URL in requests. The default is the project's GitHub URL.

To read a few records from the beginning of each live topic, open a second terminal at the repository root:

```bash
docker compose run --rm --no-deps producer inspect wiki.recentchange.raw.v1 --limit 3
docker compose run --rm --no-deps producer inspect wiki.recentchange.revisions.v1 --limit 3 --timeout 90
```

The inspector prints one JSON object per line with the topic, partition, offset, decoded key, and decoded value. Malformed JSON is printed as text with `value_error`, and null Kafka values are shown as null. It uses a fresh consumer group by default and leaves the revision worker's offsets alone. Add `--offset latest` to observe only newly arriving records. Exit the log tail with Ctrl+C. To stop the pipeline while preserving the broker log, consumer offsets, and producer cursor:

```bash
docker compose --profile live down
```

## Replay without Wikimedia

From the repository root:

```bash
docker compose up -d --wait kafka
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build producer replay
docker compose run --rm --no-deps producer inspect wiki.replay.raw.v1 --limit 6
docker compose run --rm --no-deps producer inspect wiki.replay.revisions.v1 --limit 2
```

The synthetic fixture exercises a bot follow-up on the same page, a negative byte delta, a late protection log, a quick page deletion, and a bot category event on a different edition. The two comparison records are already in the fixture, so replay makes no MediaWiki requests. Start a new Spark checkpoint for replay experiments. Repeating the replay appends records with the same fixture event IDs, which is useful for testing deduplication. Expect six raw events and two revision comparisons per replay.

A custom fixture can be supplied with `--file`. Each nonempty line must contain an `event` object and optionally a `comparison` object. Comparisons must refer to eligible revision pairs and contain either a fetched result with word counts and excerpts or a failed result with an error. Invalid rows are reported with their line number before that row is published. Previously acknowledged rows remain in Kafka if a later row fails.

The late protection log is deliberately sent after the bot edit although its event timestamp is earlier. Kafka preserves its publishing position within the same page partition. Across partitions, the inspector may display rows in a different order.

## Spark handoff

| Setting | Value |
|---|---|
| Spark running on the host | `127.0.0.1:19092` |
| Spark container on the `edit-between_default` Docker network | `kafka:29092` |
| Live raw events | `wiki.recentchange.raw.v1` |
| Live sampled revision comparisons | `wiki.recentchange.revisions.v1` |
| Offline replay topics | `wiki.replay.raw.v1` and `wiki.replay.revisions.v1` |
| Partitioning | Three partitions per topic. Key = `server_name\|namespace\|normalized title` in UTF-8. Both live topics use the original raw key. |
| Local retention | 24 hours or 128 MiB per partition, whichever applies first. One broker and replication factor one. |

For a separate Spark Compose project, attach the Spark service to the external network named `edit-between_default` after the Kafka project starts. Use `kafka.bootstrap.servers`, `subscribe`, and `startingOffsets` in the Kafka source options. Start at `earliest` for fixture replay or `latest` for only new events. Once a Spark checkpoint exists it determines how that query resumes.

Kafka provides binary `key` and `value`, plus `topic`, `partition`, `offset`, and `timestamp`. Cast the payload to a UTF-8 string and parse the JSON with an explicit schema. **Use the JSON payload's `timestamp` in Unix seconds for event time.** Live Kafka records use that value in milliseconds when available. Replay Kafka records use publish time for broker retention while preserving the original fixture event time in the JSON.

### Raw event value

The raw producer preserves the original Wikimedia JSON for Wikipedia editions, including the event types and language sites needed by Spark. It excludes other Wikimedia projects, known non-language sites, and canary records. Wikimedia fields vary by event type. A practical Spark projection is:

| Field | Spark type | Interpretation |
|---|---|---|
| `meta.id`, `meta.dt` | `STRING` inside `meta` | Source event identity and source metadata time, when present. |
| `id`, `timestamp` | `BIGINT` | Wiki-local event ID and event creation time in Unix seconds. |
| `server_name`, `wiki`, `title`, `type`, `user`, `comment` | `STRING` | Host, wiki identifier, page title, action kind, and actor metadata when available. |
| `namespace`, `bot` | `INT`, `BOOLEAN` | Page namespace and bot flag. Keep a missing flag distinct from `false`. |
| `revision.old`, `revision.new` | `BIGINT` inside `revision` | Parent and new revision. Page creations may have no parent. Logs may have no revision object. |
| `length.old`, `length.new` | `BIGINT` inside `length` | Page size in bytes for applicable events. |
| `log_id`, `log_type`, `log_action` | `BIGINT`, `STRING`, `STRING` | Log identifiers and details for log events. Extra raw fields remain available in the JSON. |

Prefer `meta.id` for deduplication, with `server_name + id` as a fallback. Group page sequences by the Kafka key or the corresponding wiki, namespace, and title fields. The producer replaces underscores with spaces and collapses whitespace while preserving case. Page moves can change the key. A missing title falls back to event identity so unrelated records do not share a page key.

### Revision comparison value

The worker samples only English Wikipedia article edits with a known bot flag and two distinct positive revision IDs. It reuses the project pilot's text and prose rules. Each attempted retrieval emits one outcome, including failures. Unselected events remain on the raw topic.

| Field | Spark type | Interpretation |
|---|---|---|
| `schema_version`, `source` | `INT`, `STRING` | Contract version `1`. Source is `live` or `replay`. |
| `event_id`, `server_name`, `title`, `user`, `comment` | `STRING` | Source identity, website hostname, page title, editor account and edit summary. Actor metadata may be null. The producer uses source identity or a deterministic fallback. |
| `namespace`, `timestamp`, `bot` | `INT`, `BIGINT`, `BOOLEAN` | Namespace, original event time in Unix seconds when valid, and bot flag. Invalid timestamps become null in revision records. |
| `old_revision`, `new_revision` | `BIGINT` | Revision IDs sent to MediaWiki Compare. |
| `status`, `error` | `STRING`, `STRING` | `fetched` or `failed`. `error` is null for successful requests. |
| `removed_words`, `added_words` | `INT` | Estimated changed prose words. Null on failure. |
| `size_band` | `STRING` | `8–24`, `25–74`, or `75+` based on the larger changed-word count. Null below threshold or on failure. |
| `before`, `after` | `STRING` | Changed excerpts, bounded to 1,600 characters per side. Long changes prioritize prose lines and can use cleaned excerpts to retain usable text. Counts and size bands describe the full comparison. Empty strings can represent a missing side. Both are null on failure. |
| `processed_at` | `STRING` | ISO 8601 UTC timestamp generated when the comparison outcome is assembled. |
| `upstream_topic`, `upstream_partition`, `upstream_offset` | `STRING`, `INT`, `BIGINT` | Coordinates of the corresponding raw Kafka record. |

Use `status = "fetched"` for fetched comparisons and `size_band IS NOT NULL` for prose candidates. Compute retrieval success over attempted records. The sampled topic has an intentional selection gap from the raw topic. Its proportions describe the sample, and the bot flag says whether Wikimedia marked the action as automated.

## Delivery and recovery

- The producer resumes using Wikimedia's last SSE cursor saved atomically after Kafka acknowledges an eligible event. The cursor also advances past filtered events and explicit cursor-only frames, including a reset of the cursor. A reconnect or a shutdown between the Kafka acknowledgement and cursor update can replay an event. Kafka's producer uses idempotence and `acks=all` for delivery acknowledgements. Every 100 incoming messages it logs received, acknowledged, filtered and malformed counts.
- The revision worker stores offsets after a sampling decision or an acknowledged enrichment outcome. Malformed JSON, non-object JSON and invalid raw payloads are logged with their partition and offset and skipped. A failed Kafka publication leaves the associated offset unprocessed for a retry. The worker commits stored offsets every two seconds and on orderly shutdown. A restart can produce a duplicate outcome. Deduplicate using `(event_id, new_revision)`.
- Revision requests are serial, with a default two-second gap after each request and a six-second per-group cooldown. On a MediaWiki limit or maxlag response, the worker continues consuming raw events and pauses revision retrieval for at least two minutes, honoring a longer HTTP `Retry-After` when supplied. Sampling is based on worker time, so busy periods and catch-up traffic can be underrepresented.
- The MediaWiki Compare helper uses a ten-second request timeout and a 500 KB response limit. Malformed or incomplete responses and retrieval failures are published as failed comparison outcomes. Revision worker logs summarize received and malformed events, eligible edits, cooldown skips, attempts, acknowledged fetched/failed results and prose candidates by bot flag every minute and on shutdown. Counters describe the current worker run, while Spark reconciles records persisted in Kafka.
- Kafka preserves producer order within a partition, while Wikimedia event timestamps can arrive out of order. Use the event timestamp in Spark for windows and keep the raw topic available for replay.
- The broker listens on loopback for host clients and on the Compose network for containers. It is intended for local coursework. Docker volumes hold the log and cursor.

## Verify Kafka independently

Run the unit tests from the repository root using the Kafka client image:

```bash
docker compose run --rm --no-deps --build --entrypoint python producer /app/kafka/test_pipeline.py -v
```

The tests mock the Kafka client and Wikimedia responses. They require no running broker or API access after the image has been built. They cover SSE framing and cursor recovery, Wikipedia filtering, normalized keys and event IDs, strict JSON and invalid-offset recovery, delivery acknowledgements, actor metadata, revision backoff, replay validation, inspector robustness, and citation/prose extraction.

To run directly on the host instead:

```bash
python -m pip install -r kafka/requirements.txt
python kafka/test_pipeline.py -v
```

For a broker-level check, start Kafka and create the topics if they are not already running:

```bash
docker compose up -d --wait kafka
docker compose run --rm --no-deps topics
docker compose run --rm --no-deps --build -e KAFKA_BROKER_TEST=1 --entrypoint python producer /app/kafka/test_broker.py -v
```

The broker test publishes the six fixture events to the replay topics only and reads the exact offsets acknowledged by Kafka. It verifies all four topics have three partitions, checks the two revision outcomes against their raw records, and confirms that keys, event times, actor metadata and source coordinates survive delivery. Repeated runs append another copy of the replay fixture, which remains safe for downstream deduplication.

During a live capture, monitor the workers in the Compose logs. A healthy revision worker continues acknowledging records during API cooldowns and resumes comparisons afterwards. Broker outages may cause a worker restart. Once the broker is available, the cursor or consumer group offsets determine where processing resumes.

[Wikimedia EventStreams](https://wikitech.wikimedia.org/wiki/Event_Platform/EventStreams_HTTP_Service) · [Recent change fields](https://www.mediawiki.org/wiki/Manual:RCFeed/en) · [MediaWiki Compare](https://www.mediawiki.org/wiki/API:Compare)
