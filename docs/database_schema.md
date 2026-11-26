# Run history database

TrafficLens stores image-run metadata without storing uploaded image bytes. Local
development uses SQLite at `data/history.db`; when `DATABASE_URL` is configured, the
application uses the PostgreSQL backend instead (for example, Neon in a deployed
environment). SQLite foreign keys are enabled for every local connection. Original
filenames are retained so a user can recognize a run; this is stated in the History
tab. The database is gitignored, including its write-ahead log files.

The SQLite schema is managed by `core.history.migrate`; the PostgreSQL schema is initialized by `core.postgres_history.migrate`. The migration version is stored in
`schema_version`; migrations are applied in ascending order. If the file is corrupt,
locked, or unwritable, the UI reports that history is unavailable while leaving image
counting available.

```mermaid
erDiagram
    runs ||--o{ model_results : has
    runs ||--o| reliability : records
    runs ||--o{ corrections : receives
    runs {
        text id PK
        text timestamp_utc
        text input_filename
        text image_sha256
        int width
        int height
        text settings_sha256
        text mode
        text selected_classes
        real threshold
        int rickshaw_mode
    }
    model_results {
        text run_id FK
        text model
        text weights_sha256
        int total_count
        text counts_by_class
        real inference_ms
    }
    reliability {
        text run_id PK, FK
        int count_range_min
        int count_range_max
        real agreement_count
        real agreement_box
        text flag_status
        text flag_source
        real predicted_error
    }
    corrections {
        int id PK
        text run_id FK
        text timestamp_utc
        text reviewer
        text corrected_counts
        text note
    }
    video_runs {
        text id PK
        text run_key
        text timestamp_utc
        text input_filename
        text content_sha256
        text settings_sha256
        text counts_by_class
        text model
        int rickshaw_mode
        real confidence
        int inbound
        int outbound
    }
    checks {
        int id PK
        text run_id
        text timestamp_utc
        text counts
        text not_sure
        text reviewer
        text note
        int source_correction_id
    }
    schema_version {
        int version PK
        text applied_at
    }
```

An idempotency constraint prevents repeated Streamlit reruns from duplicating a run
with the same image hash, settings hash, classes, threshold, mode, and rickshaw-mode
state. Indexes support image-hash and timestamp lookups.

## Example queries

List recent runs:

```sql
SELECT id, timestamp_utc, input_filename, mode, rickshaw_mode
FROM runs
ORDER BY timestamp_utc DESC
LIMIT 50;
```

Summarize model counts for a run:

```sql
SELECT model, total_count, counts_by_class, inference_ms
FROM model_results
WHERE run_id = :run_id
ORDER BY model;
```

List runs with their latest correction:

```sql
SELECT r.id, r.input_filename, c.reviewer, c.timestamp_utc, c.corrected_counts
FROM runs AS r
JOIN corrections AS c ON c.run_id = r.id
WHERE c.id = (
    SELECT MAX(c2.id) FROM corrections AS c2 WHERE c2.run_id = r.id
);
```

History schema version 3 adds `checks` and model/count metadata for video runs. Existing
`corrections` rows are copied to `checks` with their reviewer and note preserved; the
original rows remain intact. New checks append the selected run id, timestamp, entered
category counts, and per-category Not sure flags. Check records are not written to
`LABELS.csv` and do not update model weights or inference settings. A check can reference
either an image `runs` row or a `video_runs` row; media bytes are not retained.

`video_runs` stores only the uploaded or sample filename, content and settings hashes,
source/licence note, selected line and time range, partial status, aggregate tracking
counts, model identity, confidence, and per-category crossing counts. It does not store
video bytes, frames, plate crops, or plate text. Plate history fields are restricted to
whether plate reading was enabled and the counts read/not legible.
