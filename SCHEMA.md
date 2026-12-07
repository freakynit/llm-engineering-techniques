# Techniques database schema

`techniques.sqlite3` uses schema version 2 (`PRAGMA user_version`). It stores technique text, embeddings, source citations, and category assignments. Report citations link to Markdown sections in `source-1/`, `source-2/`, and `source-3/` using project-relative paths. The companion PDFs are available in those folders for reading and page lookup. Use SQLite with FTS5 and JSON support. The category vocabulary and assignment rules are defined in `CATEGORIZATION.md`.

## Tables and columns

### `techniques`

One row per technique. Use `slug` as the public lookup key and `id` for joins within the database.

| Column | Type | Contents |
| --- | --- | --- |
| `id` | INTEGER, primary key | SQLite row ID. Referenced by citations and category assignments and used as the FTS5 row ID. SQLite assigns it when omitted on insert. |
| `slug` | TEXT, unique | Human-readable identifier such as `dense-indexer-warmup-for-sparse-pretraining-or-checkpoint-conversion`. Keep it stable when editing the title if callers use it as a key. |
| `title` | TEXT | Display title and the highest-weighted field in the example BM25 ranking. |
| `summary` | TEXT | Overview of the technique. Markdown formatting is preserved. |
| `detail` | TEXT | Full technical detail, including implementation notes, lists, and examples. Markdown formatting is preserved. |
| `embedding` | BLOB | A unit-L2-normalized vector of 768 little-endian float32 values. The database enforces a length of 3,072 bytes. |

All text and embedding fields are required. The embedding input is the title, summary, and detail joined by two newline characters, in that order.

### `sources`

One row per cited resource. Multiple citations can reference the same row.

| Column | Type | Contents |
| --- | --- | --- |
| `path` | TEXT, primary key | Project-relative report path or absolute web URL, with the fragment separated into the citation. |
| `source_key` | TEXT | Filter key such as `source-2` for a report directory or `github.com` for web links. The same key can identify multiple resources. |
| `title` | TEXT | Display title of the report or web resource. |
| `format` | TEXT | One of `pdf`, `markdown`, or `web`. |

All columns are required. `sources_by_key` indexes `source_key`.

### `technique_sources`

One row per citation. The primary key is `(technique_id, ordinal)`. The `citations_by_source` index covers `(source_path, technique_id)`.

| Column | Type | Contents |
| --- | --- | --- |
| `technique_id` | INTEGER, foreign key | `techniques.id` of the cited technique. Deleting the technique cascades to its citations when foreign keys are enabled. |
| `ordinal` | INTEGER | Display order within the technique, starting at 1. Read citations with `ORDER BY ordinal`. |
| `source_path` | TEXT, foreign key | The corresponding `sources.path`. |
| `label` | TEXT | Citation display text, including report shorthand and locators when present. |
| `target` | TEXT | Full citation target, including its fragment when present. |
| `anchor` | TEXT, nullable | Fragment without the `#`, such as the Markdown heading ID `621-capability-evaluation` or the PDF viewer fragment `page=28`. |
| `anchor_page` | INTEGER, nullable | Positive page number parsed from a PDF `#page=N` link. Markdown citations use `NULL`. |
| `references_json` | TEXT | JSON array of referenced locations. Use `[]` for a citation without specific locations. |

Each location has a `kind` (`section`, `page`, `table`, `figure`, `appendix`, `equation`, or `algorithm`) and inclusive `start` and `end` bounds. Use integers for pages and strings for the other locators. Set both bounds to the same value for a single location. A Markdown link opens one heading. The structured locations retain all sections, tables, figures, and companion PDF pages cited by that row.

A citation to Kimi K3 §6.2.1, Tables 3–4, and pp. 28–30 uses `source-2/Kimi_K3_Technical_Report.md#621-capability-evaluation` as its target and stores three cited locations.

```json
[
  {"kind": "section", "start": "6.2.1", "end": "6.2.1"},
  {"kind": "table", "start": "3", "end": "4"},
  {"kind": "page", "start": 28, "end": 30}
]
```

### `categories`

One row per category. The vocabulary is defined in `CATEGORIZATION.md`; this table stores each category's stable key and display name.

| Column | Type | Contents |
| --- | --- | --- |
| `id` | INTEGER, primary key | SQLite row ID referenced by `technique_categories.category_id`. |
| `slug` | TEXT, unique | Stable kebab-case key such as `attention-sequence`. Use this in queries and application code. Do not rename an existing slug when its display name changes. |
| `name` | TEXT | Display name such as `Attention & Sequence Modeling`. |

All columns are required. Add a category only after documenting it in `CATEGORIZATION.md`.

### `technique_categories`

One row per technique-category assignment. A technique should have one to five categories. The primary key is `(technique_id, category_id)`, and `UNIQUE (technique_id, ordinal)` prevents two categories from sharing a position.

| Column | Type | Contents |
| --- | --- | --- |
| `technique_id` | INTEGER, foreign key | `techniques.id` of the categorized technique. Deleting the technique cascades to its category assignments when foreign keys are enabled. |
| `category_id` | INTEGER, foreign key | `categories.id` of the assigned category. |
| `ordinal` | INTEGER | Relevance order within the technique, from 1 to 5. `1` is the primary category. Read assignments with `ORDER BY ordinal`. |

The `CHECK` constraint on `ordinal` limits it to 1 through 5. The `technique_categories_max_five` and `technique_categories_max_five_update` triggers reject a sixth assignment and reject moving an assignment into a technique that already has five categories. The `technique_categories_by_category` index covers `(category_id, technique_id)`. The primary key covers lookup by technique. The triggers enforce the upper bound; the database does not require a minimum, so a categorization pass must ensure every technique has at least one category.

Category rows are not derived from `techniques.md`. `search_techniques.py build` creates these tables empty, and a rebuild replaces the database file. Preserve or reapply category assignments when rebuilding.

### `metadata`

| Column | Type | Contents |
| --- | --- | --- |
| `key` | TEXT, primary key | Metadata field name. |
| `value` | TEXT | Field value stored as text, including numeric values such as the vector dimension count. |

| Key | Contents |
| --- | --- |
| `embedding_model` | Model identifier, `jinaai/jina-embeddings-v2-base-en`. |
| `embedding_revision` | Pinned upstream revision of the encoder assets. |
| `embedding_file` | Project-relative path of the local ONNX model. |
| `embedding_sha256` | SHA-256 digest of the ONNX model file. |
| `embedding_dimensions` | Number of values per vector, `768`. |
| `embedding_dtype` | Binary encoding, `float32-le`. |
| `embedding_normalization` | Vector normalization, `l2`. |
| `embedding_pooling` | Token pooling mode, `mean`. |
| `source_document`, `source_sha256` | Historical import identifier and checksum. These describe the initial import snapshot. |

### `techniques_fts`

External-content FTS5 virtual table backed by `techniques`, with the `unicode61` tokenizer.

| Column | Contents |
| --- | --- |
| `rowid` | The corresponding `techniques.id`. |
| `title` | Indexed technique title. |
| `summary` | Indexed summary. |
| `detail` | Indexed full detail. |
| `rank` | Hidden FTS5 ranking column. Use an explicit `bm25(...)` call when setting field weights. |
| `techniques_fts` | Hidden FTS5 control column used for table-wide matches and maintenance commands. |

The `techniques_insert`, `techniques_update`, and `techniques_delete` triggers maintain the index when a row changes. FTS5 manages the `techniques_fts_data`, `techniques_fts_idx`, `techniques_fts_docsize`, and `techniques_fts_config` shadow tables.

## Search

Use BM25 for terms and phrases. Use semantic search to find techniques by meaning. The CLI returns JSON with each matching entry, its score, and its ordered citations.

```sh
python3 search_techniques.py search 'indexer warmup' --source source-3 --limit 3
python3 search_techniques.py search 'detail:"KL gradient"' --fts-query
.venv/bin/python search_techniques.py search 'convert a dense checkpoint to sparse attention' --mode semantic
```

Plain BM25 queries match any supplied term. `--fts-query` accepts native FTS5 expressions such as `AND`, quoted phrases, and column filters. `--source` works in both modes and filters by `sources.source_key`.

### BM25 in SQL

The weights 4, 2, and 1 apply to title, summary, and detail. Lower scores rank first. Use `EXISTS` for source filtering so entries with multiple matching citations appear once.

```sql
SELECT t.slug, t.title, bm25(techniques_fts, 4.0, 2.0, 1.0) AS score
FROM techniques_fts
JOIN techniques AS t ON t.id = techniques_fts.rowid
WHERE techniques_fts MATCH 'indexer AND warmup'
  AND EXISTS (
    SELECT 1
    FROM technique_sources AS ts
    JOIN sources AS s ON s.path = ts.source_path
    WHERE ts.technique_id = t.id AND s.source_key = 'source-3'
  )
ORDER BY score, t.id
LIMIT 5;
```

### Filter by cited page

Use `json_each` to query the cited PDF page ranges, including citations whose links open a Markdown section.

```sql
SELECT DISTINCT t.slug, ts.label, ts.target
FROM technique_sources AS ts
JOIN techniques AS t ON t.id = ts.technique_id
JOIN sources AS s ON s.path = ts.source_path
JOIN json_each(ts.references_json) AS loc
WHERE s.source_key = 'source-2'
  AND json_extract(loc.value, '$.kind') = 'page'
  AND 29 BETWEEN json_extract(loc.value, '$.start')
             AND json_extract(loc.value, '$.end')
ORDER BY t.slug, ts.target;
```

### Filter by category

Join `technique_categories` and `categories` to filter by the stable category slug. Read `ordinal` to show the primary category first. A technique can appear under several categories, so join once per category filter rather than expecting a single category column on `techniques`.

```sql
SELECT t.slug, t.title, tc.ordinal, c.slug AS category
FROM technique_categories AS tc
JOIN techniques AS t ON t.id = tc.technique_id
JOIN categories AS c ON c.id = tc.category_id
WHERE c.slug = 'attention-sequence'
ORDER BY t.slug, tc.ordinal;
```

`server.py` exposes the same filter as the `category` query parameter on `/api/techniques`. The `/api/catalog` response lists available categories with technique counts, and `/api/technique` returns each technique's categories in `ordinal` order.

### Semantic search in application code

Encode the query with the local `Embedder` in `search_techniques.py`. Read each candidate BLOB with `numpy.frombuffer(blob, dtype="<f4")`. Because the query and stored vectors are unit-normalized, their dot product is cosine similarity. Rank higher scores first. Apply source filters before scoring when the query targets specific reports. The current CLI computes exact similarities over the matching rows in Python.

## Update entries, citations, and categories

Write to the base tables in a transaction. Enable `PRAGMA foreign_keys = ON` on each write connection before beginning the transaction. Use parameterized statements for application-provided values.

- **Change text.** Generate an embedding from the final title, summary, and detail with the same local encoder. Write all four values in one `UPDATE`. The FTS5 trigger updates keyword search within the same transaction.
- **Add an entry.** Insert a unique slug, title, summary, detail, and the embedding together. Insert any new `sources` row before linking the citation. Use the returned technique ID to add citations in display order.
- **Change citations.** Prefer the local Markdown report and use a verified heading ID after `#`. Store the heading ID in `anchor` and use `NULL` for `anchor_page`. Preserve any cited PDF page ranges in `references_json`. Update or reorder the citation rows in the same transaction. Citation-only edits use the existing text embedding.
- **Change categories.** Replace the technique's `technique_categories` rows in relevance order, using `ordinal` 1 through 5. Use an existing `categories` row whenever possible. Add a `categories` row only after documenting the new category in `CATEGORIZATION.md`, so the database and vocabulary stay in sync. Category-only edits use the existing text embedding. The triggers reject a sixth category.
- **Delete an entry.** Deleting from `techniques` removes its indexed text and cascades to citations and category assignments with foreign keys enabled. Source rows can be shared by other entries. Remove a source row only after its last citation has been removed. Category rows can be shared by other techniques; remove one only after its last assignment has been removed.
- **Change the embedding model.** Re-embed the entire collection, update the metadata and query encoder together, and migrate the BLOB length constraint if the dimension changes.

### Update text and embedding together

Run this with the project Python environment from the project directory. Supply the complete final text fields. For a partial edit based on an earlier read, guard the update with the previously read values if more than one writer can edit the same record.

```python
import sqlite3
from contextlib import closing

from search_techniques import DATABASE, Embedder


def update_technique(slug, *, title, summary, detail):
    text = "\n\n".join((title, summary, detail))
    vector, = Embedder().encode([text])

    with closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode=rw", uri=True)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            updated = db.execute(
                """
                UPDATE techniques
                SET title = ?, summary = ?, detail = ?, embedding = ?
                WHERE slug = ?
                """,
                (title, summary, detail, vector.tobytes(), slug),
            )
            if updated.rowcount != 1:
                raise LookupError(slug)
```

After bulk edits, run `PRAGMA integrity_check` and `PRAGMA foreign_key_check`. The following FTS5 integrity command checks the index against its base table and requires a writable connection.

```sql
INSERT INTO techniques_fts(techniques_fts, rank) VALUES ('integrity-check', 1);
```
