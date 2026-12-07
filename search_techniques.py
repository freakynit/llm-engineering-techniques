"""Build and search the local techniques index."""

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
MARKDOWN = ROOT / "techniques.md"
DATABASE = ROOT / "techniques.sqlite3"
MODEL_ID = "jinaai/jina-embeddings-v2-base-en"
MODEL_REVISION = "322d4d7e2f35e84137961a65af894fda0385eb7a"
MODEL_DIR = ROOT / "models" / "jina-embeddings-v2-base-en"
MODEL_FILE = MODEL_DIR / "model-w-mean-pooling.onnx"
MODEL_SHA256 = "f66a1ed716aba330616d750db872e6b535eb585bd6aed390207037b7e4085410"
DIMENSIONS = 768
MAX_TOKENS = 8192

HEADING = re.compile(r"^##[ \t]+(.+?)\s*$", re.MULTILINE)
DETAIL = re.compile(r"^###[ \t]+Detail[ \t]*$", re.MULTILINE)
LINK = re.compile(r"\[([^\]\n]+)\]\(([^\s()]+)\)")
CITATION_LINE = re.compile(rf"{LINK.pattern}(?:\s*·\s*{LINK.pattern})*")
LOCATOR = r"(?:[A-Z](?:\.\d+)*|\d+(?:\.\d+)*)"
SPAN = rf"{LOCATOR}(?:\s*[–—-]\s*{LOCATOR})?"
REFERENCE = re.compile(
    rf"(?P<kind>§{{1,2}}|\b(?:pp?\.|appendix|appendices|tables?|figures?|algorithms?|equations?))"
    rf"\s*(?P<spans>{SPAN}(?:\s*,\s*{SPAN})*)(?![\w.])",
    re.IGNORECASE,
)

SCHEMA = f"""
PRAGMA user_version = 2;

CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) STRICT;

CREATE TABLE techniques (
    id INTEGER PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    detail TEXT NOT NULL,
    embedding BLOB NOT NULL CHECK (length(embedding) = {DIMENSIONS * 4})
) STRICT;

CREATE TABLE sources (
    path TEXT PRIMARY KEY,
    source_key TEXT NOT NULL,
    title TEXT NOT NULL,
    format TEXT NOT NULL CHECK (format IN ('pdf', 'markdown', 'web'))
) STRICT;

CREATE TABLE technique_sources (
    technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    source_path TEXT NOT NULL REFERENCES sources(path),
    label TEXT NOT NULL,
    target TEXT NOT NULL,
    anchor TEXT,
    anchor_page INTEGER CHECK (anchor_page > 0),
    references_json TEXT NOT NULL CHECK (json_valid(references_json)),
    PRIMARY KEY (technique_id, ordinal)
) STRICT;

CREATE TABLE categories (
    id   INTEGER PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL
) STRICT;

CREATE TABLE technique_categories (
    technique_id INTEGER NOT NULL REFERENCES techniques(id) ON DELETE CASCADE,
    category_id  INTEGER NOT NULL REFERENCES categories(id),
    ordinal      INTEGER NOT NULL CHECK (ordinal BETWEEN 1 AND 5),
    PRIMARY KEY (technique_id, category_id),
    UNIQUE (technique_id, ordinal)
) STRICT;

CREATE INDEX sources_by_key ON sources(source_key);
CREATE INDEX citations_by_source ON technique_sources(source_path, technique_id);
CREATE INDEX technique_categories_by_category
    ON technique_categories (category_id, technique_id);

CREATE TRIGGER technique_categories_max_five
BEFORE INSERT ON technique_categories
WHEN (SELECT COUNT(*) FROM technique_categories WHERE technique_id = NEW.technique_id) >= 5
BEGIN
    SELECT RAISE(ABORT, 'a technique may have at most 5 categories');
END;

CREATE TRIGGER technique_categories_max_five_update
BEFORE UPDATE OF technique_id ON technique_categories
WHEN NEW.technique_id <> OLD.technique_id
 AND (SELECT COUNT(*) FROM technique_categories WHERE technique_id = NEW.technique_id) >= 5
BEGIN
    SELECT RAISE(ABORT, 'a technique may have at most 5 categories');
END;

CREATE VIRTUAL TABLE techniques_fts USING fts5(
    title, summary, detail, content='techniques', content_rowid='id', tokenize='unicode61'
);

CREATE TRIGGER techniques_insert AFTER INSERT ON techniques BEGIN
    INSERT INTO techniques_fts(rowid, title, summary, detail)
    VALUES (new.id, new.title, new.summary, new.detail);
END;

CREATE TRIGGER techniques_delete AFTER DELETE ON techniques BEGIN
    INSERT INTO techniques_fts(techniques_fts, rowid, title, summary, detail)
    VALUES ('delete', old.id, old.title, old.summary, old.detail);
END;

CREATE TRIGGER techniques_update AFTER UPDATE OF id, title, summary, detail ON techniques BEGIN
    INSERT INTO techniques_fts(techniques_fts, rowid, title, summary, detail)
    VALUES ('delete', old.id, old.title, old.summary, old.detail);
    INSERT INTO techniques_fts(rowid, title, summary, detail)
    VALUES (new.id, new.title, new.summary, new.detail);
END;
"""

SOURCE_FILTER = """
    (? IS NULL OR EXISTS (
        SELECT 1
        FROM technique_sources AS ts
        JOIN sources AS s ON s.path = ts.source_path
        WHERE ts.technique_id = t.id AND s.source_key = ?
    ))
"""
RESULT_COLUMNS = "t.id, t.slug, t.title, t.summary, t.detail"


@dataclass
class Entry:
    slug: str
    title: str
    summary: str
    detail: str
    citations: list[tuple[str, str]]


def parse_document(markdown):
    headings = list(HEADING.finditer(markdown))
    if not headings:
        raise ValueError("techniques.md contains no level-two headings")

    source_titles = {target: label for label, target in LINK.findall(markdown[:headings[0].start()])}
    entries = []
    slugs = set()
    for i, heading in enumerate(headings):
        title = heading.group(1).strip()
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        if not slug or slug in slugs:
            raise ValueError(f"Missing or duplicate heading slug for {title!r}")
        slugs.add(slug)

        end = headings[i + 1].start() if i + 1 < len(headings) else len(markdown)
        lines = markdown[heading.end():end].strip().splitlines()
        citation_lines = []
        while lines and (not lines[-1].strip() or CITATION_LINE.fullmatch(lines[-1].strip())):
            citation_lines.append(lines.pop())
        citations = LINK.findall("\n".join(reversed(citation_lines)))
        parts = DETAIL.split("\n".join(lines), maxsplit=1)
        summary, detail = (parts + [""])[:2]
        entries.append(Entry(slug, title, summary.strip(), detail.strip(), citations))
    return entries, source_titles


def parse_references(label):
    references = []
    for match in REFERENCE.finditer(label):
        kind = match["kind"].lower()
        if kind.startswith("§"):
            kind = "section"
        elif kind in {"p.", "pp."}:
            kind = "page"
        elif kind in {"appendix", "appendices"}:
            kind = "appendix"
        else:
            kind = kind.rstrip("s")

        for span in match["spans"].split(","):
            start, _, end = span.strip().translate(str.maketrans("–—", "--")).partition("-")
            start, end = start.strip(), end.strip() or start.strip()
            if kind == "page":
                start, end = int(start), int(end)
            references.append({"kind": kind, "start": start, "end": end})
    return references


class Embedder:
    def __init__(self):
        import onnxruntime
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = onnxruntime.InferenceSession(
            str(MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        import numpy as np

        tokens = self.tokenizer.encode_batch(texts)
        if len(tokens[0].ids) > MAX_TOKENS:
            raise ValueError(f"Embedding input exceeds the model's {MAX_TOKENS}-token limit")
        inputs = {
            "input_ids": np.array([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": np.array([item.attention_mask for item in tokens], dtype=np.int64),
            "token_type_ids": np.array([item.type_ids for item in tokens], dtype=np.int64),
        }
        vectors, = self.session.run(None, inputs)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if vectors.shape != (len(texts), DIMENSIONS) or not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("The encoder returned invalid embeddings")
        return (vectors / norms).astype("<f4", copy=False)


def insert_citations(db, technique_id, citations, source_titles):
    for ordinal, (label, target) in enumerate(citations, start=1):
        path, _, anchor = target.partition("#")
        url = urlsplit(path)
        if url.scheme:
            source_key, media_format = url.netloc, "web"
        else:
            source_path = Path(path)
            source_key = source_path.parts[0]
            media_format = {".pdf": "pdf", ".md": "markdown"}[source_path.suffix.lower()]
        page = re.fullmatch(r"page=(\d+)", anchor)
        db.execute(
            "INSERT INTO sources VALUES (?, ?, ?, ?) ON CONFLICT(path) DO NOTHING",
            (path, source_key, source_titles.get(path, label), media_format),
        )
        db.execute(
            "INSERT INTO technique_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (technique_id, ordinal, path, label, target, anchor or None,
             int(page[1]) if page else None, json.dumps(parse_references(label))),
        )


def build_index(database):
    markdown = MARKDOWN.read_bytes()
    entries, source_titles = parse_document(markdown.decode("utf-8"))
    with MODEL_FILE.open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("The local ONNX file differs from the pinned model export")
    embedder = Embedder()
    metadata = {
        "source_document": MARKDOWN.name,
        "source_sha256": hashlib.sha256(markdown).hexdigest(),
        "embedding_model": MODEL_ID,
        "embedding_revision": MODEL_REVISION,
        "embedding_file": MODEL_FILE.relative_to(ROOT).as_posix(),
        "embedding_sha256": MODEL_SHA256,
        "embedding_dimensions": str(DIMENSIONS),
        "embedding_dtype": "float32-le",
        "embedding_normalization": "l2",
        "embedding_pooling": "mean",
    }

    with TemporaryDirectory(dir=database.parent, prefix=".techniques-build-") as tmp:
        staged = Path(tmp) / database.name
        with closing(sqlite3.connect(staged)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            with db:
                db.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
                batch_size = 4
                for start in range(0, len(entries), batch_size):
                    batch = entries[start:start + batch_size]
                    texts = [f"{entry.title}\n\n{entry.summary}\n\n{entry.detail}" for entry in batch]
                    for index, (entry, vector) in enumerate(zip(batch, embedder.encode(texts)), start + 1):
                        db.execute(
                            "INSERT INTO techniques VALUES (?, ?, ?, ?, ?, ?)",
                            (index, entry.slug, entry.title, entry.summary, entry.detail, vector.tobytes()),
                        )
                        insert_citations(db, index, entry.citations, source_titles)
                db.execute("INSERT INTO techniques_fts(techniques_fts, rank) VALUES ('integrity-check', 1)")
        staged.replace(database)
    return len(entries)


def citation_rows(db, technique_id):
    rows = db.execute(
        """
        SELECT s.source_key, s.title AS source_title, s.path AS source_path, s.format,
               ts.label, ts.target, ts.anchor, ts.anchor_page, ts.references_json
        FROM technique_sources AS ts
        JOIN sources AS s ON s.path = ts.source_path
        WHERE ts.technique_id = ?
        ORDER BY ts.ordinal
        """,
        (technique_id,),
    )
    results = []
    for row in rows:
        citation = dict(row)
        citation["references"] = json.loads(citation.pop("references_json"))
        results.append(citation)
    return results


def search_bm25(db, query, source=None, limit=5, *, fts_query=False):
    """Rank by FTS5 BM25, with lower scores first."""
    if not fts_query:
        terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
        if not terms:
            return []
        query = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
    rows = db.execute(
        f"""
        SELECT {RESULT_COLUMNS}, bm25(techniques_fts, 4.0, 2.0, 1.0) AS bm25
        FROM techniques_fts
        JOIN techniques AS t ON t.id = techniques_fts.rowid
        WHERE techniques_fts MATCH ? AND {SOURCE_FILTER}
        ORDER BY bm25, t.id
        LIMIT ?
        """,
        (query, source, source, limit),
    )
    return [dict(row, sources=citation_rows(db, row["id"])) for row in rows]


def search_semantic(db, query, source=None, limit=5, *, embedder=None):
    """Rank by exact cosine similarity over the stored unit vectors."""
    import numpy as np

    rows = db.execute(
        f"SELECT {RESULT_COLUMNS}, embedding FROM techniques AS t WHERE {SOURCE_FILTER} ORDER BY t.id",
        (source, source),
    ).fetchall()
    if not rows:
        return []
    metadata = dict(db.execute("SELECT key, value FROM metadata"))
    if (metadata["embedding_sha256"], metadata["embedding_dtype"]) != (MODEL_SHA256, "float32-le"):
        raise ValueError("The index embedding format differs from the local encoder")
    query_vector, = (embedder or Embedder()).encode([query])
    vectors = np.stack([np.frombuffer(row["embedding"], dtype="<f4") for row in rows])
    scores = vectors @ query_vector
    results = []
    for index in np.argsort(-scores, kind="stable")[:limit]:
        result = dict(rows[index])
        del result["embedding"]
        result["cosine_similarity"] = float(np.clip(scores[index], -1, 1))
        result["sources"] = citation_rows(db, result["id"])
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Rebuild the generated database from techniques.md")
    search = commands.add_parser("search", help="Search the index and return JSON results")
    search.add_argument("query")
    search.add_argument("--mode", choices=("bm25", "semantic"), default="bm25")
    search.add_argument("--source", help="Restrict results to a source key such as source-3")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--fts-query", action="store_true", help="Interpret query as native FTS5 syntax")
    args = parser.parse_args()
    database = args.database.resolve()

    try:
        if args.command == "build":
            print(f"Indexed {build_index(database)} techniques in {database}")
            return
        if args.limit < 1 or not args.query.strip():
            parser.error("Search requires a non-empty query and a positive limit")
        if args.fts_query and args.mode != "bm25":
            parser.error("--fts-query requires BM25 search")
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            if args.mode == "bm25":
                results = search_bm25(db, args.query, args.source, args.limit, fts_query=args.fts_query)
            else:
                results = search_semantic(db, args.query, args.source, args.limit)
        print(json.dumps(results, ensure_ascii=False, indent=2))
    except (OSError, ImportError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
