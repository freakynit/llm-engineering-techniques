# LLM Engineering Tricks

A searchable catalog of techniques from large language model technical reports. Explore how model teams warm up sparse attention, compress the KV cache, train mixture-of-experts models, and optimize inference. Each entry links to its sources so you can check the implementation details in context.

## Browse the catalog

Use Python 3.12 with FTS5 enabled in its SQLite module. The included database is ready for keyword search with the Python standard library. Run this from the project directory.

```sh
python3 server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and try searching for `indexer warmup`. Filter by source or category, then open a result to read the technique and follow its citations. If port 8000 is busy, run `python3 server.py --port 8001`.

## Search from the terminal

```sh
python3 search_techniques.py search 'indexer warmup' --source source-3 --limit 3
python3 search_techniques.py search 'detail:"KL gradient"' --fts-query
```

The CLI returns JSON with each matching entry, its relevance score, and its citations. By default, keyword search matches any of the query terms and ranks results with BM25. Use `--fts-query` for SQLite FTS5 syntax such as phrases, field filters, and Boolean operators.

## Enable semantic search

Semantic search finds techniques by meaning, even when they use different words. It runs locally on the CPU using a Jina embedding model. The two model files total about 550 MB, and the pinned revision matches the embeddings in the included database. [Pinned model revision](https://huggingface.co/jinaai/jina-embeddings-v2-base-en/tree/322d4d7e2f35e84137961a65af894fda0385eb7a)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
hf download jinaai/jina-embeddings-v2-base-en model-w-mean-pooling.onnx tokenizer.json \
  --revision 322d4d7e2f35e84137961a65af894fda0385eb7a \
  --local-dir models/jina-embeddings-v2-base-en
```

Run `python server.py` from the virtual environment and select **Semantic** in the browser, or search from the terminal.

```sh
python search_techniques.py search 'convert a dense checkpoint to sparse attention' --mode semantic
```

## Explore the data and contribute

- [`techniques.sqlite3`](techniques.sqlite3) contains the technique notes, citations, categories, and embeddings.
- The `source-*` folders contain technical reports in PDF and, where available, Markdown.
- [`SCHEMA.md`](SCHEMA.md) explains the tables, includes SQL examples, and shows how to update entries.
- [`CATEGORIZATION.md`](CATEGORIZATION.md) lists the categories and explains how to assign them.

When suggesting a new technique or correcting an entry, include the report and the relevant section, page, figure, or table.

## License

[MIT License](LICENSE).
