# SCOTUS Search

Full-text search across ~140,000 Supreme Court opinions (1953–present) using SQLite FTS5.

## Prerequisites

- [Bun](https://bun.sh) v1.1+
- `db/scotus.db` populated from the Harvard COLD dataset (via `ingest/`)

## Setup

```bash
bun install

# Copy the database from ingest (if not already in db/)
cp ingest/scotus.db db/scotus.db

# Build the FTS5 full-text search index
bun run setup-fts
```

## Development

```bash
bun dev
```

Open http://localhost:3000

## Production

```bash
bun start
```

## Architecture

- `src/index.ts` — Bun.serve API with search, case detail, and authors endpoints
- `src/App.tsx` — React frontend with Tailwind CSS
- `db/` — SQLite database directory (gitignored)
- `ingest/` — Data pipeline: Python scripts to download/build the COLD dataset, plus `setup_fts.ts` to create the FTS5 search index

## API

- `GET /api/search?q=term&author=&type=&date_from=&date_to=&limit=20&offset=0` — BM25-ranked full-text search with snippet highlights
- `GET /api/case/:id` — Full case metadata and opinion text
- `GET /api/authors` — Distinct authors with opinion counts
