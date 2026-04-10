# SCOTUS Search

Full-text search across ~140,000 Supreme Court opinions (1953–present) using SQLite FTS5.

## Prerequisites

- [Bun](https://bun.sh) v1.1+
- [uv](https://docs.astral.sh/uv/) (for Python ingest and eval scripts)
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

## Eval

There are two eval runners — a local CLI and a Braintrust integration. Both use the same query set (`eval/queries.json`) and metrics.

### Local eval (no account needed)

Runs retrieval benchmarks and stores results in SQLite tables (`benchmark_runs`, `benchmark_summary`). Prints a comparison table against previous runs.

```bash
bun run eval
```

### Braintrust eval

Tracks experiments in [Braintrust](https://braintrust.dev) with a web UI for comparing runs across iterations.

```bash
# Add your API key to .env (use export so `source` works)
echo 'export BRAINTRUST_API_KEY=sk-your-key' > .env

bun run eval:bt
```

### Metrics

Both runners compute per-query and aggregate:
- **Recall@5/10/20** — fraction of ideal results in top K
- **MRR** — reciprocal rank of the first relevant result
- **NDCG@10** — normalized discounted cumulative gain

### Query categories

The 23 test queries span 6 categories: `exact_term`, `conceptual`, `metadata`, `compound`, `needle`, `ambiguous`. This lets you see where a retrieval strategy excels or struggles.

## Retrieval Strategies

### 1. BM25 via FTS5 (baseline)

**What:** Keyword search using SQLite's built-in FTS5 extension with porter stemming.

**How it works:** FTS5 builds an inverted index over `opinion_text`. At query time, each search term is matched against the index and results are ranked by BM25 — a TF-IDF variant that scores documents higher when they contain rare query terms frequently, penalizing very long documents. Porter stemming normalizes words to their root form (e.g., "protecting" matches "protection").

**Strengths:** Fast (<100ms), zero dependencies, great for exact legal terms like "qualified immunity" or "Chevron deference." Needle-in-haystack queries (finding a specific case by name) work well.

**Weaknesses:** Fails on conceptual queries where the user's words don't appear in the opinion text. "When can government take private property" won't match opinions that say "eminent domain" or "just compensation." Also struggles with metadata-style queries ("Scalia dissents about federalism") since it only searches opinion text, not author or opinion type.

**Baseline scores:** MRR 27.7%, NDCG@10 18.7% across 23 test queries.

## Architecture

- `src/index.ts` — Bun.serve API with search, case detail, and authors endpoints
- `src/App.tsx` — React frontend with Tailwind CSS
- `db/` — SQLite database directory (gitignored)
- `ingest/` — Data pipeline: Python scripts to download/build the COLD dataset, plus `setup_fts.ts` to create the FTS5 search index
- `eval/` — Retrieval benchmarks: query set, metrics, local runner, Braintrust integration

## API

- `GET /api/search?q=term&author=&type=&date_from=&date_to=&limit=20&offset=0` — BM25-ranked full-text search with snippet highlights
- `GET /api/case/:id` — Full case metadata and opinion text
- `GET /api/authors` — Distinct authors with opinion counts
