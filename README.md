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

# Chunk and embed opinions for semantic search (~20 min on CPU)
uv run --script ingest/chunk_opinions.py
uv run --script ingest/embed_chunks.py

# Build the sqlite-vec vector index
bun run setup-vec
```

## Development

```bash
# Start the embedding server (needed for semantic search)
bun run embed-server

# In another terminal, start the dev server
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
bun run eval                          # BM25 only
bun run eval -- --strategy semantic   # semantic only
```

### Braintrust eval

Tracks experiments in [Braintrust](https://braintrust.dev) with a web UI for comparing runs across iterations.

```bash
# Add your API key to .env (use export so `source` works)
echo 'export BRAINTRUST_API_KEY=sk-your-key' > .env

bun run eval:bt                                        # BM25
bun run eval:bt -- --strategy semantic                 # semantic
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

### 2. Naive Semantic Search (vector)

**What:** Chunk opinions into ~500-token passages, embed with `BAAI/bge-small-en-v1.5` (384-dim), search by cosine similarity via `sqlite-vec`.

**How it works:** Each merits opinion is split into overlapping chunks (~500 tokens, ~50 token overlap, paragraph-aware). Each chunk is embedded into a 384-dimensional vector using a sentence-transformer model. At query time, the query is embedded with the same model and the nearest chunks are found by cosine distance. Results are deduplicated by opinion to return unique cases.

**Strengths:** Understands semantic similarity — "government taking private property" matches opinions about "eminent domain" even without shared keywords. Good for conceptual and paraphrased queries.

**Weaknesses:** Slower than BM25 (requires embedding server). Struggles with exact legal terms where BM25 excels. Sensitive to chunk boundaries — relevant information split across chunks may be missed. Returns plausible-looking but wrong results more often than BM25.

**Scores:** MRR 19.1%, NDCG@10 10.9% across 23 test queries. Worse than BM25 overall — confirms that naive semantic search is not a strict upgrade.

### 3. Hybrid Search with Reciprocal Rank Fusion (RRF)

**What:** Run BM25 and semantic search in parallel, combine results using RRF.

**How it works:** Both retrievers return their top 50 results independently. RRF assigns each result a score based on its rank in each list: `score(doc) = sum(1 / (k + rank))` where k=60 (standard constant). Documents that appear in both lists get boosted; documents that rank highly in either list are preserved. The fused list is sorted by combined RRF score.

**Strengths:** Captures both BM25's precision on exact terms and semantic's recall on concepts. Parameter-free (no weight tuning needed). Robust — even if one retriever returns garbage for a query, the other retriever's good results still surface.

**Weaknesses:** Slower than either individual strategy (runs both). Still can't handle metadata queries. Quality is bounded by the quality of the two underlying retrievers.

**Scores:** MRR 28.4%, NDCG@10 17.2%. Marginal improvement over BM25 alone — the semantic retriever is too weak on this corpus to contribute much complementary signal.

### 4. Metadata-Aware Hybrid (LLM query parsing)

**What:** Use Claude Sonnet to parse natural language queries into structured filters (author, date range, opinion type) + a cleaned search query, then run hybrid RRF on the pre-filtered subset.

**How it works:** Before retrieval, the query is sent to Claude Sonnet which extracts structured metadata (e.g., "Scalia dissents about federalism" → `{author: "Scalia", opinion_type: "dissent", search_query: "federalism"}`). Implicit dates are resolved ("Warren Court" → 1953-1969). Both BM25 and semantic retrievers are then run with SQL pre-filters applied, and results are fused with RRF.

**Strengths:** Handles metadata-style queries that all previous strategies scored 0% on. Pre-filtering reduces noise — searching 500 Scalia dissents instead of 140k opinions. The LLM understands implicit references like court eras and justice nicknames.

**Weaknesses:** Adds ~500ms-1s latency for the LLM API call. Costs ~$0.002 per query. Can misparse ambiguous queries. Requires an API key (not fully local).

**Scores:** MRR 30.5%, NDCG@10 19.7%. Metadata queries jumped from 0% to 16.7% MRR — `meta_01` ("Scalia dissents about federalism") went from MISS to R@10=0.70. All other categories held steady. Latency 3s due to LLM call overhead.

### 5. Reranked Hybrid (cross-encoder)

**What:** Retrieve top-100 candidates with metadata-aware hybrid, then rerank with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to reorder by relevance.

**How it works:** The cross-encoder takes (query, document) pairs and scores them jointly — unlike bi-encoders which embed query and document separately. This "late interaction" is much more accurate because it can attend across both texts. We fetch the first ~1500 chars of each candidate opinion, score all 100, and return the top 20.

**Strengths:** Largest quality jump of any iteration (+39% relative MRR). Compound queries jumped from 8.3% to 50% MRR — the cross-encoder understands whether a passage actually addresses a multi-aspect question. Conceptual queries nearly doubled.

**Weaknesses:** Slowest strategy yet (6.7s avg). Reranking 100 candidates on CPU takes ~3s on top of the LLM parsing and embedding. The model is trained on MS MARCO (web search), not legal text — a legal-specific reranker would likely do better.

**Scores:** MRR 42.5%, NDCG@10 22.9%, R@20 30.6%. Best scores across every metric. Ambiguous queries remain near 0% — these need query decomposition (iteration 8).

### 6. Generation with Grounded Citations

**What:** An "Ask a Question" mode that retrieves relevant opinion passages, sends them to Claude Sonnet, and streams a synthesized answer with inline citations linking back to source opinions.

**How it works:** The question goes through the full hybrid+meta retrieval pipeline to get the top 10 opinions. The first ~2000 chars of each are sent to Claude as numbered sources with instructions to cite every claim using `[Source N]` format. The response streams via SSE so the user sees the answer as it's generated. Citation markers are rendered as clickable links to the case detail page.

**What this adds:** This is the first iteration that generates text rather than just retrieving it. It doesn't change retrieval scores — it adds a generation layer on top. The quality of the answer depends entirely on the quality of retrieval from previous iterations.

**Not evaluated by the retrieval benchmark.** Generation quality requires different metrics (faithfulness, citation accuracy, answer relevance) which are out of scope for this iteration.

## Architecture

- `src/index.ts` — Bun.serve API with search, case detail, and authors endpoints
- `src/App.tsx` — React frontend with Tailwind CSS
- `db/` — SQLite database directory (gitignored)
- `ingest/` — Data pipeline: COLD dataset download, FTS5 index, chunking, embedding, sqlite-vec index
- `eval/` — Retrieval benchmarks: query set, metrics, local runner, Braintrust integration

## API

- `GET /api/search?q=term&strategy=bm25|semantic&author=&type=&date_from=&date_to=&limit=20&offset=0` — search with strategy selection, filters, and pagination
- `GET /api/case/:id` — Full case metadata and opinion text
- `GET /api/authors` — Distinct authors with opinion counts
