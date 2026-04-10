import { Database } from "bun:sqlite";
import { serve } from "bun";
import * as sqliteVec from "sqlite-vec";
import index from "./index.html";
import { parseQuery } from "./query_parser";

// macOS ships a SQLite build that blocks extensions; use Homebrew's instead
Database.setCustomSQLite("/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib");

const DB_PATH = process.env.DB_PATH || "./db/scotus.db";
const EMBED_URL = process.env.EMBED_URL || "http://127.0.0.1:7900/embed";

const db = new Database(DB_PATH, { readonly: true });
sqliteVec.load(db);
db.run("PRAGMA journal_mode=WAL");

// ---------------------------------------------------------------------------
// BM25 search
// ---------------------------------------------------------------------------

const bm25SearchQuery = (where: string) => `
  SELECT
    o.id AS opinion_id,
    o.case_id,
    o.type,
    o.author_str,
    o.per_curiam,
    c.case_name,
    c.date_filed,
    c.citation_count,
    c.citations,
    snippet(opinions_fts, 0, '<mark>', '</mark>', '…', 40) AS snippet,
    bm25(opinions_fts) AS rank
  FROM opinions_fts
  JOIN opinions o ON o.id = opinions_fts.rowid
  JOIN cases c ON c.id = o.case_id
  WHERE opinions_fts MATCH $query
  ${where}
  ORDER BY rank
  LIMIT $limit OFFSET $offset
`;

const bm25CountQuery = (where: string) => `
  SELECT COUNT(*) AS total
  FROM opinions_fts
  JOIN opinions o ON o.id = opinions_fts.rowid
  JOIN cases c ON c.id = o.case_id
  WHERE opinions_fts MATCH $query
  ${where}
`;

function sanitizeFtsQuery(raw: string): string {
  const tokens = raw.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return '""';
  return tokens.map(t => `"${t.replace(/"/g, '""')}"`).join(" ");
}

function searchBm25(q: string, limit: number, offset: number, where: string, bindings: Record<string, string>) {
  const ftsQuery = sanitizeFtsQuery(q);
  const allBindings = { $query: ftsQuery, $limit: limit, $offset: offset, ...bindings };
  const results = db.query(bm25SearchQuery(where)).all(allBindings);
  const countRow = db.query(bm25CountQuery(where)).get(allBindings) as { total: number };
  return { results, total: countRow.total };
}

// ---------------------------------------------------------------------------
// Semantic search
// ---------------------------------------------------------------------------

async function embedQuery(text: string): Promise<Float32Array> {
  const res = await fetch(EMBED_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(`Embed server error: ${res.status}`);
  const data = await res.json() as { embedding: number[] };
  return new Float32Array(data.embedding);
}

function searchSemantic(queryEmbedding: Float32Array, limit: number, offset: number, where: string, bindings: Record<string, string>) {
  // Get more results than needed to allow for offset pagination and filtering
  const fetchLimit = limit + offset + 50;

  // KNN search returns chunk_id + distance; we need to join back to opinions and cases
  const rows = db.query(`
    SELECT
      cv.chunk_id,
      cv.distance,
      ch.opinion_id,
      ch.text AS chunk_text,
      o.case_id,
      o.type,
      o.author_str,
      o.per_curiam,
      c.case_name,
      c.date_filed,
      c.citation_count,
      c.citations
    FROM chunks_vec cv
    JOIN chunks ch ON ch.id = cv.chunk_id
    JOIN opinions o ON o.id = ch.opinion_id
    JOIN cases c ON c.id = o.case_id
    WHERE cv.embedding MATCH ?1
      AND cv.k = ?2
      ${where.replace(/\$(\w+)/g, (_, name) => bindings[`$${name}`] ? `'${bindings[`$${name}`]}'` : `$${name}`)}
    ORDER BY cv.distance
  `).all(queryEmbedding, fetchLimit);

  // Deduplicate by opinion_id (keep best-matching chunk per opinion)
  const seen = new Set<number>();
  const deduped: typeof rows = [];
  for (const row of rows as any[]) {
    if (!seen.has(row.opinion_id)) {
      seen.add(row.opinion_id);
      deduped.push(row);
    }
  }

  // Apply offset/limit after dedup
  const paged = deduped.slice(offset, offset + limit);

  const results = paged.map((r: any) => ({
    opinion_id: r.opinion_id,
    case_id: r.case_id,
    type: r.type,
    author_str: r.author_str,
    per_curiam: r.per_curiam,
    case_name: r.case_name,
    date_filed: r.date_filed,
    citation_count: r.citation_count,
    citations: r.citations,
    snippet: r.chunk_text?.slice(0, 300) || "",
    rank: r.distance,
  }));

  return { results, total: deduped.length };
}

// ---------------------------------------------------------------------------
// Hybrid RRF search
// ---------------------------------------------------------------------------

const RRF_K = 60; // standard RRF constant

function getBm25Ranked(q: string, topN: number): number[] {
  const ftsQuery = sanitizeFtsQuery(q);
  const rows = db.query(`
    SELECT o.id AS opinion_id
    FROM opinions_fts
    JOIN opinions o ON o.id = opinions_fts.rowid
    WHERE opinions_fts MATCH ?
    ORDER BY bm25(opinions_fts)
    LIMIT ?
  `).all(ftsQuery, topN) as { opinion_id: number }[];
  return rows.map(r => r.opinion_id);
}

function getSemanticRanked(queryEmbedding: Float32Array, topN: number): number[] {
  const rows = db.query(`
    SELECT ch.opinion_id
    FROM chunks_vec cv
    JOIN chunks ch ON ch.id = cv.chunk_id
    WHERE cv.embedding MATCH ?1
      AND cv.k = ?2
    ORDER BY cv.distance
  `).all(queryEmbedding, topN * 3) as { opinion_id: number }[];

  // Deduplicate by opinion_id
  const seen = new Set<number>();
  const ids: number[] = [];
  for (const r of rows) {
    if (!seen.has(r.opinion_id)) {
      seen.add(r.opinion_id);
      ids.push(r.opinion_id);
    }
    if (ids.length >= topN) break;
  }
  return ids;
}

function fusionRRF(lists: number[][]): number[] {
  const scores = new Map<number, number>();

  for (const list of lists) {
    for (let rank = 0; rank < list.length; rank++) {
      const id = list[rank]!;
      scores.set(id, (scores.get(id) || 0) + 1 / (RRF_K + rank + 1));
    }
  }

  return [...scores.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([id]) => id);
}

async function searchHybrid(q: string, queryEmbedding: Float32Array, limit: number, offset: number) {
  const bm25Ids = getBm25Ranked(q, 50);
  const semanticIds = getSemanticRanked(queryEmbedding, 50);
  const fused = fusionRRF([bm25Ids, semanticIds]);

  const paged = fused.slice(offset, offset + limit);

  // Fetch metadata for the paged results
  const results = paged.map(opinionId => {
    const row = db.query(`
      SELECT o.id AS opinion_id, o.case_id, o.type, o.author_str, o.per_curiam,
             c.case_name, c.date_filed, c.citation_count, c.citations
      FROM opinions o
      JOIN cases c ON c.id = o.case_id
      WHERE o.id = ?
    `).get(opinionId) as any;

    if (!row) return null;

    // Get a snippet from FTS if available, otherwise from chunks
    let snippet = "";
    const ftsQuery = sanitizeFtsQuery(q);
    const ftsSnippet = db.query(`
      SELECT snippet(opinions_fts, 0, '<mark>', '</mark>', '…', 40) AS s
      FROM opinions_fts
      WHERE opinions_fts.rowid = ? AND opinions_fts MATCH ?
    `).get(opinionId, ftsQuery) as { s: string } | null;

    if (ftsSnippet) {
      snippet = ftsSnippet.s;
    } else {
      const chunk = db.query("SELECT text FROM chunks WHERE opinion_id = ? LIMIT 1").get(opinionId) as { text: string } | null;
      snippet = chunk?.text?.slice(0, 300) || "";
    }

    return { ...row, snippet, rank: 0 };
  }).filter(Boolean);

  return { results, total: fused.length };
}

// ---------------------------------------------------------------------------
// Metadata-aware hybrid search (Iteration 4)
// ---------------------------------------------------------------------------

function getFilteredBm25Ranked(q: string, topN: number, authorPattern: string | null, opinionType: string | null, dateFrom: string | null, dateTo: string | null): number[] {
  const ftsQuery = sanitizeFtsQuery(q);
  let sql = `
    SELECT o.id AS opinion_id
    FROM opinions_fts
    JOIN opinions o ON o.id = opinions_fts.rowid
    JOIN cases c ON c.id = o.case_id
    WHERE opinions_fts MATCH ?
  `;
  const params: any[] = [ftsQuery];

  if (authorPattern) {
    sql += ` AND o.author_str LIKE ?`;
    params.push(`%${authorPattern}%`);
  }
  if (opinionType) {
    sql += ` AND o.type = ?`;
    params.push(opinionType);
  }
  if (dateFrom) {
    sql += ` AND c.date_filed >= ?`;
    params.push(dateFrom);
  }
  if (dateTo) {
    sql += ` AND c.date_filed <= ?`;
    params.push(dateTo);
  }

  sql += ` ORDER BY bm25(opinions_fts) LIMIT ?`;
  params.push(topN);

  const rows = db.prepare(sql).all(...params) as { opinion_id: number }[];
  return rows.map(r => r.opinion_id);
}

function getFilteredSemanticRanked(queryEmbedding: Float32Array, topN: number, authorPattern: string | null, opinionType: string | null, dateFrom: string | null, dateTo: string | null): number[] {
  // sqlite-vec KNN doesn't support JOINed WHERE clauses, so we fetch more and post-filter
  const rows = db.query(`
    SELECT ch.opinion_id, o.author_str, o.type, c.date_filed
    FROM chunks_vec cv
    JOIN chunks ch ON ch.id = cv.chunk_id
    JOIN opinions o ON o.id = ch.opinion_id
    JOIN cases c ON c.id = o.case_id
    WHERE cv.embedding MATCH ?1
      AND cv.k = ?2
    ORDER BY cv.distance
  `).all(queryEmbedding, topN * 5) as { opinion_id: number; author_str: string; type: string; date_filed: string }[];

  const seen = new Set<number>();
  const ids: number[] = [];
  for (const r of rows) {
    if (seen.has(r.opinion_id)) continue;
    if (authorPattern && !(r.author_str || "").toLowerCase().includes(authorPattern.toLowerCase())) continue;
    if (opinionType && r.type !== opinionType) continue;
    if (dateFrom && r.date_filed < dateFrom) continue;
    if (dateTo && r.date_filed > dateTo) continue;
    seen.add(r.opinion_id);
    ids.push(r.opinion_id);
    if (ids.length >= topN) break;
  }
  return ids;
}

async function searchHybridMeta(rawQuery: string, queryEmbedding: Float32Array, limit: number, offset: number) {
  const parsed = await parseQuery(rawQuery);

  const bm25Ids = getFilteredBm25Ranked(parsed.search_query, 50, parsed.author, parsed.opinion_type, parsed.date_from, parsed.date_to);
  const semanticIds = getFilteredSemanticRanked(queryEmbedding, 50, parsed.author, parsed.opinion_type, parsed.date_from, parsed.date_to);
  const fused = fusionRRF([bm25Ids, semanticIds]);

  const paged = fused.slice(offset, offset + limit);

  const results = paged.map(opinionId => {
    const row = db.query(`
      SELECT o.id AS opinion_id, o.case_id, o.type, o.author_str, o.per_curiam,
             c.case_name, c.date_filed, c.citation_count, c.citations
      FROM opinions o
      JOIN cases c ON c.id = o.case_id
      WHERE o.id = ?
    `).get(opinionId) as any;

    if (!row) return null;

    let snippet = "";
    const ftsQuery = sanitizeFtsQuery(parsed.search_query);
    const ftsSnippet = db.query(`
      SELECT snippet(opinions_fts, 0, '<mark>', '</mark>', '…', 40) AS s
      FROM opinions_fts
      WHERE opinions_fts.rowid = ? AND opinions_fts MATCH ?
    `).get(opinionId, ftsQuery) as { s: string } | null;

    if (ftsSnippet) {
      snippet = ftsSnippet.s;
    } else {
      const chunk = db.query("SELECT text FROM chunks WHERE opinion_id = ? LIMIT 1").get(opinionId) as { text: string } | null;
      snippet = chunk?.text?.slice(0, 300) || "";
    }

    return { ...row, snippet, rank: 0 };
  }).filter(Boolean);

  return { results, total: fused.length, parsed };
}

// ---------------------------------------------------------------------------
// Filters (shared)
// ---------------------------------------------------------------------------

function buildFilters(params: URLSearchParams) {
  const clauses: string[] = [];
  const bindings: Record<string, string> = {};

  const author = params.get("author");
  if (author) {
    clauses.push("AND o.author_str = $author");
    bindings.$author = author;
  }

  const type = params.get("type");
  if (type) {
    clauses.push("AND o.type = $type");
    bindings.$type = type;
  }

  const dateFrom = params.get("date_from");
  if (dateFrom) {
    clauses.push("AND c.date_filed >= $date_from");
    bindings.$date_from = dateFrom;
  }

  const dateTo = params.get("date_to");
  if (dateTo) {
    clauses.push("AND c.date_filed <= $date_to");
    bindings.$date_to = dateTo;
  }

  return { where: clauses.join(" "), bindings };
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

const server = serve({
  routes: {
    "/*": index,

    "/api/search": {
      GET: async (req) => {
        const url = new URL(req.url);
        const q = url.searchParams.get("q")?.trim();
        if (!q) return Response.json({ error: "Missing query parameter 'q'" }, { status: 400 });

        const strategy = url.searchParams.get("strategy") || "bm25";
        const limit = Math.min(parseInt(url.searchParams.get("limit") || "20"), 100);
        const offset = parseInt(url.searchParams.get("offset") || "0");
        const { where, bindings } = buildFilters(url.searchParams);

        if (strategy === "semantic" || strategy === "hybrid" || strategy === "hybrid_meta") {
          try {
            const queryEmbedding = await embedQuery(q);

            if (strategy === "hybrid_meta") {
              const { results, total, parsed } = await searchHybridMeta(q, queryEmbedding, limit, offset);
              return Response.json({ results, total, limit, offset, strategy, parsed });
            }

            if (strategy === "hybrid") {
              const { results, total } = await searchHybrid(q, queryEmbedding, limit, offset);
              return Response.json({ results, total, limit, offset, strategy });
            }

            const { results, total } = searchSemantic(queryEmbedding, limit, offset, where, bindings);
            return Response.json({ results, total, limit, offset, strategy });
          } catch (e) {
            return Response.json(
              { error: "Semantic/hybrid search unavailable. Is the embed server running? (bun run embed-server)" },
              { status: 503 },
            );
          }
        }

        // Default: BM25
        const { results, total } = searchBm25(q, limit, offset, where, bindings);
        return Response.json({ results, total, limit, offset, strategy: "bm25" });
      },
    },

    "/api/case/:id": {
      GET: (req) => {
        const id = parseInt(req.params.id);
        if (isNaN(id)) return Response.json({ error: "Invalid case ID" }, { status: 400 });

        const caseRow = db.query("SELECT * FROM cases WHERE id = ?").get(id);
        if (!caseRow) return Response.json({ error: "Case not found" }, { status: 404 });

        const opinions = db.query(
          "SELECT id, type, author_str, per_curiam, page_count, opinion_text FROM opinions WHERE case_id = ? ORDER BY type"
        ).all(id);

        return Response.json({ case: caseRow, opinions });
      },
    },

    "/api/authors": {
      GET: () => {
        const authors = db.query(`
          SELECT author_str, COUNT(*) AS count
          FROM opinions
          WHERE author_str IS NOT NULL AND author_str != ''
          GROUP BY author_str
          ORDER BY count DESC
        `).all();

        return Response.json({ authors });
      },
    },
  },

  development: process.env.NODE_ENV !== "production" && {
    hmr: true,
    console: true,
  },
});

console.log(`SCOTUS Search running at ${server.url}`);
