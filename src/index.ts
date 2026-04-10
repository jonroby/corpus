import { Database } from "bun:sqlite";
import { serve } from "bun";
import index from "./index.html";

const DB_PATH = process.env.DB_PATH || "./db/scotus.db";
const db = new Database(DB_PATH, { readonly: true });
db.run("PRAGMA journal_mode=WAL");

const searchQuery = (where: string) => `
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

const countQuery = (where: string) => `
  SELECT COUNT(*) AS total
  FROM opinions_fts
  JOIN opinions o ON o.id = opinions_fts.rowid
  JOIN cases c ON c.id = o.case_id
  WHERE opinions_fts MATCH $query
  ${where}
`;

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

function sanitizeFtsQuery(raw: string): string {
  const tokens = raw.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return '""';
  return tokens.map(t => `"${t.replace(/"/g, '""')}"`).join(" ");
}

const server = serve({
  routes: {
    "/*": index,

    "/api/search": {
      GET: (req) => {
        const url = new URL(req.url);
        const q = url.searchParams.get("q")?.trim();
        if (!q) return Response.json({ error: "Missing query parameter 'q'" }, { status: 400 });

        const limit = Math.min(parseInt(url.searchParams.get("limit") || "20"), 100);
        const offset = parseInt(url.searchParams.get("offset") || "0");
        const { where, bindings } = buildFilters(url.searchParams);
        const ftsQuery = sanitizeFtsQuery(q);

        const allBindings = { $query: ftsQuery, $limit: limit, $offset: offset, ...bindings };

        const results = db.query(searchQuery(where)).all(allBindings);
        const countRow = db.query(countQuery(where)).get(allBindings) as { total: number };

        return Response.json({
          results,
          total: countRow.total,
          limit,
          offset,
        });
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
