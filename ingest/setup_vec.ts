import { Database } from "bun:sqlite";
import * as sqliteVec from "sqlite-vec";

// macOS ships a SQLite build that blocks extensions; use Homebrew's instead
Database.setCustomSQLite("/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib");

const DB_PATH = process.argv[2] || "./db/scotus.db";

console.log(`Opening database: ${DB_PATH}`);
const db = new Database(DB_PATH);
sqliteVec.load(db);

db.run("PRAGMA journal_mode=WAL");

// Verify sqlite-vec is loaded
const version = db.query("SELECT vec_version() as v").get() as { v: string };
console.log(`sqlite-vec version: ${version.v}`);

// Check that chunks have embeddings
const stats = db.query(`
  SELECT COUNT(*) as total, COUNT(embedding) as embedded
  FROM chunks
`).get() as { total: number; embedded: number };

console.log(`Chunks: ${stats.total} total, ${stats.embedded} with embeddings`);

if (stats.embedded === 0) {
  console.error("No embeddings found. Run embed_chunks.py first.");
  process.exit(1);
}

// Drop and recreate vec0 virtual table
db.run("DROP TABLE IF EXISTS chunks_vec");

db.run(`
  CREATE VIRTUAL TABLE chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
  )
`);
console.log("Created vec0 virtual table");

// Populate from chunks table
console.log("Populating vector index...");
const start = performance.now();

db.run(`
  INSERT INTO chunks_vec(chunk_id, embedding)
  SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL
`);

const elapsed = ((performance.now() - start) / 1000).toFixed(1);
const count = db.query("SELECT COUNT(*) as n FROM chunks_vec").get() as { n: number };
console.log(`Indexed ${count.n} vectors in ${elapsed}s`);

console.log("Vector index setup complete!");
db.close();
