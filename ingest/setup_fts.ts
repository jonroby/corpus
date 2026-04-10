import { Database } from "bun:sqlite";

const DB_PATH = process.argv[2] || "./db/scotus.db";

console.log(`Opening database: ${DB_PATH}`);
const db = new Database(DB_PATH);

// Enable WAL mode for better concurrent read performance
db.run("PRAGMA journal_mode=WAL");
console.log("Enabled WAL mode");

// Drop and recreate FTS5 table for clean idempotent rebuild
db.run("DROP TABLE IF EXISTS opinions_fts");

db.run(`
  CREATE VIRTUAL TABLE opinions_fts USING fts5(
    opinion_text,
    content='opinions',
    content_rowid='id',
    tokenize='porter unicode61'
  )
`);
console.log("Created FTS5 virtual table");

console.log("Populating FTS index from opinions table...");
const start = performance.now();

db.run(`
  INSERT INTO opinions_fts(rowid, opinion_text)
  SELECT id, opinion_text FROM opinions WHERE opinion_text IS NOT NULL
`);

const elapsed = ((performance.now() - start) / 1000).toFixed(1);
const count = db.query("SELECT COUNT(*) as n FROM opinions WHERE opinion_text IS NOT NULL").get() as { n: number };
console.log(`Indexed ${count.n} opinions in ${elapsed}s`);

// Install triggers to keep FTS in sync with opinions table
// Drop first for idempotency
db.run("DROP TRIGGER IF EXISTS opinions_fts_insert");
db.run("DROP TRIGGER IF EXISTS opinions_fts_delete");
db.run("DROP TRIGGER IF EXISTS opinions_fts_update");

db.run(`
  CREATE TRIGGER opinions_fts_insert AFTER INSERT ON opinions BEGIN
    INSERT INTO opinions_fts(rowid, opinion_text) VALUES (new.id, new.opinion_text);
  END
`);

db.run(`
  CREATE TRIGGER opinions_fts_delete AFTER DELETE ON opinions BEGIN
    INSERT INTO opinions_fts(opinions_fts, rowid, opinion_text) VALUES('delete', old.id, old.opinion_text);
  END
`);

db.run(`
  CREATE TRIGGER opinions_fts_update AFTER UPDATE ON opinions BEGIN
    INSERT INTO opinions_fts(opinions_fts, rowid, opinion_text) VALUES('delete', old.id, old.opinion_text);
    INSERT INTO opinions_fts(rowid, opinion_text) VALUES (new.id, new.opinion_text);
  END
`);

console.log("Installed sync triggers");
console.log("FTS setup complete!");

db.close();
