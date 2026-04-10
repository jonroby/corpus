# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
# ]
# ///
"""
Extract SCOTUS cases (1954-present) from the COLD dataset and save to SQLite.

Creates two tables:
  cases    — one row per case with metadata
  opinions — one row per opinion (majority, concurrence, dissent, etc.)
             linked to cases via case_id

Filters out cert denials and other non-substantive orders by requiring
at least one opinion with 100+ characters of text.

Safe to rerun: drops and recreates tables each time.
"""

import json
import sqlite3
from datetime import date
from datasets import load_dataset

OUTPUT_DB = "scotus.db"
START_DATE = date(1954, 1, 1)
MIN_OPINION_LENGTH = 100  # chars; filters cert denials without killing short per curiams

# Opinion type code → normalized label
OPINION_TYPE_MAP = {
    "010combined": "majority",
    "015unamimous": "majority",
    "020lead": "majority",
    "025plurality": "plurality",
    "030concurrence": "concurrence",
    "035concurrenceinpart": "concurrence_in_part",
    "040dissent": "dissent",
    "050addendum": "addendum",
    "060remittitur": "remittitur",
    "070rehearing": "rehearing",
    "080onthemerits": "on_the_merits",
    "090onmotiontostrike": "on_motion_to_strike",
}


def normalize_opinion_type(raw: str) -> str:
    return OPINION_TYPE_MAP.get(raw, raw)


def is_scotus(record: dict) -> bool:
    """Is this a US Supreme Court merits decision (not a cert denial)?"""
    if record.get("court_type") != "F":
        return False
    if record.get("court_short_name") != "Supreme Court":
        return False

    opinions = record.get("opinions") or []
    return any(
        len((op.get("opinion_text") or "").strip()) >= MIN_OPINION_LENGTH
        for op in opinions
    )


def setup_database(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        DROP TABLE IF EXISTS opinions;
        DROP TABLE IF EXISTS cases;

        CREATE TABLE cases (
            id              INTEGER PRIMARY KEY,
            case_name       TEXT,
            case_name_short TEXT,
            case_name_full  TEXT,
            date_filed      TEXT,
            slug            TEXT,
            citations       TEXT,  -- JSON array of citation strings
            citation_count  INTEGER,
            judges          TEXT,
            attorneys       TEXT,
            syllabus        TEXT,
            summary         TEXT,
            disposition     TEXT,
            headmatter      TEXT,
            precedential_status TEXT,
            court_short_name TEXT,
            court_full_name  TEXT
        );

        CREATE TABLE opinions (
            id            INTEGER PRIMARY KEY,
            case_id       INTEGER NOT NULL REFERENCES cases(id),
            type_raw      TEXT,
            type          TEXT,
            author_str    TEXT,
            author_id     INTEGER,
            per_curiam    INTEGER,
            page_count    INTEGER,
            opinion_text  TEXT,
            ocr           INTEGER
        );

        CREATE INDEX idx_opinions_case_id ON opinions(case_id);
        CREATE INDEX idx_cases_date_filed ON cases(date_filed);
    """)
    conn.commit()


def insert_case(conn: sqlite3.Connection, record: dict) -> None:
    citations_json = json.dumps(record.get("citations") or [])

    conn.execute(
        """
        INSERT OR REPLACE INTO cases (
            id, case_name, case_name_short, case_name_full, date_filed, slug,
            citations, citation_count, judges, attorneys, syllabus, summary,
            disposition, headmatter, precedential_status,
            court_short_name, court_full_name
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("id"),
            record.get("case_name"),
            record.get("case_name_short"),
            record.get("case_name_full"),
            str(record.get("date_filed")) if record.get("date_filed") else None,
            record.get("slug"),
            citations_json,
            record.get("citation_count"),
            record.get("judges"),
            record.get("attorneys"),
            record.get("syllabus"),
            record.get("summary"),
            record.get("disposition"),
            record.get("headmatter"),
            record.get("precedential_status"),
            record.get("court_short_name"),
            record.get("court_full_name"),
        ),
    )

    for op in record.get("opinions") or []:
        # Skip individual opinions below the length threshold, even if
        # the case itself passed (e.g., a substantive majority plus a
        # one-line "I would deny" from another justice).
        text = (op.get("opinion_text") or "").strip()
        if len(text) < MIN_OPINION_LENGTH:
            continue

        conn.execute(
            """
            INSERT OR REPLACE INTO opinions (
                id, case_id, type_raw, type, author_str, author_id,
                per_curiam, page_count, opinion_text, ocr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                op.get("opinion_id"),
                record.get("id"),
                op.get("type"),
                normalize_opinion_type(op.get("type") or ""),
                op.get("author_str"),
                op.get("author_id"),
                1 if op.get("per_curiam") else 0,
                op.get("page_count"),
                op.get("opinion_text"),
                1 if op.get("ocr") else 0,
            ),
        )


def main() -> None:
    print(f"Opening SQLite database: {OUTPUT_DB}")
    conn = sqlite3.connect(OUTPUT_DB)
    setup_database(conn)

    print("Loading COLD dataset in streaming mode...")
    ds = load_dataset("harvard-lil/cold-cases", split="train", streaming=True)

    print(f"Filtering to SCOTUS cases from {START_DATE} onward...")
    print(f"Requiring at least one opinion with {MIN_OPINION_LENGTH}+ chars of text.\n")

    scanned = 0
    matched = 0
    opinion_count = 0

    try:
        for record in ds:
            scanned += 1

            if scanned % 50_000 == 0:
                print(
                    f"  scanned {scanned:,} | matched {matched} SCOTUS cases "
                    f"| {opinion_count} opinions"
                )

            if not is_scotus(record):
                continue

            date_filed = record.get("date_filed")
            if date_filed is None or date_filed < START_DATE:
                continue

            insert_case(conn, record)
            matched += 1
            opinion_count += len(record.get("opinions") or [])

            if matched % 100 == 0:
                conn.commit()
                print(
                    f"  [{matched}] {record.get('case_name')} "
                    f"({date_filed}) — {len(record.get('opinions') or [])} opinions"
                )

    except KeyboardInterrupt:
        print("\nInterrupted — committing what we have...")

    conn.commit()

    total_cases = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
    total_opinions = conn.execute("SELECT COUNT(*) FROM opinions").fetchone()[0]
    earliest = conn.execute("SELECT MIN(date_filed) FROM cases").fetchone()[0]
    latest = conn.execute("SELECT MAX(date_filed) FROM cases").fetchone()[0]

    print(f"\n=== Done ===")
    print(f"  Scanned: {scanned:,} records")
    print(f"  SCOTUS cases saved: {total_cases}")
    print(f"  Opinions saved: {total_opinions}")
    print(f"  Date range: {earliest} to {latest}")
    print(f"  Database: {OUTPUT_DB}")

    print("\n=== Sample of first 5 cases ===")
    for row in conn.execute(
        "SELECT id, case_name, date_filed FROM cases "
        "ORDER BY date_filed LIMIT 5"
    ):
        print(f"  {row}")

    conn.close()


if __name__ == "__main__":
    main()
