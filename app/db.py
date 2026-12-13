"""SQLite schema and a connection helper. One file, WAL mode."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  filename TEXT NOT NULL,
  sha256 TEXT NOT NULL UNIQUE,
  mime TEXT NOT NULL,
  path TEXT NOT NULL,              -- PDF used for parsing and rendering (TXT/MD are converted)
  n_pages INTEGER NOT NULL DEFAULT 0,
  pages_done INTEGER NOT NULL DEFAULT 0,
  no_text_pages INTEGER NOT NULL DEFAULT 0,
  parse_meta_json TEXT NOT NULL DEFAULT '{}',  -- cleaner params (boilerplate lines, body font size); render reuses them
  status TEXT NOT NULL,            -- queued|parsing|chunking|embedding|ready|failed
  error TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS pages(
  document_id INTEGER NOT NULL,
  page_no INTEGER NOT NULL,
  text TEXT NOT NULL,
  width REAL, height REAL,
  has_text_layer INTEGER NOT NULL,
  PRIMARY KEY(document_id, page_no)
);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id INTEGER NOT NULL,
  chunk_index INTEGER NOT NULL,
  text TEXT NOT NULL,
  page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
  char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
  section_path TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, chunk_id UNINDEXED, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS conversations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id INTEGER NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  standalone TEXT,                 -- rewritten question (user turns)
  mode TEXT,                       -- claude|offline (assistant turns)
  abstained INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS citations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  message_id INTEGER NOT NULL,
  marker_no INTEGER NOT NULL,
  chunk_id INTEGER NOT NULL,
  cited_text TEXT NOT NULL,
  start_char INTEGER NOT NULL,     -- offsets inside the chunk text
  end_char INTEGER NOT NULL,
  page_no INTEGER NOT NULL,
  verified INTEGER NOT NULL DEFAULT 1  -- cited_text == chunk.text[start:end]
);
CREATE TABLE IF NOT EXISTS retrieval_logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  message_id INTEGER,
  question TEXT NOT NULL,
  rewritten TEXT,
  candidates_json TEXT NOT NULL,
  timings_json TEXT NOT NULL,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  abstained INTEGER NOT NULL DEFAULT 0,
  model TEXT,
  mode TEXT,
  prompt_version TEXT,
  stop_reason TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def init(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    con.close()


@contextmanager
def connect(path: Path):
    """Short-lived connection: commit on success, roll back on error, always close."""
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()
