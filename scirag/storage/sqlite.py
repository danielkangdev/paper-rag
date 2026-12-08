"""SQLite store: the document registry (source of truth) plus FTS5, ACLs, users and logs.

Tables
  paper        document registry: provenance, active ``version``, lifecycle ``status``
  section      per-version section text (``get_section``)
  chunk        per-version chunks; ``chunk_fts`` (FTS5) is kept in sync by triggers
  doc_acl      (paper_id, principal) rows; principals are ``public``, ``user:<id>``, ``group:<id>``
  app_user     API users (only the SHA-256 of each API key is stored)
  group_member (group_id, user_id)
  query_log    one row per search/ask, for usage metrics and feedback linkage
  feedback     user ratings on answers
  index_log    one row per lifecycle operation (index / skip / fail / delete / reconcile)

Visibility rule, applied inside every read query (FTS5, hydration, sections, listing):
a chunk is visible iff ``chunk.version = paper.version`` and ``paper.version > 0`` and
the document has an ACL row whose principal is in the caller's principal set.
Version 0 means "no readable version" (new document still indexing, or being deleted).

One short-lived connection per call keeps it safe to use from FastAPI worker threads.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..chunk.models import Chunk, Paper, Section

_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper (
    paper_id   TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    authors    TEXT NOT NULL DEFAULT '[]',
    year       INTEGER,
    abstract   TEXT,
    source     TEXT,
    pdf_path   TEXT,
    n_chunks   INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS section (
    section_id TEXT PRIMARY KEY,
    paper_id   TEXT NOT NULL REFERENCES paper(paper_id) ON DELETE CASCADE,
    idx        INTEGER NOT NULL,
    name       TEXT NOT NULL,
    level      INTEGER NOT NULL DEFAULT 1,
    page_start INTEGER,
    text       TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_section_paper ON section(paper_id);
CREATE TABLE IF NOT EXISTS chunk (
    chunk_id    TEXT PRIMARY KEY,
    paper_id    TEXT NOT NULL REFERENCES paper(paper_id) ON DELETE CASCADE,
    section     TEXT NOT NULL,
    section_idx INTEGER NOT NULL,
    page        INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_chunk_paper ON chunk(paper_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    chunk_id UNINDEXED,
    paper_id UNINDEXED,
    title,
    text,
    tokenize = "porter unicode61 remove_diacritics 2"
);
CREATE TRIGGER IF NOT EXISTS chunk_ai AFTER INSERT ON chunk BEGIN
    INSERT INTO chunk_fts(chunk_id, paper_id, title, text)
    VALUES (new.chunk_id, new.paper_id, new.title, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunk_ad AFTER DELETE ON chunk BEGIN
    DELETE FROM chunk_fts WHERE chunk_id = old.chunk_id;
END;
CREATE TRIGGER IF NOT EXISTS chunk_au AFTER UPDATE ON chunk BEGIN
    DELETE FROM chunk_fts WHERE chunk_id = old.chunk_id;
    INSERT INTO chunk_fts(chunk_id, paper_id, title, text)
    VALUES (new.chunk_id, new.paper_id, new.title, new.text);
END;
CREATE TABLE IF NOT EXISTS doc_acl (
    paper_id  TEXT NOT NULL REFERENCES paper(paper_id) ON DELETE CASCADE,
    principal TEXT NOT NULL,
    PRIMARY KEY (paper_id, principal)
);
CREATE INDEX IF NOT EXISTS ix_acl_principal ON doc_acl(principal);
CREATE TABLE IF NOT EXISTS app_user (
    user_id      TEXT PRIMARY KEY,
    api_key_hash TEXT UNIQUE,
    is_admin     INTEGER NOT NULL DEFAULT 0,
    disabled     INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS group_member (
    group_id TEXT NOT NULL,
    user_id  TEXT NOT NULL REFERENCES app_user(user_id) ON DELETE CASCADE,
    PRIMARY KEY (group_id, user_id)
);
CREATE TABLE IF NOT EXISTS query_log (
    query_id   TEXT PRIMARY KEY,
    ts         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f', 'now')),
    user_id    TEXT,
    interface  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    query      TEXT NOT NULL,
    mode       TEXT,
    latency_ms REAL,
    n_hits     INTEGER,
    abstained  INTEGER,
    decision   TEXT,
    degraded   TEXT NOT NULL DEFAULT '[]',
    chunk_ids  TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f', 'now')),
    query_id    TEXT NOT NULL REFERENCES query_log(query_id),
    user_id     TEXT,
    interface   TEXT NOT NULL,
    rating      INTEGER NOT NULL,
    reason      TEXT,
    comment     TEXT
);
CREATE TABLE IF NOT EXISTS index_log (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%f', 'now')),
    paper_id      TEXT NOT NULL,
    op            TEXT NOT NULL,
    from_version  INTEGER,
    to_version    INTEGER,
    outcome       TEXT NOT NULL,
    duration_ms   REAL,
    n_chunks      INTEGER,
    embedded      INTEGER,
    reused        INTEGER,
    detail        TEXT
);
"""

# Columns added after the first release; ``_migrate`` adds them to old databases.
_ADDED_COLUMNS = {
    "paper": [
        ("source_url", "TEXT"),
        ("kb", "TEXT NOT NULL DEFAULT 'public'"),
        ("content_hash", "TEXT"),
        ("version", "INTEGER NOT NULL DEFAULT 1"),
        ("status", "TEXT NOT NULL DEFAULT 'ready'"),
        ("pending_version", "INTEGER"),
        ("pending_hash", "TEXT"),
        ("last_error", "TEXT"),
        ("updated_at", "TEXT"),
    ],
    "section": [("version", "INTEGER NOT NULL DEFAULT 1")],
    "chunk": [("version", "INTEGER NOT NULL DEFAULT 1"), ("text_hash", "TEXT")],
}

_CHUNK_COLS = "chunk_id, paper_id, section, section_idx, page, chunk_index, text, title, version"
_C_CHUNK_COLS = ", ".join(f"c.{x.strip()}" for x in _CHUNK_COLS.split(","))

PUBLIC = "public"

# Lifecycle states of a document's *pending* work. The readable version is
# ``paper.version`` and is independent of these: a failed update keeps serving the old one.
READY, INDEXING, FAILED, DELETING = "ready", "indexing", "failed", "deleting"


def _visible(principals: frozenset[str] | None, c: str = "c", p: str = "p") -> tuple[str, list]:
    """SQL predicate (and params) for "chunk ``c`` of document ``p`` is readable".

    ``principals=None`` means unrestricted (internal: reconcile, benchmarks). An empty
    set matches nothing, so a caller that lost its identity sees nothing (fail closed).
    """
    sql = f"{c}.version = {p}.version AND {p}.version > 0"
    if principals is None:
        return sql, []
    plist = sorted(principals)
    if not plist:
        return sql + " AND 0", []
    marks = ",".join("?" * len(plist))
    return (sql + f" AND EXISTS (SELECT 1 FROM doc_acl a WHERE a.paper_id = {p}.paper_id "
                  f"AND a.principal IN ({marks}))"), plist


def _doc_visible(principals: frozenset[str] | None, p: str = "p") -> tuple[str, list]:
    sql = f"{p}.version > 0"
    if principals is None:
        return sql, []
    plist = sorted(principals)
    if not plist:
        return sql + " AND 0", []
    marks = ",".join("?" * len(plist))
    return (sql + f" AND EXISTS (SELECT 1 FROM doc_acl a WHERE a.paper_id = {p}.paper_id "
                  f"AND a.principal IN ({marks}))"), plist


class SqliteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate(conn)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        for table, cols in _ADDED_COLUMNS.items():
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols:
                if name not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        conn.execute("CREATE INDEX IF NOT EXISTS ix_chunk_paper_version ON chunk(paper_id, version)")
        # Chunks from before vector reuse existed: compute the hash of their embed text.
        rows = conn.execute("SELECT chunk_id, title, section, text FROM chunk WHERE text_hash IS NULL").fetchall()
        if rows:
            conn.executemany("UPDATE chunk SET text_hash = ? WHERE chunk_id = ?", [
                (Chunk(chunk_id=r[0], paper_id="", section=r[2], section_idx=0, page=0, chunk_index=0,
                       text=r[3], title=r[1]).text_hash(), r[0]) for r in rows])
        # Documents from before ACLs existed were all public arXiv papers.
        conn.execute(
            "INSERT OR IGNORE INTO doc_acl(paper_id, principal) "
            "SELECT paper_id, ? FROM paper WHERE paper_id NOT IN (SELECT paper_id FROM doc_acl)",
            (PUBLIC,),
        )

    # ---- lifecycle writes ---------------------------------------------------
    def begin_version(self, paper: Paper, version: int, content_hash: str | None,
                      sections: list[Section], chunks: list[Chunk],
                      acl: Iterable[str] | None = None) -> None:
        """Stage ``version`` of a document: rows are written but not yet readable.

        Idempotent: leftover rows of the same version (from a crashed attempt) are replaced.
        A new document gets ``version = 0`` (unreadable) until ``activate``.
        """
        with self.connect() as conn:
            conn.execute("DELETE FROM chunk WHERE paper_id = ? AND version = ?", (paper.paper_id, version))
            conn.execute("DELETE FROM section WHERE paper_id = ? AND version = ?", (paper.paper_id, version))
            conn.execute(
                "INSERT INTO paper(paper_id, title, authors, year, abstract, source, pdf_path, "
                "source_url, kb, version, status, pending_version, pending_hash, last_error, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,0,?,?,?,NULL,datetime('now')) "
                "ON CONFLICT(paper_id) DO UPDATE SET title=excluded.title, authors=excluded.authors, "
                "year=excluded.year, abstract=excluded.abstract, source=excluded.source, "
                "pdf_path=excluded.pdf_path, source_url=excluded.source_url, kb=excluded.kb, "
                "status=excluded.status, pending_version=excluded.pending_version, "
                "pending_hash=excluded.pending_hash, last_error=NULL, updated_at=excluded.updated_at",
                (paper.paper_id, paper.title, json.dumps(paper.authors), paper.year, paper.abstract,
                 paper.source, paper.pdf_path, paper.source_url, paper.kb, INDEXING, version,
                 content_hash),
            )
            if acl is not None:
                conn.execute("DELETE FROM doc_acl WHERE paper_id = ?", (paper.paper_id,))
                conn.executemany("INSERT OR IGNORE INTO doc_acl(paper_id, principal) VALUES (?,?)",
                                 [(paper.paper_id, pr) for pr in sorted(set(acl))])
            conn.executemany(
                "INSERT INTO section(section_id, paper_id, idx, name, level, page_start, text, version) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [(s.section_id, s.paper_id, s.idx, s.name, s.level, s.page_start, s.text, version)
                 for s in sections],
            )
            conn.executemany(
                f"INSERT INTO chunk({_CHUNK_COLS}, text_hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(c.chunk_id, c.paper_id, c.section, c.section_idx, c.page, c.chunk_index, c.text,
                  c.title, version, c.text_hash()) for c in chunks],
            )

    def activate(self, paper_id: str, version: int) -> int:
        """Atomically make ``version`` the readable one and drop every other version's rows.

        Returns the previous readable version (0 if none).
        """
        with self.connect() as conn:
            row = conn.execute("SELECT version, pending_hash FROM paper WHERE paper_id = ?",
                               (paper_id,)).fetchone()
            if row is None:
                raise KeyError(paper_id)
            n = conn.execute("SELECT COUNT(*) FROM chunk WHERE paper_id = ? AND version = ?",
                             (paper_id, version)).fetchone()[0]
            conn.execute(
                "UPDATE paper SET version = ?, content_hash = COALESCE(pending_hash, content_hash), "
                "pending_version = NULL, pending_hash = NULL, status = ?, last_error = NULL, "
                "n_chunks = ?, updated_at = datetime('now') WHERE paper_id = ?",
                (version, READY, n, paper_id),
            )
            conn.execute("DELETE FROM chunk WHERE paper_id = ? AND version != ?", (paper_id, version))
            conn.execute("DELETE FROM section WHERE paper_id = ? AND version != ?", (paper_id, version))
            return int(row["version"])

    def mark_failed(self, paper_id: str, error: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE paper SET status = ?, last_error = ?, updated_at = datetime('now') "
                         "WHERE paper_id = ?", (FAILED, error[:500], paper_id))

    def mark_deleting(self, paper_id: str) -> bool:
        """Tombstone: the document becomes unreadable at once (version 0)."""
        with self.connect() as conn:
            cur = conn.execute("UPDATE paper SET version = 0, status = ?, updated_at = datetime('now') "
                               "WHERE paper_id = ?", (DELETING, paper_id))
            return cur.rowcount > 0

    def purge(self, paper_id: str) -> bool:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunk WHERE paper_id = ?", (paper_id,))
            conn.execute("DELETE FROM section WHERE paper_id = ?", (paper_id,))
            cur = conn.execute("DELETE FROM paper WHERE paper_id = ?", (paper_id,))
            return cur.rowcount > 0

    def set_content_hash(self, paper_id: str, content_hash: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE paper SET content_hash = ? WHERE paper_id = ?", (content_hash, paper_id))

    # ---- registry reads (unrestricted: management and lifecycle code only) --
    def get_doc(self, paper_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM paper WHERE paper_id = ?", (paper_id,)).fetchone()
            if row is None:
                return None
            d = _paper_row(row)
            d["acl"] = [r[0] for r in conn.execute(
                "SELECT principal FROM doc_acl WHERE paper_id = ? ORDER BY principal", (paper_id,))]
        return d

    def all_docs(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM paper ORDER BY paper_id").fetchall()
            acl: dict[str, list[str]] = {}
            for r in conn.execute("SELECT paper_id, principal FROM doc_acl ORDER BY principal"):
                acl.setdefault(r[0], []).append(r[1])
        out = []
        for r in rows:
            d = _paper_row(r)
            d["acl"] = acl.get(d["paper_id"], [])
            out.append(d)
        return out

    def chunks_for_version(self, paper_id: str, version: int) -> list[Chunk]:
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT {_CHUNK_COLS} FROM chunk WHERE paper_id = ? AND version = ? ORDER BY chunk_index",
                (paper_id, version),
            ).fetchall()
        return [Chunk(**dict(r)) for r in rows]

    def text_hash_index(self, paper_id: str, version: int) -> dict[str, str]:
        """text_hash -> chunk_id for one version (lets an update reuse unchanged vectors)."""
        with self.connect() as conn:
            rows = conn.execute("SELECT text_hash, chunk_id FROM chunk WHERE paper_id = ? AND version = ? "
                                "AND text_hash IS NOT NULL", (paper_id, version)).fetchall()
        return {r[0]: r[1] for r in rows}

    def active_index(self) -> dict[str, tuple[str, int]]:
        """chunk_id -> (paper_id, version) for every readable chunk (reconcile)."""
        with self.connect() as conn:
            rows = conn.execute("SELECT c.chunk_id, c.paper_id, c.version FROM chunk c "
                                "JOIN paper p ON p.paper_id = c.paper_id "
                                "WHERE c.version = p.version AND p.version > 0").fetchall()
        return {r[0]: (r[1], r[2]) for r in rows}

    def pending_chunk_ids(self) -> set[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT c.chunk_id FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                                "WHERE c.version = p.pending_version").fetchall()
        return {r[0] for r in rows}

    # ---- caller-scoped reads ------------------------------------------------
    def list_docs(self, principals: frozenset[str] | None) -> list[dict]:
        where, params = _doc_visible(principals)
        with self.connect() as conn:
            rows = conn.execute(f"SELECT * FROM paper p WHERE {where} ORDER BY p.paper_id", params).fetchall()
        return [_paper_row(r) for r in rows]

    def visible_doc(self, paper_id: str, principals: frozenset[str] | None) -> dict | None:
        where, params = _doc_visible(principals)
        with self.connect() as conn:
            row = conn.execute(f"SELECT * FROM paper p WHERE p.paper_id = ? AND {where}",
                               [paper_id, *params]).fetchone()
        return _paper_row(row) if row else None

    def list_sections(self, paper_id: str) -> list[dict]:
        """Sections of the readable version (caller must have checked ``visible_doc``)."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT s.section_id, s.idx, s.name, s.level, s.page_start FROM section s "
                "JOIN paper p ON p.paper_id = s.paper_id AND s.version = p.version "
                "WHERE s.paper_id = ? ORDER BY s.idx",
                (paper_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_section(self, paper_id: str, name_or_idx: str | int) -> dict | None:
        base = ("SELECT s.* FROM section s JOIN paper p ON p.paper_id = s.paper_id AND s.version = p.version "
                "WHERE s.paper_id = ? AND ")
        with self.connect() as conn:
            if isinstance(name_or_idx, int) or str(name_or_idx).isdigit():
                row = conn.execute(base + "s.idx = ?", (paper_id, int(name_or_idx))).fetchone()
            else:
                row = conn.execute(base + "lower(s.name) = lower(?) ORDER BY s.idx",
                                   (paper_id, name_or_idx)).fetchone()
                if row is None:
                    row = conn.execute(base + "lower(s.name) LIKE lower(?) ORDER BY s.idx",
                                       (paper_id, f"%{name_or_idx}%")).fetchone()
        return dict(row) if row else None

    def get_chunks(self, chunk_ids: list[str], principals: frozenset[str] | None) -> dict[str, dict]:
        """Readable chunks among ``chunk_ids`` (stale, unauthorized or unknown ids are dropped).

        Returns chunk fields plus ``source_url`` keyed by chunk id.
        """
        if not chunk_ids:
            return {}
        where, params = _visible(principals)
        marks = ",".join("?" * len(chunk_ids))
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT {_C_CHUNK_COLS}, p.source_url FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                f"WHERE c.chunk_id IN ({marks}) AND {where}",
                [*chunk_ids, *params],
            ).fetchall()
        return {r["chunk_id"]: dict(r) for r in rows}

    def all_chunks(self) -> list[Chunk]:
        """Every readable chunk (eval tooling; unrestricted)."""
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT {_C_CHUNK_COLS} FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                "WHERE c.version = p.version AND p.version > 0 ORDER BY c.paper_id, c.chunk_index"
            ).fetchall()
        return [Chunk(**dict(r)) for r in rows]

    def chunks_for_paper(self, paper_id: str) -> list[Chunk]:
        return [c for c in self.all_chunks() if c.paper_id == paper_id]

    def counts(self) -> dict[str, int]:
        with self.connect() as conn:
            out = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                   for t in ("paper", "section", "chunk", "chunk_fts")}
            for status, n in conn.execute("SELECT status, COUNT(*) FROM paper GROUP BY status"):
                out[f"docs_{status}"] = n
        return out

    def fts_match(self, match_query: str, top_k: int,
                  principals: frozenset[str] | None = frozenset({PUBLIC})) -> list[tuple[str, float]]:
        """Run a raw FTS5 MATCH restricted to readable chunks. Raises sqlite3.OperationalError on bad syntax."""
        where, params = _visible(principals)
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT chunk_fts.chunk_id, -bm25(chunk_fts, 0.0, 0.0, 0.5, 1.0) AS score FROM chunk_fts "
                "JOIN chunk c ON c.chunk_id = chunk_fts.chunk_id JOIN paper p ON p.paper_id = c.paper_id "
                f"WHERE chunk_fts MATCH ? AND {where} "
                "ORDER BY bm25(chunk_fts, 0.0, 0.0, 0.5, 1.0) LIMIT ?",
                [match_query, *params, top_k],
            ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    # ---- ACL ----------------------------------------------------------------
    def get_acl(self, paper_id: str) -> list[str]:
        with self.connect() as conn:
            return [r[0] for r in conn.execute(
                "SELECT principal FROM doc_acl WHERE paper_id = ? ORDER BY principal", (paper_id,))]

    def acl_map(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        with self.connect() as conn:
            for r in conn.execute("SELECT paper_id, principal FROM doc_acl ORDER BY principal"):
                out.setdefault(r[0], []).append(r[1])
        return out

    def grant(self, paper_id: str, principal: str) -> None:
        with self.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO doc_acl(paper_id, principal) VALUES (?,?)", (paper_id, principal))

    def revoke(self, paper_id: str, principal: str) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM doc_acl WHERE paper_id = ? AND principal = ?",
                                (paper_id, principal)).rowcount > 0

    # ---- users / groups -----------------------------------------------------
    def upsert_user(self, user_id: str, api_key_hash: str, is_admin: bool = False) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO app_user(user_id, api_key_hash, is_admin) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET api_key_hash=excluded.api_key_hash, "
                "is_admin=excluded.is_admin, disabled=0",
                (user_id, api_key_hash, int(is_admin)),
            )

    def set_user_disabled(self, user_id: str, disabled: bool) -> bool:
        with self.connect() as conn:
            return conn.execute("UPDATE app_user SET disabled = ? WHERE user_id = ?",
                                (int(disabled), user_id)).rowcount > 0

    def user_by_key_hash(self, api_key_hash: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM app_user WHERE api_key_hash = ? AND disabled = 0",
                               (api_key_hash,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["groups"] = [r[0] for r in conn.execute(
                "SELECT group_id FROM group_member WHERE user_id = ? ORDER BY group_id", (d["user_id"],))]
        return d

    def get_user(self, user_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT user_id, is_admin, disabled, created_at FROM app_user WHERE user_id = ?",
                               (user_id,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["groups"] = [r[0] for r in conn.execute(
                "SELECT group_id FROM group_member WHERE user_id = ? ORDER BY group_id", (user_id,))]
        return d

    def list_users(self) -> list[dict]:
        with self.connect() as conn:
            ids = [r[0] for r in conn.execute("SELECT user_id FROM app_user ORDER BY user_id")]
        return [u for u in (self.get_user(i) for i in ids) if u]

    def add_member(self, group_id: str, user_id: str) -> None:
        with self.connect() as conn:
            conn.execute("INSERT OR IGNORE INTO group_member(group_id, user_id) VALUES (?,?)", (group_id, user_id))

    def remove_member(self, group_id: str, user_id: str) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM group_member WHERE group_id = ? AND user_id = ?",
                                (group_id, user_id)).rowcount > 0

    # ---- logs -----------------------------------------------------------------
    def log_query(self, *, user_id: str | None, interface: str, kind: str, query: str,
                  mode: str | None, latency_ms: float | None, n_hits: int, abstained: bool | None,
                  decision: str | None, degraded: list[str], chunk_ids: list[str]) -> str:
        qid = uuid.uuid4().hex[:16]
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO query_log(query_id, user_id, interface, kind, query, mode, latency_ms, n_hits, "
                "abstained, decision, degraded, chunk_ids) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (qid, user_id, interface, kind, query, mode, latency_ms, n_hits,
                 None if abstained is None else int(abstained), decision, json.dumps(degraded),
                 json.dumps(chunk_ids)),
            )
        return qid

    def get_query(self, query_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM query_log WHERE query_id = ?", (query_id,)).fetchone()
        return _json_cols(dict(row)) if row else None

    def add_feedback(self, *, query_id: str, user_id: str | None, interface: str, rating: int,
                     reason: str | None, comment: str | None) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO feedback(query_id, user_id, interface, rating, reason, comment) VALUES (?,?,?,?,?,?)",
                (query_id, user_id, interface, rating, reason, comment),
            )
            return int(cur.lastrowid)

    def feedback_rows(self, *, negative_only: bool = False) -> list[dict]:
        sql = ("SELECT f.*, q.query, q.kind, q.decision, q.abstained, q.chunk_ids FROM feedback f "
               "JOIN query_log q ON q.query_id = f.query_id")
        if negative_only:
            sql += " WHERE f.rating < 0"
        with self.connect() as conn:
            rows = conn.execute(sql + " ORDER BY f.feedback_id").fetchall()
        return [_json_cols(dict(r)) for r in rows]

    def query_rows(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM query_log ORDER BY ts").fetchall()
        return [_json_cols(dict(r)) for r in rows]

    def log_index(self, *, paper_id: str, op: str, outcome: str, from_version: int | None = None,
                  to_version: int | None = None, duration_ms: float | None = None,
                  n_chunks: int | None = None, embedded: int | None = None, reused: int | None = None,
                  detail: str | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO index_log(paper_id, op, from_version, to_version, outcome, duration_ms, n_chunks, "
                "embedded, reused, detail) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (paper_id, op, from_version, to_version, outcome, duration_ms, n_chunks, embedded, reused,
                 detail[:500] if detail else None),
            )

    def index_rows(self, paper_id: str | None = None) -> list[dict]:
        with self.connect() as conn:
            if paper_id:
                rows = conn.execute("SELECT * FROM index_log WHERE paper_id = ? ORDER BY event_id",
                                    (paper_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM index_log ORDER BY event_id").fetchall()
        return [dict(r) for r in rows]


def _paper_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["authors"] = json.loads(d.get("authors") or "[]")
    return d


def _json_cols(d: dict) -> dict:
    for k in ("degraded", "chunk_ids"):
        if isinstance(d.get(k), str):
            d[k] = json.loads(d[k])
    return d
