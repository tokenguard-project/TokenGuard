"""Session-serialised receipt log for the RQ4 online hooks (C31 / AD05-07).

The online adapters run as short-lived CLI/bridge processes that all act on
the same logical session.  This module gives them one durable, per-session
single-writer cell without ever re-running a historical policy or importing
an old JSONL stream.

Scope
-----
:class:`SessionKey` is immutable and carries the full scope tuple, in the
agreed order -- host, run, session, actor, generation -- plus ``arm`` and the
two separately versioned identities: ``revision`` (policy revision) and
``version`` (build number).  The SQLite key is the SHA-256 of the canonical
JSON array of those fields; the original columns are stored alongside it so
two cells stay comparable and debuggable.

Storage
-------
``ReceiptStore(root)`` owns an independent run directory and a SQLite file
inside it with three tables:

* ``sessions`` -- one row per scope: transport ``epoch``, ``last_seq``,
  ``owner`` (the process token that holds the single-writer lease),
  ``status`` (``live``/``aborted``) and the digest-chain ``fingerprint``;
* ``events`` -- one row per committed event, unique on ``event_id`` and on
  ``seq`` within the scope, carrying only the controlled decision, its
  hashes, and source references (never a raw user/tool payload);
* ``acks`` -- delivery acknowledgements, unique on ``delivery_id`` +
  ``stage`` and merged independently per delivery, so credential stages may
  arrive out of order.

``transact`` holds ``BEGIN IMMEDIATE`` for the whole check/apply/write cycle:
it reads the latest sequence under the lock and calls ``apply(seq + 1)``
exactly once.  A replay of the same ``event_id`` with the same digest
returns the original receipt without re-prompting and without advancing any
counter.  A different digest, a stale transport epoch, a receipt whose
sequence is out of order, or an apply that reports an illegal state raises
:class:`StateConflict`; the transaction is rolled back, touched in-memory
receipts are discarded and marked invalid, and no partial row survives.

``recover`` validates the schema version, the continuous sequence prefix,
the digest chain and the existing owner, then returns ``last_seq``.  A CLI
or bridge that restarts inside the same runner reconnects to the hot
in-process instance (same owner token and receipt cache) and never replays
history.  If the owner token is gone, recovery only proceeds when a trusted
caller supplies the complete, same-order in-memory checkpoint and the tail
facts verify; otherwise the cell is marked ``aborted`` and never resumed
with an empty graph.  Torn legacy streams and unknown old policies are
ignored outright -- they are never recomputed or imported.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

SCHEMA_VERSION = 2
DB_FILENAME = "receipts.sqlite3"

_BUSY_TIMEOUT_SECONDS = 5.0
_EMPTY_FINGERPRINT = hashlib.sha256(b"").hexdigest()

_STATUS_LIVE = "live"
_STATUS_ABORTED = "aborted"

_TABLES = frozenset({"sessions", "events", "acks"})

_SCHEMA_SQL = (
    """
    CREATE TABLE sessions (
        key TEXT PRIMARY KEY,
        host TEXT NOT NULL,
        run_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        actor TEXT NOT NULL,
        generation INTEGER NOT NULL,
        arm TEXT NOT NULL,
        revision TEXT NOT NULL,
        version TEXT NOT NULL,
        epoch INTEGER NOT NULL CHECK (epoch >= 0),
        last_seq INTEGER NOT NULL CHECK (last_seq >= 0),
        owner TEXT NOT NULL,
        status TEXT NOT NULL,
        fingerprint TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE events (
        key TEXT NOT NULL REFERENCES sessions(key),
        event_id TEXT NOT NULL,
        seq INTEGER NOT NULL CHECK (seq >= 1),
        digest TEXT NOT NULL,
        phase TEXT,
        attempt_id TEXT,
        decision_digest TEXT NOT NULL,
        delivery_id TEXT,
        delivery_ids_json TEXT NOT NULL DEFAULT '[]',
        written_delivery_ids_json TEXT,
        delivery_texts_json TEXT NOT NULL DEFAULT '[]',
        evidence_ref TEXT,
        decision TEXT NOT NULL,
        PRIMARY KEY (key, seq),
        UNIQUE (key, event_id)
    )
    """,
    """
    CREATE TABLE acks (
        key TEXT NOT NULL REFERENCES sessions(key),
        delivery_id TEXT NOT NULL,
        stage TEXT NOT NULL,
        evidence_id TEXT NOT NULL,
        PRIMARY KEY (key, delivery_id, stage)
    )
    """,
)

_SESSION_COLUMNS = (
    "key, host, run_id, session_id, actor, generation, arm, revision, "
    "version, epoch, last_seq, owner, status, fingerprint"
)
_EVENT_COLUMNS = (
    "event_id, seq, digest, decision, delivery_id, "
    "delivery_ids_json, decision_digest, "
    "written_delivery_ids_json, delivery_texts_json"
)

# Columns added after the original events table shipped.  An existing schema
# is migrated in place with ``ALTER TABLE`` rather than rebuilt, preserving
# every committed row and the single-writer fingerprint chain.
_EVENT_MIGRATION_COLUMNS = (
    ("written_delivery_ids_json", "TEXT"),
    ("delivery_texts_json", "TEXT NOT NULL DEFAULT '[]'"),
)


class StateConflict(RuntimeError):
    """A receipt-log operation lost its single-writer/ordering guarantee.

    ``reason`` is a stable machine-readable code; the message is ``reason``
    plus optional human detail.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        message = reason if not detail else f"{reason}: {detail}"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class SessionKey:
    """Immutable full scope of one session cell."""

    host: str
    run_id: str
    session_id: str
    actor: str
    generation: int
    arm: str
    revision: str
    version: str

    def __post_init__(self) -> None:
        for name in (
            "host",
            "run_id",
            "session_id",
            "actor",
            "arm",
            "revision",
            "version",
        ):
            _validate_text(getattr(self, name), f"SessionKey.{name}")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("SessionKey.generation must be an int >= 0")

    @property
    def fields(self) -> tuple[object, ...]:
        return (
            self.host,
            self.run_id,
            self.session_id,
            self.actor,
            self.generation,
            self.arm,
            self.revision,
            self.version,
        )

    @property
    def digest(self) -> str:
        canonical = json.dumps(
            list(self.fields), ensure_ascii=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Receipt:
    """One committed decision; the body only ever lives in memory/DB rows."""

    seq: int
    body: dict[str, object]
    delivery_ids: tuple[str, ...] = ()
    valid: bool = True
    written_delivery_ids: tuple[str, ...] | None = None
    delivery_texts: (
        Mapping[str, str]
        | tuple[tuple[str, str], ...]
        | list[tuple[str, str]]
        | None
    ) = None


# In-process state shared by every store bound to the same run directory:
# the single-writer token (a "hot instance" survives CLI/bridge restarts in
# this runner) and the exact receipt objects returned for replayed events.
_LOCK = threading.Lock()
_OWNERS: dict[str, str] = {}
_RECEIPTS: dict[tuple[str, str, str], Receipt] = {}
_INVALIDATED: set[tuple[str, str, str]] = set()


def _validate_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL")
    return value


def _validate_epoch(epoch: object) -> int:
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be an int >= 0")
    return epoch


def _require_key(key: object) -> SessionKey:
    if not isinstance(key, SessionKey):
        raise ValueError("key must be a SessionKey")
    return key


def _canonical_decision(body: Mapping[str, object]) -> str:
    try:
        return json.dumps(
            dict(body),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise StateConflict(
            "illegal_state", f"receipt body is not canonical JSON: {exc}"
        ) from exc


def _optional_text(body: Mapping[str, object], name: str) -> str | None:
    value = body.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise StateConflict(
            "illegal_state", f"decision field {name!r} must be a non-empty string"
        )
    return value


def _fold_legacy(
    fingerprint: str,
    seq: int,
    event_id: str,
    digest: str,
    delivery_ids_json: str,
) -> str:
    """The original pre-migration fold, used only to validate legacy rows."""

    payload = "\x1f".join((fingerprint, str(seq), event_id, digest, delivery_ids_json))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fold(
    fingerprint: str,
    seq: int,
    event_id: str,
    digest: str,
    delivery_ids_json: str,
    written_delivery_ids_json: str | None,
    delivery_texts_json: str | None,
) -> str:
    payload = "\x1f".join(
        (
            fingerprint,
            str(seq),
            event_id,
            digest,
            delivery_ids_json,
            "null"
            if written_delivery_ids_json is None
            else written_delivery_ids_json,
            "null" if delivery_texts_json is None else delivery_texts_json,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _decode_delivery_ids(
    delivery_id: object, delivery_ids_json: object, event_id: str
) -> tuple[str, ...]:
    if not isinstance(delivery_ids_json, str):
        raise StateConflict(
            "corrupt_tail", f"persisted delivery_ids for {event_id!r} is not text"
        )
    try:
        decoded = json.loads(delivery_ids_json)
    except (TypeError, ValueError) as exc:
        raise StateConflict(
            "corrupt_tail", f"persisted delivery_ids for {event_id!r} is not JSON"
        ) from exc
    if not isinstance(decoded, list) or not all(
        isinstance(item, str) and item.strip() and "\x00" not in item
        for item in decoded
    ):
        raise StateConflict(
            "corrupt_tail", f"persisted delivery_ids for {event_id!r} is invalid"
        )
    first = decoded[0] if decoded else None
    if first != delivery_id:
        raise StateConflict(
            "corrupt_tail",
            f"persisted delivery_id mismatch for {event_id!r}",
        )
    return tuple(decoded)


def _valid_written_delivery_ids(value: object) -> bool:
    return value is None or (
        isinstance(value, tuple)
        and all(isinstance(item, str) and item for item in value)
    )


def _valid_delivery_texts(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str)
            and key.strip()
            and "\x00" not in key
            and isinstance(text, str)
            for key, text in value.items()
        )
    if isinstance(value, (tuple, list)):
        for item in value:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                return False
            delivery_id, text = item
            if (
                not isinstance(delivery_id, str)
                or not delivery_id.strip()
                or "\x00" in delivery_id
                or not isinstance(text, str)
            ):
                return False
        return True
    return False


def _decode_written_delivery_ids(
    value: object, event_id: str
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise StateConflict(
            "corrupt_tail",
            f"persisted written_delivery_ids for {event_id!r} is not text",
        )
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise StateConflict(
            "corrupt_tail",
            f"persisted written_delivery_ids for {event_id!r} is not JSON",
        ) from exc
    if decoded is None:
        return None
    if not isinstance(decoded, list) or not all(
        isinstance(item, str) and item.strip() and "\x00" not in item
        for item in decoded
    ):
        raise StateConflict(
            "corrupt_tail",
            f"persisted written_delivery_ids for {event_id!r} is invalid",
        )
    return tuple(decoded)


def _decode_delivery_texts(
    value: object, event_id: str
) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, str):
        raise StateConflict(
            "corrupt_tail",
            f"persisted delivery_texts for {event_id!r} is not text",
        )
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise StateConflict(
            "corrupt_tail",
            f"persisted delivery_texts for {event_id!r} is not JSON",
        ) from exc
    if not isinstance(decoded, list):
        raise StateConflict(
            "corrupt_tail",
            f"persisted delivery_texts for {event_id!r} is not a list",
        )
    pairs: list[tuple[str, str]] = []
    for item in decoded:
        if not isinstance(item, list) or len(item) != 2:
            raise StateConflict(
                "corrupt_tail",
                f"persisted delivery_texts for {event_id!r} is invalid",
            )
        delivery_id, text = item
        if (
            not isinstance(delivery_id, str)
            or not delivery_id.strip()
            or "\x00" in delivery_id
            or not isinstance(text, str)
        ):
            raise StateConflict(
                "corrupt_tail",
                f"persisted delivery_texts for {event_id!r} is invalid",
            )
        pairs.append((delivery_id, text))
    return tuple(pairs)


def _encode_written_delivery_ids(value: object) -> str | None:
    if value is None:
        return None
    return json.dumps(
        list(value),  # type: ignore[arg-type]
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _encode_delivery_texts(value: object) -> str:
    if value is None:
        pairs: list[list[str]] = []
    elif isinstance(value, Mapping):
        pairs = [[key, text] for key, text in value.items()]
    else:
        pairs = [
            [item[0], item[1]]
            for item in value  # type: ignore[union-attr]
        ]
    return json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))


def _ack_triple(item: object) -> tuple[str, str, str]:
    """Normalise one ``(delivery_id, stage, evidence_id)`` confirmation."""
    if not isinstance(item, (tuple, list)) or len(item) != 3:
        raise StateConflict(
            "illegal_state",
            "acknowledgment must be a (delivery_id, stage, evidence_id) triple",
        )
    delivery_id, stage, evidence_id = item
    try:
        _validate_text(delivery_id, "delivery_id")
        _validate_text(stage, "stage")
        _validate_text(evidence_id, "evidence_id")
    except ValueError as exc:
        raise StateConflict("illegal_state", str(exc)) from exc
    return delivery_id, stage, evidence_id


def _record_ack(
    connection: sqlite3.Connection,
    cell: str,
    delivery_id: str,
    stage: str,
    evidence_id: str,
) -> None:
    """Merge one stage into ``acks`` on an already-open write transaction.

    The caller owns the transaction, the owner/epoch/status check and the
    commit, so the same query/write logic can back both the standalone
    :meth:`ReceiptStore.ack` and the atomic ``transact`` path.
    """
    existing = connection.execute(
        "SELECT evidence_id FROM acks "
        "WHERE key = ? AND delivery_id = ? AND stage = ?",
        (cell, delivery_id, stage),
    ).fetchone()
    if existing is not None:
        if existing[0] != evidence_id:
            raise StateConflict(
                "ack_conflict",
                f"delivery {delivery_id!r} stage {stage!r} already acked",
            )
        return
    connection.execute(
        "INSERT INTO acks (key, delivery_id, stage, evidence_id) VALUES (?, ?, ?, ?)",
        (cell, delivery_id, stage, evidence_id),
    )


def _cache_get(root_key: str, cell: str, event_id: str) -> Receipt | None:
    with _LOCK:
        return _RECEIPTS.get((root_key, cell, event_id))


def _cache_put(root_key: str, cell: str, event_id: str, receipt: Receipt) -> None:
    with _LOCK:
        _RECEIPTS[(root_key, cell, event_id)] = receipt


def _cache_drop(root_key: str, cell: str, event_id: str) -> None:
    with _LOCK:
        _RECEIPTS.pop((root_key, cell, event_id), None)


def _mark_invalid(root_key: str, cell: str, event_id: str) -> None:
    with _LOCK:
        _INVALIDATED.add((root_key, cell, event_id))


def _clear_invalid(root_key: str, cell: str, event_id: str) -> None:
    with _LOCK:
        _INVALIDATED.discard((root_key, cell, event_id))


def _rollback(connection: sqlite3.Connection) -> None:
    try:
        connection.execute("ROLLBACK")
    except sqlite3.Error:
        pass


def _verify_rows(
    rows: list[tuple], last_seq: int, stored_fingerprint: str
) -> str | None:
    """Return a conflict reason, or ``None`` when the chain is intact."""
    if len(rows) != last_seq:
        return "corrupt_tail"
    fingerprint = _EMPTY_FINGERPRINT
    expected_seq = 1
    for (
        event_id,
        seq,
        digest,
        decision,
        delivery_id,
        delivery_ids_json,
        decision_digest,
        written_delivery_ids_json,
        delivery_texts_json,
    ) in rows:
        if seq != expected_seq:
            return "corrupt_tail"
        expected_seq += 1
        try:
            body = json.loads(decision)
        except (TypeError, ValueError):
            return "corrupt_tail"
        if not isinstance(body, dict):
            return "corrupt_tail"
        try:
            _decode_delivery_ids(delivery_id, delivery_ids_json, event_id)
            _decode_written_delivery_ids(written_delivery_ids_json, event_id)
            _decode_delivery_texts(delivery_texts_json, event_id)
        except StateConflict as exc:
            return exc.reason
        if hashlib.sha256(decision.encode("utf-8")).hexdigest() != decision_digest:
            return "fingerprint_mismatch"
        fingerprint = _fold(
            fingerprint,
            seq,
            event_id,
            digest,
            delivery_ids_json,
            written_delivery_ids_json,
            delivery_texts_json,
        )
    if fingerprint != stored_fingerprint:
        return "fingerprint_mismatch"
    return None


def _receipt_from_row(row: tuple) -> Receipt:
    (
        event_id,
        seq,
        digest,
        decision,
        delivery_id,
        delivery_ids_json,
        _,
        written_delivery_ids_json,
        delivery_texts_json,
    ) = row
    try:
        body = json.loads(decision)
    except (TypeError, ValueError) as exc:
        raise StateConflict(
            "corrupt_tail", f"persisted decision for {event_id!r} is not JSON"
        ) from exc
    if not isinstance(body, dict):
        raise StateConflict(
            "corrupt_tail", f"persisted decision for {event_id!r} is not an object"
        )
    delivery_ids = _decode_delivery_ids(delivery_id, delivery_ids_json, event_id)
    written_delivery_ids = _decode_written_delivery_ids(
        written_delivery_ids_json, event_id
    )
    delivery_texts = _decode_delivery_texts(delivery_texts_json, event_id)
    return Receipt(
        seq=int(seq),
        body=body,
        delivery_ids=delivery_ids,
        valid=True,
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def _checkpoint_matches(rows: list[tuple], checkpoint: object) -> bool:
    """A checkpoint is trusted only if complete, ordered and matching rows."""
    if not isinstance(checkpoint, Mapping):
        return False
    by_event: dict[str, Receipt] = {}
    for event_id, receipt in checkpoint.items():
        if not isinstance(event_id, str) or not isinstance(receipt, Receipt):
            return False
        by_event[event_id] = receipt
    if set(by_event) != {row[0] for row in rows}:
        return False
    for (
        event_id,
        seq,
        _,
        decision,
        delivery_id,
        delivery_ids_json,
        _,
        written_delivery_ids_json,
        delivery_texts_json,
    ) in rows:
        receipt = by_event[event_id]
        if not receipt.valid or receipt.seq != seq:
            return False
        if not isinstance(receipt.body, Mapping):
            return False
        if not isinstance(receipt.delivery_ids, tuple) or not all(
            isinstance(item, str) and item for item in receipt.delivery_ids
        ):
            return False
        if not _valid_written_delivery_ids(receipt.written_delivery_ids):
            return False
        if not _valid_delivery_texts(receipt.delivery_texts):
            return False
        try:
            canonical = _canonical_decision(receipt.body)
            persisted_delivery_ids = _decode_delivery_ids(
                delivery_id, delivery_ids_json, event_id
            )
            persisted_written_ids = _decode_written_delivery_ids(
                written_delivery_ids_json, event_id
            )
            persisted_texts = _decode_delivery_texts(
                delivery_texts_json, event_id
            )
        except StateConflict:
            return False
        if canonical != decision:
            return False
        if receipt.delivery_ids != persisted_delivery_ids:
            return False
        if receipt.written_delivery_ids != persisted_written_ids:
            return False
        checkpoint_texts: tuple[tuple[str, str], ...]
        if receipt.delivery_texts is None:
            checkpoint_texts = ()
        elif isinstance(receipt.delivery_texts, Mapping):
            checkpoint_texts = tuple(receipt.delivery_texts.items())
        else:
            checkpoint_texts = tuple(
                (item[0], item[1]) for item in receipt.delivery_texts
            )
        if checkpoint_texts != persisted_texts:
            return False
    return True


class ReceiptStore:
    """One run directory's receipt log; construct it once per runner."""

    def __init__(self, root: Path, *, owner: str | None = None) -> None:
        if not isinstance(root, Path):
            root = Path(root)
        self._root = root
        self._root_key = str(root.resolve())
        if owner is None:
            with _LOCK:
                self._owner = _OWNERS.setdefault(self._root_key, uuid.uuid4().hex)
        else:
            self._owner = _validate_text(owner, "owner")

    @property
    def owner(self) -> str:
        """The process token currently entitled to write this run."""
        return self._owner

    @property
    def root(self) -> Path:
        return self._root

    @property
    def db_path(self) -> Path:
        return self._root / DB_FILENAME

    def _connect(self) -> sqlite3.Connection:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StateConflict(
                "unavailable", f"cannot create run directory: {exc}"
            ) from exc
        if not self._root.is_dir():
            raise StateConflict("unavailable", "run root is not a directory")
        try:
            connection = sqlite3.connect(
                str(self.db_path),
                timeout=_BUSY_TIMEOUT_SECONDS,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise StateConflict(
                "unavailable", f"cannot open receipt log: {exc}"
            ) from exc
        try:
            connection.execute(
                f"PRAGMA busy_timeout={int(_BUSY_TIMEOUT_SECONDS * 1000)}"
            )
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version == SCHEMA_VERSION:
                existing = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                if not _TABLES <= existing:
                    raise StateConflict(
                        "foreign_database",
                        "receipt log is missing its tables",
                    )
                self._migrate_event_columns(connection)
                return connection
            if version != 0:
                raise StateConflict(
                    "schema_version", f"unsupported receipt schema {version}"
                )
            self._create_schema(connection)
            return connection
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def _migrate_event_columns(connection: sqlite3.Connection) -> None:
        """Add newly persisted delivery fields to an existing events table.

        Legacy rows were folded without the new columns, so a session whose
        old chain verifies is re-folded under the extended fingerprint before
        the migration commits.  A tampered legacy chain is never re-blessed.
        """

        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(events)")
        }
        if all(name in columns for name, _ in _EVENT_MIGRATION_COLUMNS):
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            version = int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            )
            if version != SCHEMA_VERSION:
                raise StateConflict(
                    "schema_version",
                    f"unsupported receipt schema {version}",
                )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(events)")
            }
            pending = [
                (name, ddl)
                for name, ddl in _EVENT_MIGRATION_COLUMNS
                if name not in columns
            ]
            if not pending:
                connection.execute("COMMIT")
                return
            sessions = connection.execute(
                "SELECT key, last_seq, fingerprint FROM sessions"
            ).fetchall()
            reflatten: list[tuple[str, list[tuple]]] = []
            for cell, last_seq, stored_fingerprint in sessions:
                rows = connection.execute(
                    "SELECT event_id, seq, digest, delivery_ids_json "
                    "FROM events WHERE key = ? ORDER BY seq",
                    (cell,),
                ).fetchall()
                if len(rows) != int(last_seq):
                    continue
                fingerprint = _EMPTY_FINGERPRINT
                expected_seq = 1
                intact = True
                for event_id, seq, digest, delivery_ids_json in rows:
                    if int(seq) != expected_seq:
                        intact = False
                        break
                    expected_seq += 1
                    fingerprint = _fold_legacy(
                        fingerprint,
                        int(seq),
                        event_id,
                        digest,
                        delivery_ids_json,
                    )
                if intact and fingerprint == stored_fingerprint:
                    reflatten.append((cell, rows))
            for name, ddl in pending:
                connection.execute(
                    f"ALTER TABLE events ADD COLUMN {name} {ddl}"
                )
            for cell, rows in reflatten:
                fingerprint = _EMPTY_FINGERPRINT
                for event_id, seq, digest, delivery_ids_json in rows:
                    fingerprint = _fold(
                        fingerprint,
                        int(seq),
                        event_id,
                        digest,
                        delivery_ids_json,
                        None,
                        "[]",
                    )
                connection.execute(
                    "UPDATE sessions SET fingerprint = ? WHERE key = ?",
                    (fingerprint, cell),
                )
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            raise

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN IMMEDIATE")
        try:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, SCHEMA_VERSION):
                raise StateConflict(
                    "schema_version", f"unsupported receipt schema {version}"
                )
            if version == 0:
                existing = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                if existing & _TABLES:
                    raise StateConflict(
                        "foreign_database",
                        "run directory already holds a different schema",
                    )
                for statement in _SCHEMA_SQL:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            raise

    def session(self, key: SessionKey) -> dict[str, object] | None:
        """The stored scope row, for inspection or diagnostics."""
        key = _require_key(key)
        connection = self._connect()
        try:
            row = connection.execute(
                f"SELECT {_SESSION_COLUMNS} FROM sessions WHERE key = ?",
                (key.digest,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise StateConflict(
                "unavailable", f"cannot read receipt log: {exc}"
            ) from exc
        finally:
            connection.close()
        if row is None:
            return None
        names = [name.strip() for name in _SESSION_COLUMNS.split(",")]
        return dict(zip(names, row, strict=True))

    def invalidated(self, key: SessionKey, event_id: str) -> bool:
        """Whether *event_id* was touched by a failed transaction."""
        key = _require_key(key)
        _validate_text(event_id, "event_id")
        with _LOCK:
            return (self._root_key, key.digest, event_id) in _INVALIDATED

    def ack_stages(self, key: SessionKey, delivery_id: str) -> tuple[str, ...]:
        """Stages recorded for one delivery, in arrival order."""
        key = _require_key(key)
        _validate_text(delivery_id, "delivery_id")
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT stage FROM acks WHERE key = ? AND delivery_id = ? "
                "ORDER BY rowid",
                (key.digest, delivery_id),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StateConflict(
                "unavailable", f"cannot read receipt log: {exc}"
            ) from exc
        finally:
            connection.close()
        return tuple(row[0] for row in rows)

    def transact(
        self,
        key: SessionKey,
        *,
        epoch: int,
        event_id: str,
        digest: str,
        apply: Callable[[int], Receipt],
        acknowledgments: Callable[[], Iterable[tuple[str, str, str]]] | None = None,
    ) -> Receipt:
        """Commit one event under the session's single-writer lock.

        ``apply`` is invoked exactly once with ``last_seq + 1`` and only
        inside the write transaction.  A replay with the same digest returns
        the stored receipt without invoking ``apply`` again.

        ``acknowledgments`` is an optional zero-argument supplier of the
        delivery confirmations produced by this ``apply``.  When given, its
        ``(delivery_id, stage, evidence_id)`` triples are merged inside the
        same transaction and connection as the event, so the receipt and its
        confirmations commit or roll back together.  The supplier is never
        called on a replay.
        """
        key = _require_key(key)
        epoch = _validate_epoch(epoch)
        _validate_text(event_id, "event_id")
        _validate_text(digest, "digest")
        if not callable(apply):
            raise TypeError("apply must be callable")
        if acknowledgments is not None and not callable(acknowledgments):
            raise TypeError("acknowledgments must be a zero-argument callable")
        cell = key.digest
        connection = self._connect()
        touched = False
        receipt: Receipt | None = None
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT epoch, last_seq, owner, status, fingerprint "
                "FROM sessions WHERE key = ?",
                (cell,),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO sessions (key, host, run_id, session_id, "
                    "actor, generation, arm, revision, version, epoch, "
                    "last_seq, owner, status, fingerprint) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                    (
                        (cell,)
                        + key.fields
                        + (epoch, self._owner, _STATUS_LIVE, _EMPTY_FINGERPRINT)
                    ),
                )
                last_seq = 0
                stored_fingerprint = _EMPTY_FINGERPRINT
            else:
                session_epoch, last_seq, owner, status, stored_fingerprint = row
                if status != _STATUS_LIVE:
                    raise StateConflict("cell_aborted", "session cell is aborted")
                if epoch < session_epoch:
                    raise StateConflict(
                        "stale_epoch",
                        f"epoch {epoch} is older than {session_epoch}",
                    )
                if owner != self._owner:
                    raise StateConflict(
                        "lost_owner", "another process owns this session"
                    )
                if epoch > session_epoch:
                    connection.execute(
                        "UPDATE sessions SET epoch = ? WHERE key = ?",
                        (epoch, cell),
                    )
            existing = connection.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE key = ? AND event_id = ?",
                (cell, event_id),
            ).fetchone()
            if existing is not None:
                if existing[2] != digest:
                    raise StateConflict(
                        "event_id_conflict",
                        f"event {event_id!r} was committed with another digest",
                    )
                connection.execute("COMMIT")
                cached = _cache_get(self._root_key, cell, event_id)
                if cached is not None:
                    return cached
                replayed = _receipt_from_row(existing)
                _cache_put(self._root_key, cell, event_id, replayed)
                return replayed
            next_seq = int(last_seq) + 1
            receipt = apply(next_seq)
            touched = True
            _check_receipt(receipt, next_seq)
            decision = _canonical_decision(receipt.body)
            delivery_id = receipt.delivery_ids[0] if receipt.delivery_ids else None
            delivery_ids_json = json.dumps(
                list(receipt.delivery_ids),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            written_delivery_ids_json = _encode_written_delivery_ids(
                receipt.written_delivery_ids
            )
            delivery_texts_json = _encode_delivery_texts(
                receipt.delivery_texts
            )
            connection.execute(
                "INSERT INTO events (key, event_id, seq, digest, phase, "
                "attempt_id, decision_digest, delivery_id, delivery_ids_json, "
                "written_delivery_ids_json, delivery_texts_json, "
                "evidence_ref, decision) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cell,
                    event_id,
                    next_seq,
                    digest,
                    _optional_text(receipt.body, "phase"),
                    _optional_text(receipt.body, "attempt_id"),
                    hashlib.sha256(decision.encode("utf-8")).hexdigest(),
                    delivery_id,
                    delivery_ids_json,
                    written_delivery_ids_json,
                    delivery_texts_json,
                    _optional_text(receipt.body, "evidence_ref"),
                    decision,
                ),
            )
            if acknowledgments is not None:
                confirmations = [
                    _ack_triple(item) for item in acknowledgments()
                ]
                for confirmation in confirmations:
                    _record_ack(connection, cell, *confirmation)
            fingerprint = _fold(
                stored_fingerprint,
                next_seq,
                event_id,
                digest,
                delivery_ids_json,
                written_delivery_ids_json,
                delivery_texts_json,
            )
            connection.execute(
                "UPDATE sessions SET last_seq = ?, fingerprint = ? WHERE key = ?",
                (next_seq, fingerprint, cell),
            )
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            if touched:
                _cache_drop(self._root_key, cell, event_id)
                _mark_invalid(self._root_key, cell, event_id)
            raise
        finally:
            connection.close()
        _cache_put(self._root_key, cell, event_id, receipt)
        _clear_invalid(self._root_key, cell, event_id)
        return receipt

    def recover(
        self,
        key: SessionKey,
        *,
        epoch: int,
        checkpoint: Mapping[str, Receipt] | None = None,
    ) -> int:
        """Validate this cell and return its last committed sequence.

        A trusted ``checkpoint`` (complete, same-order in-memory receipts)
        is the only way to resume a cell whose owner token was lost; without
        it the cell is aborted and stays aborted.
        """
        key = _require_key(key)
        epoch = _validate_epoch(epoch)
        cell = key.digest
        connection = self._connect()
        rows: list[tuple] = []
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT epoch, last_seq, owner, status, fingerprint "
                "FROM sessions WHERE key = ?",
                (cell,),
            ).fetchone()
            if row is None:
                connection.execute("COMMIT")
                return 0
            session_epoch, last_seq, owner, status, stored_fingerprint = row
            if status != _STATUS_LIVE:
                connection.execute("COMMIT")
                raise StateConflict("cell_aborted", "session cell is aborted")
            if epoch < session_epoch:
                connection.execute("COMMIT")
                raise StateConflict(
                    "stale_epoch",
                    f"epoch {epoch} is older than {session_epoch}",
                )
            rows = connection.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE key = ? ORDER BY seq",
                (cell,),
            ).fetchall()
            reason = _verify_rows(rows, int(last_seq), stored_fingerprint)
            if reason is None and owner != self._owner:
                if checkpoint is None or not _checkpoint_matches(rows, checkpoint):
                    reason = "lost_owner"
            if reason is not None:
                connection.execute(
                    "UPDATE sessions SET status = ? WHERE key = ?",
                    (_STATUS_ABORTED, cell),
                )
                connection.execute("COMMIT")
                raise StateConflict(reason, "receipt cell cannot be recovered")
            connection.execute(
                "UPDATE sessions SET owner = ?, epoch = ? WHERE key = ?",
                (self._owner, epoch, cell),
            )
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            raise
        finally:
            connection.close()
        for row in rows:
            _cache_put(self._root_key, cell, row[0], _receipt_from_row(row))
        return int(last_seq)

    def export_checkpoint(self, key: SessionKey) -> dict[str, Receipt]:
        """Same-order receipt checkpoint, only for the current owner."""
        key = _require_key(key)
        cell = key.digest
        connection = self._connect()
        try:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT epoch, last_seq, owner, status, fingerprint "
                "FROM sessions WHERE key = ?",
                (cell,),
            ).fetchone()
            if row is None:
                connection.execute("COMMIT")
                return {}
            _, last_seq, owner, status, stored_fingerprint = row
            if status != _STATUS_LIVE:
                connection.execute("COMMIT")
                raise StateConflict("cell_aborted", "session cell is aborted")
            if owner != self._owner:
                connection.execute("COMMIT")
                raise StateConflict("lost_owner", "another process owns this session")
            rows = connection.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE key = ? ORDER BY seq",
                (cell,),
            ).fetchall()
            reason = _verify_rows(rows, int(last_seq), stored_fingerprint)
            if reason is not None:
                connection.execute("COMMIT")
                raise StateConflict(reason, "receipt cell cannot be exported")
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            raise
        finally:
            connection.close()
        return {row[0]: _receipt_from_row(row) for row in rows}

    def ack(
        self,
        key: SessionKey,
        *,
        epoch: int,
        delivery_id: str,
        stage: str,
        evidence_id: str,
    ) -> None:
        """Record one delivery stage; stages merge independently per delivery."""
        key = _require_key(key)
        epoch = _validate_epoch(epoch)
        _validate_text(delivery_id, "delivery_id")
        _validate_text(stage, "stage")
        _validate_text(evidence_id, "evidence_id")
        cell = key.digest
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT epoch, owner, status FROM sessions WHERE key = ?",
                (cell,),
            ).fetchone()
            if row is None:
                raise StateConflict("unknown_session", "no receipt cell for this scope")
            session_epoch, owner, status = row
            if status != _STATUS_LIVE:
                raise StateConflict("cell_aborted", "session cell is aborted")
            if owner != self._owner:
                raise StateConflict(
                    "lost_owner", "another process owns this session"
                )
            if epoch < session_epoch:
                raise StateConflict(
                    "stale_epoch",
                    f"epoch {epoch} is older than {session_epoch}",
                )
            if epoch > session_epoch:
                connection.execute(
                    "UPDATE sessions SET epoch = ? WHERE key = ?",
                    (epoch, cell),
                )
            _record_ack(connection, cell, delivery_id, stage, evidence_id)
            connection.execute("COMMIT")
        except BaseException:
            _rollback(connection)
            raise
        finally:
            connection.close()


def _check_receipt(receipt: object, expected: int) -> Receipt:
    if not isinstance(receipt, Receipt):
        raise StateConflict("illegal_state", "apply must return a Receipt")
    if type(receipt.seq) is not int or receipt.seq != expected:
        raise StateConflict(
            "out_of_order", f"expected seq {expected}, got {receipt.seq!r}"
        )
    if not receipt.valid:
        raise StateConflict("illegal_state", "apply reported an illegal state")
    if not isinstance(receipt.body, Mapping):
        raise StateConflict("illegal_state", "receipt body must be a mapping")
    if not isinstance(receipt.delivery_ids, tuple) or not all(
        isinstance(item, str) and item for item in receipt.delivery_ids
    ):
        raise StateConflict(
            "illegal_state", "delivery_ids must be a tuple of non-empty strings"
        )
    if not _valid_written_delivery_ids(receipt.written_delivery_ids):
        raise StateConflict(
            "illegal_state",
            "written_delivery_ids must be None or a tuple of non-empty strings",
        )
    if not _valid_delivery_texts(receipt.delivery_texts):
        raise StateConflict(
            "illegal_state",
            "delivery_texts must be None, a mapping or (delivery_id, text) pairs",
        )
    return receipt
