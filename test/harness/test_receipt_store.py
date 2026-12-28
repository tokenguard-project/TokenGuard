"""Contract tests for the C31 session-serialised receipt log.

Every decision below is synthetic: no model request, no real process
control, no trajectory replay.  The store is exercised only through its
public surface (``SessionKey``, ``ReceiptStore``, ``Receipt``,
``StateConflict``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from src.harness.receipt_store import (
    DB_FILENAME,
    Receipt,
    ReceiptStore,
    SessionKey,
    StateConflict,
)

_RECOVERY_SAMPLES: list[tuple[int, float, float]] = []


def _key(**overrides: object) -> SessionKey:
    fields: dict[str, object] = {
        "host": "claude",
        "run_id": "run-1",
        "session_id": "session-1",
        "actor": "main",
        "generation": 0,
        "arm": "full",
        "revision": "policy-rev-1",
        "version": "2.1.335",
    }
    fields.update(overrides)
    return SessionKey(**fields)  # type: ignore[arg-type]


def _decide(calls: list[int], *, delivery_prefix: str = "d"):
    def apply(seq: int) -> Receipt:
        calls.append(seq)
        return Receipt(
            seq=seq,
            body={
                "phase": "allow",
                "attempt_id": f"attempt-{seq}",
                "evidence_ref": f"evidence-{seq}",
            },
            delivery_ids=(f"{delivery_prefix}-{seq}",),
        )

    return apply


def _forbidden(seq: int) -> Receipt:
    raise AssertionError(f"apply must not run for seq {seq}")


def _acks(
    triples: list[tuple[str, str, str]], calls: list[str] | None = None
):
    """A zero-argument supplier of this apply's delivery confirmations.

    The supplier never receives a raw payload: the runner that owns the
    policy assembles the ``(delivery_id, stage, evidence_id)`` triples.
    """

    def supply() -> list[tuple[str, str, str]]:
        if calls is not None:
            calls.append("supplied")
        return list(triples)

    return supply


def _forbidden_acks():
    raise AssertionError("acknowledgments must not run for a replay")


def _fetch(db: Path, sql: str, params: tuple[object, ...] = ()) -> list[tuple]:
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _copy_run(source: Path, target: Path) -> ReceiptStore:
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / DB_FILENAME, target / DB_FILENAME)
    return ReceiptStore(target)


def test_session_key_is_immutable_and_hashes_its_canonical_scope() -> None:
    key = _key()
    canonical = json.dumps(
        [
            "claude",
            "run-1",
            "session-1",
            "main",
            0,
            "full",
            "policy-rev-1",
            "2.1.335",
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    assert key.digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert key == _key()
    with pytest.raises(dataclasses.FrozenInstanceError):
        key.host = "other"  # type: ignore[misc]

    assert _key(arm="vanilla").digest != key.digest
    assert _key(host="codex").digest != key.digest
    assert _key(generation=1).digest != key.digest

    for field in (
        "host",
        "run_id",
        "session_id",
        "actor",
        "arm",
        "revision",
        "version",
    ):
        with pytest.raises(ValueError):
            _key(**{field: ""})
    with pytest.raises(ValueError):
        _key(generation=-1)
    with pytest.raises(ValueError):
        _key(generation=True)


def test_transact_persists_decision_digest_and_refs_not_raw_events(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    calls: list[int] = []
    raw_event = '{"tool":"Read","payload":"user-secret-canary-7f3"}'
    digest = hashlib.sha256(raw_event.encode("utf-8")).hexdigest()
    body = {
        "phase": "allow",
        "decision": "permit",
        "attempt_id": "att-1",
        "evidence_ref": "ev-9",
    }

    def apply(seq: int) -> Receipt:
        calls.append(seq)
        return Receipt(seq=seq, body=body, delivery_ids=("d-1", "d-2"))

    receipt = store.transact(key, epoch=0, event_id="evt-1", digest=digest, apply=apply)

    assert calls == [1]
    assert receipt == Receipt(seq=1, body=body, delivery_ids=("d-1", "d-2"), valid=True)

    session = store.session(key)
    assert session is not None
    assert session["key"] == key.digest
    assert session["host"] == "claude"
    assert session["run_id"] == "run-1"
    assert session["session_id"] == "session-1"
    assert session["actor"] == "main"
    assert session["generation"] == 0
    assert session["arm"] == "full"
    assert session["revision"] == "policy-rev-1"
    assert session["version"] == "2.1.335"
    assert session["epoch"] == 0
    assert session["last_seq"] == 1
    assert session["owner"] == store.owner
    assert session["status"] == "live"

    decision = json.dumps(
        body, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    rows = _fetch(
        store.db_path,
        "SELECT event_id, seq, digest, phase, attempt_id, decision_digest, "
        "delivery_id, evidence_ref, decision FROM events",
    )
    assert rows == [
        (
            "evt-1",
            1,
            digest,
            "allow",
            "att-1",
            hashlib.sha256(decision.encode("utf-8")).hexdigest(),
            "d-1",
            "ev-9",
            decision,
        )
    ]
    # Only the controlled decision, its hashes and source refs reach disk.
    raw = store.db_path.read_bytes()
    assert b"user-secret-canary-7f3" not in raw
    assert b'"tool":"Read"' not in raw


def test_same_event_same_digest_reuses_receipt_and_apply_runs_once(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)

    first = store.transact(key, epoch=0, event_id="e1", digest="d1", apply=apply)
    again = store.transact(key, epoch=0, event_id="e1", digest="d1", apply=_forbidden)

    assert again == first
    assert again is first
    assert calls == [1]

    with pytest.raises(StateConflict) as conflict:
        store.transact(key, epoch=0, event_id="e1", digest="d2", apply=_forbidden)
    assert conflict.value.reason == "event_id_conflict"
    assert calls == [1]
    assert store.session(key)["last_seq"] == 1  # type: ignore[index]

    # Only the conflicting event is rejected; the cell can still advance.
    second = store.transact(key, epoch=0, event_id="e2", digest="d2", apply=apply)
    assert second.seq == 2
    assert calls == [1, 2]


def test_two_instances_interleave_commits_in_one_serial_order(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    left = ReceiptStore(root)
    right = ReceiptStore(root)
    key = _key()
    assert left.owner == right.owner
    assert left.recover(key, epoch=0) == 0
    assert right.recover(key, epoch=0) == 0

    applied: list[tuple[str, int]] = []

    def apply_for(event_id: str, tag: str):
        def apply(seq: int) -> Receipt:
            applied.append((event_id, seq))
            return Receipt(
                seq=seq,
                body={"phase": "allow", "attempt_id": f"{tag}-{seq}"},
                delivery_ids=(f"del-{tag}-{seq}",),
            )

        return apply

    first = left.transact(
        key, epoch=0, event_id="e1", digest="d1", apply=apply_for("e1", "left")
    )
    second = right.transact(
        key, epoch=0, event_id="e2", digest="d2", apply=apply_for("e2", "right")
    )
    assert (first.seq, second.seq) == (1, 2)

    duplicate = right.transact(
        key, epoch=0, event_id="e1", digest="d1", apply=_forbidden
    )
    assert duplicate == first
    assert len(applied) == 2

    reader = ReceiptStore(root)
    assert reader.recover(key, epoch=0) == 2
    persisted = _fetch(reader.db_path, "SELECT event_id, seq FROM events ORDER BY seq")
    assert persisted == [("e1", 1), ("e2", 2)]
    # Every applied seq matches the seq the event was persisted with: the
    # interleaving is equivalent to one legal serial order.
    serial = dict(persisted)
    assert dict(applied) == serial


@pytest.mark.parametrize(
    "field,value",
    [
        ("arm", "vanilla"),
        ("host", "codex"),
        ("actor", "subagent"),
        ("run_id", "run-2"),
        ("generation", 1),
        ("revision", "policy-rev-2"),
        ("version", "9.9.9"),
    ],
)
def test_scope_fields_isolate_cells(tmp_path: Path, field: str, value: object) -> None:
    store = ReceiptStore(tmp_path / "run")
    primary = _key()
    other = _key(**{field: value})
    calls: list[int] = []
    apply = _decide(calls)

    assert (
        store.transact(primary, epoch=0, event_id="e1", digest="d1", apply=apply).seq
        == 1
    )
    assert store.recover(other, epoch=0) == 0
    assert (
        store.transact(other, epoch=0, event_id="e1", digest="d1", apply=apply).seq == 1
    )
    assert calls == [1, 1]
    assert store.recover(primary, epoch=0) == 1
    assert store.recover(other, epoch=0) == 1


def test_epoch_only_advances_forward_and_old_epoch_is_rejected(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)

    assert (
        store.transact(key, epoch=1, event_id="e1", digest="d1", apply=apply).seq == 1
    )

    with pytest.raises(StateConflict) as stale:
        store.transact(key, epoch=0, event_id="e1", digest="d1", apply=_forbidden)
    assert stale.value.reason == "stale_epoch"
    with pytest.raises(StateConflict) as stale_new:
        store.transact(key, epoch=0, event_id="e2", digest="d2", apply=apply)
    assert stale_new.value.reason == "stale_epoch"
    assert calls == [1]

    assert (
        store.transact(key, epoch=2, event_id="e2", digest="d2", apply=apply).seq == 2
    )
    assert calls == [1, 2]
    assert store.session(key)["epoch"] == 2  # type: ignore[index]
    with pytest.raises(StateConflict) as stale_ack:
        store.ack(key, epoch=1, delivery_id="del-1", stage="written", evidence_id="ev")
    assert stale_ack.value.reason == "stale_epoch"


def test_out_of_order_or_invalid_receipts_abort_only_the_transaction(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)
    store.transact(key, epoch=0, event_id="e1", digest="d1", apply=apply)

    def out_of_order(seq: int) -> Receipt:
        calls.append(seq)
        return Receipt(seq=seq + 1, body={"phase": "allow"})

    with pytest.raises(StateConflict) as misordered:
        store.transact(key, epoch=0, event_id="e2", digest="d2", apply=out_of_order)
    assert misordered.value.reason == "out_of_order"
    assert store.recover(key, epoch=0) == 1
    assert store.invalidated(key, "e2") is True

    def invalid(seq: int) -> Receipt:
        calls.append(seq)
        return Receipt(seq=seq, body={"phase": "deny"}, valid=False)

    with pytest.raises(StateConflict) as illegal:
        store.transact(key, epoch=0, event_id="e2", digest="d2", apply=invalid)
    assert illegal.value.reason == "illegal_state"
    assert store.recover(key, epoch=0) == 1
    assert store.invalidated(key, "e2") is True

    recovered = store.transact(key, epoch=0, event_id="e2", digest="d2", apply=apply)
    assert recovered.seq == 2
    assert store.invalidated(key, "e2") is False
    assert calls == [1, 2, 2, 2]


def test_apply_failure_rolls_back_and_retry_reruns_policy(tmp_path: Path) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    calls: list[int] = []

    def failing(seq: int) -> Receipt:
        calls.append(seq)
        raise RuntimeError("policy unavailable")

    with pytest.raises(RuntimeError):
        store.transact(key, epoch=0, event_id="e1", digest="d1", apply=failing)

    assert calls == [1]
    assert store.session(key) is None
    assert store.recover(key, epoch=0) == 0
    assert store.invalidated(key, "e1") is False

    def good(seq: int) -> Receipt:
        calls.append(seq)
        return Receipt(seq=seq, body={"phase": "allow"})

    retried = store.transact(key, epoch=0, event_id="e1", digest="d1", apply=good)
    assert retried.seq == 1
    assert calls == [1, 1]
    assert _fetch(store.db_path, "SELECT count(*) FROM events") == [(1,)]


def test_acks_merge_out_of_order_per_delivery_and_reject_conflicts(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    apply = _decide([])
    store.transact(key, epoch=1, event_id="e1", digest="d1", apply=apply)

    # Credential stages may arrive out of order; each delivery merges alone.
    store.ack(
        key, epoch=1, delivery_id="del-1", stage="host_applied", evidence_id="ev-a"
    )
    store.ack(key, epoch=1, delivery_id="del-1", stage="written", evidence_id="ev-w")
    store.ack(key, epoch=1, delivery_id="del-1", stage="written", evidence_id="ev-w")
    assert store.ack_stages(key, "del-1") == ("host_applied", "written")

    with pytest.raises(StateConflict) as conflict:
        store.ack(
            key, epoch=1, delivery_id="del-1", stage="written", evidence_id="ev-other"
        )
    assert conflict.value.reason == "ack_conflict"

    store.ack(key, epoch=1, delivery_id="del-2", stage="written", evidence_id="ev-2")
    assert store.ack_stages(key, "del-2") == ("written",)
    assert store.ack_stages(key, "del-1") == ("host_applied", "written")

    with pytest.raises(StateConflict) as stale:
        store.ack(
            key, epoch=0, delivery_id="del-3", stage="written", evidence_id="ev-3"
        )
    assert stale.value.reason == "stale_epoch"

    with pytest.raises(StateConflict) as unknown:
        store.ack(
            _key(arm="vanilla"),
            epoch=1,
            delivery_id="del-1",
            stage="written",
            evidence_id="ev-a",
        )
    assert unknown.value.reason == "unknown_session"


def test_transact_commits_event_and_acknowledgments_in_one_transaction(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    apply_calls: list[int] = []
    ack_calls: list[str] = []

    def apply(seq: int) -> Receipt:
        apply_calls.append(seq)
        return Receipt(
            seq=seq,
            body={
                "phase": "allow",
                "attempt_id": f"attempt-{seq}",
                "evidence_ref": f"evidence-{seq}",
            },
            delivery_ids=("del-1",),
        )

    receipt = store.transact(
        key,
        epoch=0,
        event_id="e1",
        digest="d1",
        apply=apply,
        acknowledgments=_acks(
            [
                ("del-1", "host_applied", "ev-host"),
                ("del-1", "written", "ev-written"),
                ("del-2", "written", "ev-2"),
            ],
            ack_calls,
        ),
    )

    assert receipt.seq == 1
    assert apply_calls == [1]
    assert ack_calls == ["supplied"]

    # The event and the confirmations produced by that same apply are
    # visible together once the single transaction commits.
    assert _fetch(store.db_path, "SELECT event_id, seq FROM events") == [("e1", 1)]
    assert _fetch(
        store.db_path,
        "SELECT delivery_id, stage, evidence_id FROM acks ORDER BY rowid",
    ) == [
        ("del-1", "host_applied", "ev-host"),
        ("del-1", "written", "ev-written"),
        ("del-2", "written", "ev-2"),
    ]
    # Stages stay independent per delivery and keep arrival order.
    assert store.ack_stages(key, "del-1") == ("host_applied", "written")
    assert store.ack_stages(key, "del-2") == ("written",)


def test_transact_replay_skips_apply_and_acknowledgments(tmp_path: Path) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    apply_calls: list[int] = []
    ack_calls: list[str] = []
    apply = _decide(apply_calls)

    first = store.transact(
        key,
        epoch=0,
        event_id="e1",
        digest="d1",
        apply=apply,
        acknowledgments=_acks([("d-1", "written", "ev-1")], ack_calls),
    )

    again = store.transact(
        key,
        epoch=0,
        event_id="e1",
        digest="d1",
        apply=_forbidden,
        acknowledgments=_forbidden_acks,
    )

    assert again == first
    assert again is first
    # Neither the policy nor the confirmation supplier runs again, and no
    # duplicate acknowledgment escapes on the replay path.
    assert apply_calls == [1]
    assert ack_calls == ["supplied"]
    assert store.ack_stages(key, "d-1") == ("written",)
    assert _fetch(store.db_path, "SELECT count(*) FROM acks") == [(1,)]


def test_transact_ack_conflict_rolls_back_event_and_earlier_acks(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    # A seeded event and an original confirmation written through the
    # standalone ack path must survive any later failed transaction.
    store.transact(
        key, epoch=0, event_id="e1", digest="d1", apply=_decide([], delivery_prefix="seed")
    )
    store.ack(
        key, epoch=0, delivery_id="del-old", stage="written", evidence_id="ev-original"
    )

    calls: list[int] = []

    with pytest.raises(StateConflict) as conflict:
        store.transact(
            key,
            epoch=0,
            event_id="e2",
            digest="d2",
            apply=_decide(calls),
            acknowledgments=_acks(
                [
                    # Written first inside this transaction...
                    ("del-new", "written", "ev-new"),
                    # ...then this one hits the existing delivery+stage with a
                    # different evidence id.
                    ("del-old", "written", "ev-conflict"),
                ]
            ),
        )
    assert conflict.value.reason == "ack_conflict"

    # The rejected event and the earlier acknowledgment of this transaction
    # are rolled back together.
    assert _fetch(
        store.db_path, "SELECT event_id, seq FROM events ORDER BY seq"
    ) == [("e1", 1)]
    assert store.session(key)["last_seq"] == 1  # type: ignore[index]
    assert store.ack_stages(key, "del-new") == ()
    assert _fetch(store.db_path, "SELECT count(*) FROM acks") == [(1,)]

    # The original confirmation and the old event are untouched.
    assert store.ack_stages(key, "del-old") == ("written",)
    assert _fetch(
        store.db_path,
        "SELECT evidence_id FROM acks WHERE delivery_id = 'del-old'",
    ) == [("ev-original",)]

    # The rejected event can be retried with a conflict-free supplier.
    retried = store.transact(
        key,
        epoch=0,
        event_id="e2",
        digest="d2",
        apply=_decide(calls),
        acknowledgments=_acks([("del-new", "written", "ev-new")]),
    )
    assert retried.seq == 2
    assert store.ack_stages(key, "del-new") == ("written",)
    assert store.ack_stages(key, "del-old") == ("written",)


def test_transact_without_acknowledgments_writes_no_confirmations(
    tmp_path: Path,
) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    store.transact(key, epoch=0, event_id="e1", digest="d1", apply=_decide([]))
    assert _fetch(store.db_path, "SELECT count(*) FROM acks") == [(0,)]
    assert store.ack_stages(key, "d-1") == ()


def test_transact_rejects_a_bare_acknowledgment_payload(tmp_path: Path) -> None:
    store = ReceiptStore(tmp_path / "run")
    key = _key()
    with pytest.raises(TypeError):
        store.transact(
            key,
            epoch=0,
            event_id="e1",
            digest="d1",
            apply=_forbidden,
            acknowledgments=[("d-1", "written", "ev-1")],  # type: ignore[arg-type]
        )
    assert store.session(key) is None
    assert _fetch(store.db_path, "SELECT count(*) FROM events") == [(0,)]


def test_hot_reconnect_reuses_memory_without_replaying_history(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    hot = ReceiptStore(root)
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)

    for index in range(1, 4):
        hot.transact(
            key, epoch=0, event_id=f"e{index}", digest=f"d{index}", apply=apply
        )
    assert calls == [1, 2, 3]

    reconnect = ReceiptStore(root)
    assert reconnect.owner == hot.owner
    assert reconnect.recover(key, epoch=0) == 3
    assert calls == [1, 2, 3]  # zero historical policy calls

    duplicate = reconnect.transact(
        key, epoch=0, event_id="e2", digest="d2", apply=_forbidden
    )
    assert duplicate.seq == 2
    assert calls == [1, 2, 3]

    advanced = reconnect.transact(key, epoch=0, event_id="e4", digest="d4", apply=apply)
    assert advanced.seq == 4
    assert calls == [1, 2, 3, 4]


def test_lost_owner_requires_a_complete_trusted_checkpoint(tmp_path: Path) -> None:
    root = tmp_path / "run"
    hot = ReceiptStore(root)
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)
    for index in (1, 2):
        hot.transact(
            key, epoch=0, event_id=f"e{index}", digest=f"d{index}", apply=apply
        )
    checkpoint = hot.export_checkpoint(key)
    assert sorted(checkpoint) == ["e1", "e2"]
    assert checkpoint["e1"].seq == 1 and checkpoint["e2"].seq == 2

    # A different process token over a copy of the same database has lost
    # the owner; a bare restart must abort the cell rather than resume empty.
    lost = _copy_run(root, tmp_path / "lost")
    assert lost.owner != hot.owner
    with pytest.raises(StateConflict) as lost_error:
        lost.recover(key, epoch=0)
    assert lost_error.value.reason == "lost_owner"
    assert lost.session(key)["status"] == "aborted"  # type: ignore[index]
    with pytest.raises(StateConflict) as aborted:
        lost.transact(key, epoch=0, event_id="e3", digest="d3", apply=_forbidden)
    assert aborted.value.reason == "cell_aborted"

    # An incomplete checkpoint is not trusted.
    partial = _copy_run(root, tmp_path / "partial")
    with pytest.raises(StateConflict) as incomplete:
        partial.recover(key, epoch=0, checkpoint={"e1": checkpoint["e1"]})
    assert incomplete.value.reason == "lost_owner"

    # The trusted runner may hand over the complete same-order checkpoint.
    restored = _copy_run(root, tmp_path / "restored")
    assert restored.recover(key, epoch=0, checkpoint=checkpoint) == 2
    assert restored.session(key)["owner"] == restored.owner  # type: ignore[index]
    assert restored.session(key)["status"] == "live"  # type: ignore[index]
    assert calls == [1, 2]

    replay = restored.transact(
        key, epoch=0, event_id="e1", digest="d1", apply=_forbidden
    )
    assert replay == checkpoint["e1"]
    assert calls == [1, 2]

    next_receipt = restored.transact(
        key, epoch=0, event_id="e3", digest="d3", apply=apply
    )
    assert next_receipt.seq == 3
    assert calls == [1, 2, 3]


def test_bad_tail_and_legacy_stream_are_isolated_never_replayed(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    legacy = root / "events.jsonl"
    legacy.write_text(
        '{"event": "read", "path": "a"}\n{"event": "read", "path": "trunc',
        encoding="utf-8",
    )
    store = ReceiptStore(root)
    key = _key()
    calls: list[int] = []

    assert store.recover(key, epoch=0) == 0
    assert calls == []
    assert (
        store.transact(
            key, epoch=0, event_id="e1", digest="d1", apply=_decide(calls)
        ).seq
        == 1
    )
    assert _fetch(store.db_path, "SELECT count(*) FROM events") == [(1,)]

    # A torn event row (bad tail) aborts the cell instead of stitching on.
    store.transact(key, epoch=0, event_id="e2", digest="d2", apply=_decide(calls))
    conn = sqlite3.connect(str(store.db_path))
    try:
        conn.execute("DELETE FROM events WHERE seq = 2")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StateConflict) as tail:
        store.recover(key, epoch=0)
    assert tail.value.reason == "corrupt_tail"
    assert store.session(key)["status"] == "aborted"  # type: ignore[index]

    # A silently rewritten digest breaks the fingerprint chain.
    other = ReceiptStore(tmp_path / "tampered")
    other_key = _key()
    other_calls: list[int] = []
    for index in (1, 2):
        other.transact(
            other_key,
            epoch=0,
            event_id=f"e{index}",
            digest=f"d{index}",
            apply=_decide(other_calls),
        )
    conn = sqlite3.connect(str(other.db_path))
    try:
        conn.execute("UPDATE events SET digest = 'tampered' WHERE seq = 1")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StateConflict) as fingerprint:
        other.recover(other_key, epoch=0)
    assert fingerprint.value.reason == "fingerprint_mismatch"
    assert other_calls == [1, 2]


def test_unavailable_run_directory_fails_closed(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    store = ReceiptStore(blocked)
    with pytest.raises(StateConflict) as unavailable:
        store.transact(_key(), epoch=0, event_id="e1", digest="d1", apply=_forbidden)
    assert unavailable.value.reason == "unavailable"
    with pytest.raises(StateConflict) as recover_error:
        store.recover(_key(), epoch=0)
    assert recover_error.value.reason == "unavailable"
    with pytest.raises(StateConflict) as session_error:
        store.session(_key())
    assert session_error.value.reason == "unavailable"


def test_schema_version_and_foreign_tables_are_refused(tmp_path: Path) -> None:
    from src.harness.receipt_store import SCHEMA_VERSION

    for bad_version in (1, SCHEMA_VERSION + 1):
        sub = tmp_path / f"v{bad_version}"
        sub.mkdir()
        conn = sqlite3.connect(str(sub / DB_FILENAME))
        try:
            conn.execute(f"PRAGMA user_version = {bad_version}")
            conn.commit()
        finally:
            conn.close()
        with pytest.raises(StateConflict) as version:
            ReceiptStore(sub).recover(_key(), epoch=0)
        assert version.value.reason == "schema_version"

    foreign = tmp_path / "foreign"
    foreign.mkdir()
    conn = sqlite3.connect(str(foreign / DB_FILENAME))
    try:
        conn.execute("CREATE TABLE sessions (x TEXT)")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StateConflict) as other_schema:
        ReceiptStore(foreign).recover(_key(), epoch=0)
    assert other_schema.value.reason == "foreign_database"


@pytest.mark.parametrize("reads", [1, 10, 50, 100, 150])
def test_cold_and_warm_recovery_never_replay_history(
    tmp_path: Path, reads: int
) -> None:
    root = tmp_path / "run"
    hot = ReceiptStore(root)
    key = _key()
    calls: list[int] = []
    apply = _decide(calls)
    for index in range(1, reads + 1):
        hot.transact(
            key,
            epoch=0,
            event_id=f"read-{index}",
            digest=f"sha-{index}",
            apply=apply,
        )
    assert calls == list(range(1, reads + 1))

    checkpoint = hot.export_checkpoint(key)
    cold = _copy_run(root, tmp_path / "cold")

    started = time.perf_counter()
    recovered = cold.recover(key, epoch=0, checkpoint=checkpoint)
    cold_ms = (time.perf_counter() - started) * 1000.0
    assert recovered == reads
    assert len(calls) == reads  # zero historical policy calls after cold start

    started = time.perf_counter()
    assert hot.recover(key, epoch=0) == reads
    warm_ms = (time.perf_counter() - started) * 1000.0
    assert len(calls) == reads

    hot.transact(
        key,
        epoch=0,
        event_id=f"read-{reads + 1}",
        digest=f"sha-{reads + 1}",
        apply=apply,
    )
    assert calls == list(range(1, reads + 2))

    _RECOVERY_SAMPLES.append((reads, cold_ms, warm_ms))
    print(f"reads={reads} cold_recover_ms={cold_ms:.3f} warm_recover_ms={warm_ms:.3f}")


def test_multi_delivery_ids_survive_cold_recovery_in_order(
    tmp_path: Path,
) -> None:
    from src.harness import receipt_store as rs_mod

    root = tmp_path / "multi-deliv"
    store = ReceiptStore(root, owner="owner-1")
    key = _key()
    body = {"decision": "block", "delivery": "ordered"}
    ordered_ids = ("deliv-1", "deliv-2", "deliv-3")

    committed = store.transact(
        key,
        epoch=0,
        event_id="evt-multi",
        digest="dig-multi",
        apply=lambda seq: Receipt(seq=seq, body=body, delivery_ids=ordered_ids),
    )
    assert committed.delivery_ids == ordered_ids
    store.ack(key, epoch=0, delivery_id="deliv-1", stage="written", evidence_id="ev1")
    store.ack(key, epoch=0, delivery_id="deliv-2", stage="written", evidence_id="ev2")

    # Simulate cold process restart: clear in-memory receipt cache and reopen.
    rs_mod._RECEIPTS.clear()
    reopened = ReceiptStore(root, owner="owner-1")
    replayed = reopened.transact(
        key,
        epoch=0,
        event_id="evt-multi",
        digest="dig-multi",
        apply=_forbidden,
    )
    assert replayed.delivery_ids == ordered_ids

    # Checkpoint validation must reject tampered 2nd delivery_id and accept exact order.
    bad_root = tmp_path / "multi-deliv-bad"
    _copy_run(root, bad_root)
    bad_store = ReceiptStore(bad_root, owner="owner-2")
    tampered = {
        "evt-multi": Receipt(
            seq=1, body=body, delivery_ids=("deliv-1", "tampered-2", "deliv-3")
        )
    }
    with pytest.raises(StateConflict) as conflict:
        bad_store.recover(key, epoch=0, checkpoint=tampered)
    assert conflict.value.reason == "lost_owner"

    good_root = tmp_path / "multi-deliv-good"
    _copy_run(root, good_root)
    good_store = ReceiptStore(good_root, owner="owner-3")
    rs_mod._RECEIPTS.clear()
    good_ckpt = {"evt-multi": Receipt(seq=1, body=body, delivery_ids=ordered_ids)}
    assert good_store.recover(key, epoch=0, checkpoint=good_ckpt) == 1
    assert good_store.export_checkpoint(key)["evt-multi"].delivery_ids == ordered_ids


def test_p0_05_persisted_replay_preserves_written_delivery_ids_empty_tuple_and_delivery_texts(
    tmp_path: Path,
) -> None:
    from src.harness import receipt_store as rs_mod

    root = tmp_path / "delivery-meta"
    store = ReceiptStore(root, owner="owner-1")
    key = _key()

    store.transact(
        key,
        epoch=0,
        event_id="evt-empty",
        digest="dig-empty",
        apply=lambda seq: Receipt(
            seq=seq,
            body={"phase": "allow"},
            written_delivery_ids=(),
            delivery_texts=(),
        ),
    )
    delivery_texts = (("d1", "Reason 1"), ("d2", "Reason 2"))
    store.transact(
        key,
        epoch=0,
        event_id="evt-texts",
        digest="dig-texts",
        apply=lambda seq: Receipt(
            seq=seq,
            body={"phase": "allow"},
            delivery_ids=("d1", "d2"),
            written_delivery_ids=("d1", "d2"),
            delivery_texts=delivery_texts,
        ),
    )

    # Simulate cold process restart: clear in-memory receipt cache and reopen.
    rs_mod._RECEIPTS.clear()
    reopened = ReceiptStore(root, owner="owner-1")

    empty = reopened.transact(
        key,
        epoch=0,
        event_id="evt-empty",
        digest="dig-empty",
        apply=_forbidden,
    )
    assert empty.written_delivery_ids == ()
    assert empty.written_delivery_ids is not None
    assert empty.delivery_texts == ()

    replayed = reopened.transact(
        key,
        epoch=0,
        event_id="evt-texts",
        digest="dig-texts",
        apply=_forbidden,
    )
    assert replayed.written_delivery_ids == ("d1", "d2")
    assert replayed.delivery_texts == delivery_texts


def test_ack_rejects_foreign_owner_and_corrupt_delivery_ids_json(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ack-owner"
    store = ReceiptStore(root, owner="owner-1")
    key = _key()
    store.transact(
        key,
        epoch=0,
        event_id="evt-1",
        digest="dig-1",
        apply=lambda seq: Receipt(seq=seq, body={"ok": True}, delivery_ids=("d1", "d2")),
    )

    foreign = ReceiptStore(root, owner="foreign-owner")
    with pytest.raises(StateConflict) as ack_err:
        foreign.ack(
            key, epoch=0, delivery_id="d1", stage="written", evidence_id="ev1"
        )
    assert ack_err.value.reason == "lost_owner"

    conn = sqlite3.connect(str(store.db_path))
    try:
        conn.execute(
            "UPDATE events SET delivery_ids_json = '[\"wrong-first\", \"d2\"]'"
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(StateConflict) as corrupt:
        store.recover(key, epoch=0)
    assert corrupt.value.reason in {"corrupt_tail", "fingerprint_mismatch"}
