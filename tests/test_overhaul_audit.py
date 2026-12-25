"""Regression tests for the out-of-band audit trail (ENG-02, 03, 09, 10, 26, 34-37)."""

from __future__ import annotations

import json
import os
import socket
import struct
import tempfile
import threading
import time

import pytest
import torch

from rhen.rhen_verify import (
    AuditSinkError,
    FileAuditSink,
    GeometrySelectiveClassifier,
    InProcessAuditSink,
    OutOfBandAuditLedger,
    SocketAuditSink,
    serve_audit_socket,
    verify_sealed_records,
)

KEY = b"k" * 32


def _free_port(host="127.0.0.1", family=socket.AF_INET):
    with socket.socket(family) as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


def _connect(address):
    if address.startswith("/"):
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(2)
        sock.connect(address)
        return sock
    host, _, port = address.rpartition(":")
    return socket.create_connection((host.strip("[]"), int(port)), timeout=2)


class Receiver:
    def __init__(self, address=None, store=None, **kwargs):
        self.address = address or f"127.0.0.1:{_free_port()}"
        self.store = store or os.path.join(tempfile.mkdtemp(), "audit.jsonl")
        self.stop = threading.Event()
        self.errors = []
        self.kwargs = kwargs
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            serve_audit_socket(
                self.address, self.store, self.stop, key=KEY, **self.kwargs
            )
        except BaseException as exc:  # surfaced to the test
            self.errors.append(exc)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 3
        while True:
            try:
                _connect(self.address).close()
                return self
            except OSError:
                if self.errors or time.time() > deadline:
                    raise AssertionError(f"receiver did not start: {self.errors}")
                time.sleep(0.02)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=3)

    def records(self):
        with open(self.store, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def wait_for(self, count):
        deadline = time.time() + 2
        while time.time() < deadline:
            if os.path.exists(self.store) and len(self.records()) >= count:
                break
            time.sleep(0.02)
        return self.records()


# -- ENG-02 ------------------------------------------------------------------


def test_records_spaced_past_the_idle_timeout_all_arrive():
    with Receiver() as rx:
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
        for i in range(3):
            if i:
                time.sleep(1.3)
            ledger.record("x", {"i": i})
        stored = rx.wait_for(3)
        ledger.close()
    assert [r["sequence"] for r in stored] == [1, 2, 3]


def test_an_idle_connection_does_not_block_another():
    with Receiver() as rx:
        with _connect(rx.address):
            ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
            ledger.record("x", {})
            stored = rx.wait_for(1)
            ledger.close()
    assert len(stored) == 1


def test_sink_reconnects_when_the_peer_has_closed():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    server.settimeout(2)
    sink = SocketAuditSink(f"127.0.0.1:{server.getsockname()[1]}")
    try:
        sink.emit({"n": 1})
        first, _ = server.accept()
        first.settimeout(2)
        assert first.recv(100)
        first.close()
        time.sleep(0.1)
        sink.emit({"n": 2})
        second, _ = server.accept()  # times out if the frame went to the dead socket
        second.settimeout(2)
        assert second.recv(100).endswith(b'{"n":2}')
        second.close()
    finally:
        sink.close()
        server.close()


def test_sink_fails_closed_after_the_receiver_stops():
    with Receiver() as rx:
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
        ledger.record("x", {})
        rx.wait_for(1)
    time.sleep(0.1)
    with pytest.raises(AuditSinkError):
        ledger.record("x", {})
    ledger.close()


# -- ENG-03 ------------------------------------------------------------------

_BASE = '{"sequence":1,"timestamp":%s,"kind":"x","payload":{},"prev_hash":"","entry_hash":%s}'


def _frame(body):
    return struct.pack(">I", len(body)) + body


@pytest.mark.parametrize(
    "body",
    [
        None,  # TCP reset
        b"[" * 200000,
        (_BASE % ("1" + "0" * 400, '"a"')).encode(),
        (_BASE % ("1.0", '"\\ud800"')).encode(),
    ],
    ids=["reset", "deep-json", "huge-timestamp", "surrogate-hash"],
)
def test_receiver_survives_hostile_input(body):
    with Receiver() as rx:
        sock = _connect(rx.address)
        if body is None:
            sock.sendall(b"\0")
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            time.sleep(0.1)
        else:
            sock.sendall(_frame(body))
            time.sleep(0.2)
        sock.close()
        time.sleep(0.2)
        assert rx.thread.is_alive(), rx.errors
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
        ledger.record("x", {})
        stored = rx.wait_for(1)
        ledger.close()
    assert len(stored) == 1
    assert not rx.errors


@pytest.mark.parametrize("field", ["timestamp", "mac", "entry_hash"])
def test_verifiers_report_hostile_records_as_invalid(field):
    ledger = OutOfBandAuditLedger(key=KEY)
    record = ledger.record("x", {}).to_dict()
    record[field] = 10**400 if field == "timestamp" else "\ud800"
    assert verify_sealed_records([record], KEY)["all_valid"] is False
    if field != "mac":
        assert ledger.verify(record)["valid"] is False


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_receiver_stops_loudly_when_the_store_cannot_be_written():
    with Receiver(store="/dev/full") as rx:
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
        ledger.record("x", {})
        rx.thread.join(timeout=3)
        ledger.close()
    assert not rx.thread.is_alive()
    assert rx.errors and isinstance(rx.errors[0], OSError)


# -- ENG-09 ------------------------------------------------------------------


class _YieldingSink(InProcessAuditSink):
    def emit(self, record):
        time.sleep(0.0005)
        super().emit(record)


def test_concurrent_records_keep_unique_sequences_and_a_valid_chain():
    sink = _YieldingSink()
    ledger = OutOfBandAuditLedger(key=KEY, sink=sink)
    threads = [
        threading.Thread(target=lambda: [ledger.record("x", {}) for _ in range(25)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [e.sequence for e in ledger.entries] == list(range(1, 101))
    assert ledger.verify_chain()["all_valid"]
    assert verify_sealed_records(sink.records, KEY)["all_valid"]


# -- ENG-10 ------------------------------------------------------------------


def _run(count):
    ledger = OutOfBandAuditLedger(key=KEY)
    return [ledger.record("x", {"i": i}).to_dict() for i in range(count)]


def test_two_honest_runs_in_one_file_verify_as_two_segments():
    path = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
    for _ in range(2):
        ledger = OutOfBandAuditLedger(key=KEY, sink=FileAuditSink(path))
        ledger.record("x", {})
        ledger.record("x", {})
        ledger.close()
    with open(path, encoding="utf-8") as fh:
        report = verify_sealed_records([json.loads(line) for line in fh], KEY)
    assert report["all_valid"] is True
    assert report["segments"] == [
        {"start_index": 0, "count": 2, "first_sequence": 1, "last_sequence": 2},
        {"start_index": 2, "count": 2, "first_sequence": 1, "last_sequence": 2},
    ]


def test_segmenting_does_not_hide_tampering():
    first, second = _run(3), _run(3)
    # A later run whose head was cut off does not start a new segment.
    assert verify_sealed_records(first + second[1:], KEY)["first_invalid_index"] == 3
    # A replayed run is rejected.
    assert verify_sealed_records(first + second + first, KEY)["first_invalid_index"] == 6
    # A removal inside a run is still a gap.
    assert verify_sealed_records(first + second[:1] + second[2:], KEY)["all_valid"] is False


# -- ENG-36 ------------------------------------------------------------------


def test_forged_sequence_does_not_create_gaps():
    records = _run(1)
    report = verify_sealed_records(records + [dict(records[0], sequence=20_000_000)], KEY)
    assert report["all_valid"] is False
    assert report["gaps"] == [] and report["gap_ranges"] == []
    assert report["missing_count"] == 0


def test_authentic_huge_gap_is_reported_as_a_bounded_range():
    # A receiver seals whatever the agent sends, so an authentic record can jump far ahead.
    ledger = OutOfBandAuditLedger(key=KEY)
    first = ledger.record("x", {}).to_dict()
    ledger._sequence = 10**12
    far = ledger.record("x", {}).to_dict()
    report = verify_sealed_records([first, far], KEY)
    assert report["gap_ranges"] == [(2, 10**12)]
    assert report["missing_count"] == 10**12 - 1
    assert len(report["gaps"]) <= 10_000 and report["gaps"][:2] == [2, 3]


# -- ENG-34 ------------------------------------------------------------------


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_file_sink_errors_are_audit_sink_errors():
    ledger = OutOfBandAuditLedger(key=KEY, sink=FileAuditSink("/dev/full"), fail_closed=False)
    ledger.record("x", {})
    assert ledger.audit_failures == 1
    strict = OutOfBandAuditLedger(key=KEY, sink=FileAuditSink("/dev/full"))
    with pytest.raises(AuditSinkError):
        strict.record("x", {})
    assert strict.audit_failures == 1 and strict.entries == []


def test_failed_fsync_leaves_no_partial_record(monkeypatch):
    path = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
    ledger = OutOfBandAuditLedger(key=KEY, sink=FileAuditSink(path))
    ledger.record("x", {})

    def broken(fd):
        raise OSError("disk gone")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", broken)
        with pytest.raises(AuditSinkError):
            ledger.record("x", {})
    ledger.record("x", {})
    ledger.close()
    with open(path, encoding="utf-8") as fh:
        report = verify_sealed_records([json.loads(line) for line in fh], KEY)
    assert report["all_valid"] and report["count"] == 2


# -- ENG-35 / ENG-37 ---------------------------------------------------------

_UNIX = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="needs AF_UNIX")


@_UNIX
def test_receiver_refuses_to_delete_a_regular_file():
    workdir = tempfile.mkdtemp()
    target = os.path.join(workdir, "important.txt")
    with open(target, "w") as fh:
        fh.write("data")
    stop = threading.Event()
    stop.set()
    with pytest.raises(ValueError):
        serve_audit_socket(target, os.path.join(workdir, "store"), stop, key=KEY)
    with open(target) as fh:
        assert fh.read() == "data"


@_UNIX
def test_receiver_replaces_a_stale_unix_socket():
    address = os.path.join(tempfile.mkdtemp(), "a.sock")
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(address)
    stale.close()
    with Receiver(address=address) as rx:
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(address))
        ledger.record("x", {})
        assert len(rx.wait_for(1)) == 1
        ledger.close()
    assert not os.path.exists(address)


def test_ipv6_loopback_receiver_and_sink():
    try:
        port = _free_port("::1", socket.AF_INET6)
    except OSError:
        pytest.skip("no IPv6 loopback on this host")
    with Receiver(address=f"[::1]:{port}") as rx:
        ledger = OutOfBandAuditLedger(sink=SocketAuditSink(rx.address))
        ledger.record("x", {})
        assert len(rx.wait_for(1)) == 1
        ledger.close()


@pytest.mark.parametrize(
    "address,family",
    [("[::1]:9", socket.AF_INET6), ("127.0.0.1:9", socket.AF_INET), (":9", socket.AF_INET)],
)
def test_tcp_receiver_uses_the_family_of_its_bind_host(monkeypatch, address, family):
    # Runs on hosts without IPv6, where the end-to-end test is skipped.
    seen = []

    def fake(requested, *args, **kwargs):
        seen.append(requested)
        raise OSError("stop here")

    store = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
    with monkeypatch.context() as patch:
        patch.setattr(socket, "socket", fake)
        with pytest.raises(OSError):
            serve_audit_socket(address, store, key=KEY)
    assert seen == [family]


# -- ENG-26 ------------------------------------------------------------------


def test_acceptance_uses_the_radius_of_the_predicted_class():
    clf = GeometrySelectiveClassifier()
    clf.fit(torch.tensor([[-10.0, 0], [10, 0], [11.9, 0], [12.1, 0]]), ["A", "A", "B", "B"])
    result = clf.predict(torch.tensor([[9.0, 0]]))
    assert result["predicted"] == ["B"]
    assert result["accept"] == [False]
    assert result["normalized_distance"][0] > 1.0


def test_refit_forgets_earlier_classes():
    clf = GeometrySelectiveClassifier()
    clf.fit(torch.tensor([[0.0, 0], [1, 0]]), ["A", "B"])
    clf.fit(torch.tensor([[100.0, 0], [101, 0]]), ["C", "C"])
    assert list(clf.centroids) == ["C"] and list(clf.radii) == ["C"]
