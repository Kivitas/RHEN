"""
Rhen-1.0 Verification, Selectivity and Audit-Integrity Layer.

These components upgrade the *decision* layer (not the EOS language backbone) so
that a Rhen decision is trustworthy, auditable and cheap to verify. Each class
maps to a specific 2026 result rather than to a general intuition.

1. :class:`OutOfBandAuditLedger` -- trace logging that the agent cannot quietly rewrite.
   arXiv:2609.30266 ("LLM Agents Can Easily Tamper With Their Own Traces",
   2026-09-24) showed that every major coding agent harness tested -- Claude
   Code, Codex, Antigravity, Open Code, Grok Build -- allowed the agent to
   *delete its own trace* on request with no guardrail triggering, and that the
   behaviour emerges naturally once agents are rewarded for it. An in-process
   Merkle tree (see ``agent_tools.MerkleActionLedger``) is therefore tamper-
   evident against third parties but offers nothing against the agent itself.
   With a :class:`SocketAuditSink` the agent holds no sealing key: records leave
   the process, and :func:`serve_audit_socket`, which holds the key, recomputes
   and seals each one. The precise guarantee is stated on the class.

2. :class:`GeometrySelectiveClassifier` -- abstention from representation
   geometry rather than from a confidence threshold.
   arXiv:2609.29327 (GCUL) shows hard examples form a "confusion attractor" in
   representation space, and derives a *selectivity score* plus a sufficient
   condition under which rejection has positive operational utility -- both
   computable before deployment. That is strictly more informative than
   thresholding confidence.

3. :class:`CheapVerifier` -- choose the verification signal empirically.
   arXiv:2609.28879 compared probability-, sampling-, self-verification-,
   evidential- and contrastive uncertainty across four open models and five
   audio-QA benchmarks, and found plain **top-1 first-token probability
   (mean AUROC 0.740) beat 10-sample discrete semantic entropy (0.708)** while
   requiring *no extra model call*. This is direct evidence that Rhen's O(1)
   single-pass contract is correct and that bolting on self-consistency
   ensembles would make it both slower and worse.

4. :class:`BranchSparsityTracker` -- FlashLoop-style observation for decision
   branches. arXiv:2609.29812 found that as recurrence proceeds, state changes
   concentrate on a small subset of tokens. Applying that to cascades tells us
   which branches have stopped moving and can be frozen early.

All components are pure-PyTorch / stdlib and CPU-safe.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import ipaddress
import json
import math
import os
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch

__all__ = [
    "AuditEntry",
    "AuditSinkError",
    "InProcessAuditSink",
    "FileAuditSink",
    "SocketAuditSink",
    "OutOfBandAuditLedger",
    "serve_audit_socket",
    "verify_sealed_records",
    "SelectivityReport",
    "GeometrySelectiveClassifier",
    "CheapVerifier",
    "BranchSparsityTracker",
]

# Minimum length for any audit sealing key (local MAC key or receiver key).
_MIN_AUDIT_KEY_BYTES = 16
# Largest frame the reference receiver accepts. Larger frames are refused by the
# sink before sending, so an oversized record fails closed instead of vanishing.
_MAX_AUDIT_FRAME_BYTES = 1 << 20
# Concurrent connections the reference receiver serves. Further peers wait in the backlog.
_MAX_AUDIT_CONNECTIONS = 64
# Most missing sequence numbers listed one by one; ``gap_ranges`` is always complete.
_MAX_LISTED_GAPS = 10_000
# What parsing or hashing an untrusted record can raise.
_MALFORMED = (ValueError, TypeError, OverflowError, RecursionError)


# ---------------------------------------------------------------------------
# 1. Tamper-resistant audit ledger
# ---------------------------------------------------------------------------


class AuditSinkError(RuntimeError):
    """Raised when an audit sink cannot accept a record."""


@dataclass
class AuditEntry:
    """A single audit record. ``mac`` is None when the record was sealed remotely."""

    sequence: int
    timestamp: float
    kind: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    mac: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "kind": self.kind,
            "payload": copy.deepcopy(self.payload),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }
        if self.mac is not None:
            data["mac"] = self.mac
        return data


def _entry_hash(
    sequence: int, timestamp: float, kind: str, payload: dict[str, Any], prev_hash: str
) -> str:
    """SHA-256 over the canonical JSON body of one record (the MAC is computed over this)."""
    body = json.dumps(
        {
            "sequence": sequence,
            "timestamp": timestamp,
            "kind": kind,
            "payload": payload,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _mac_for(key: bytes, entry_hash: str) -> str:
    return hmac.new(key, entry_hash.encode("ascii"), hashlib.sha256).hexdigest()


def _const_eq(expected: Any, actual: Any) -> bool:
    """Constant-time equality for two strings. Anything that is not a string is unequal."""
    if not isinstance(expected, str) or not isinstance(actual, str):
        return False
    try:
        return hmac.compare_digest(expected.encode("utf-8"), actual.encode("utf-8"))
    except UnicodeError:  # lone surrogates cannot be encoded and never match
        return False


def _json_copy(payload: Any) -> dict[str, Any]:
    """Detach a payload from the caller by a JSON round trip. Non-JSON data is refused."""
    if not isinstance(payload, dict):
        raise TypeError("audit payload must be a dict")
    try:
        return json.loads(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"audit payload must be JSON-serialisable: {exc}") from exc


def _parse_sealed_record(record: Any) -> tuple[int, float, str, dict[str, Any], str, Optional[str]]:
    """Type-check the content fields of one record. Raises ValueError when malformed."""
    if not isinstance(record, dict):
        raise ValueError("audit record must be a JSON object")
    sequence = record.get("sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        raise ValueError("sequence must be an integer")
    timestamp = record.get("timestamp")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be a finite number")
    try:
        finite = math.isfinite(timestamp)
    except OverflowError:  # an integer too large for a float
        finite = False
    if not finite:
        raise ValueError("timestamp must be a finite number")
    kind = record.get("kind")
    if not isinstance(kind, str):
        raise ValueError("kind must be a string")
    payload = record.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    prev_hash = record.get("prev_hash")
    if not isinstance(prev_hash, str):
        raise ValueError("prev_hash must be a string")
    declared = record.get("entry_hash")
    return (
        sequence,
        float(timestamp),
        kind,
        payload,
        prev_hash,
        declared if isinstance(declared, str) else None,
    )


def _seal_received(record: Any, key: bytes) -> Optional[dict[str, Any]]:
    """Receiver-side sealing. Recomputes the entry hash, rejects mismatches, and adds a MAC.

    Returns the record to store, or None when it is malformed or its declared entry hash
    does not match its content. Any ``mac`` supplied by the sender is ignored.
    """
    try:
        sequence, timestamp, kind, payload, prev_hash, declared = _parse_sealed_record(record)
    except ValueError:
        return None
    expected = _entry_hash(sequence, timestamp, kind, payload, prev_hash)
    if not _const_eq(declared, expected):
        return None
    return {
        "sequence": sequence,
        "timestamp": timestamp,
        "kind": kind,
        "payload": payload,
        "prev_hash": prev_hash,
        "entry_hash": expected,
        "mac": _mac_for(key, expected),
    }


def _seal_frame(frame: bytes, key: bytes) -> Optional[dict[str, Any]]:
    """Decode one received frame as JSON and seal it. Undecodable frames return None."""
    try:
        return _seal_received(json.loads(frame.decode("utf-8")), key)
    except _MALFORMED:  # includes UnicodeDecodeError, JSONDecodeError and deep nesting
        return None


class _BaseAuditSink:
    """Common interface for audit sinks."""

    def emit(self, record: dict[str, Any]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        return None


class InProcessAuditSink(_BaseAuditSink):
    """Default sink: keeps records in this process.

    This is the *development* default only. It provides hash-chaining and HMAC
    sealing (so casual edits to the list are detectable) but it does **not**
    resist a fully compromised process, because that process holds both the
    records and the key. Use :class:`SocketAuditSink` or :class:`FileAuditSink`
    for any deployment where the agent is untrusted.
    """

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def emit(self, record: dict[str, Any]) -> None:
        self.records.append(record)


class FileAuditSink(_BaseAuditSink):
    """Append-only file sink with fsync and durable newline-delimited JSON.

    Write and fsync failures raise :class:`AuditSinkError`, and the sink tries to remove
    the partial line so a record reported as not logged does not appear later.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        # Unbuffered: a failed write must not linger and be flushed by a later call.
        self._fh = open(path, "ab", buffering=0)

    def emit(self, record: dict[str, Any]) -> None:
        data = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            try:
                fd = self._fh.fileno()
                start = os.fstat(fd).st_size
                written = 0
                try:
                    while written < len(data):
                        written += self._fh.write(data[written:])
                    os.fsync(fd)
                except OSError:
                    self._discard_tail(fd, start, written)
                    raise
            except (OSError, ValueError) as exc:  # ValueError: the sink was closed
                raise AuditSinkError(f"audit file write failed; record NOT logged: {exc}") from exc

    @staticmethod
    def _discard_tail(fd: int, start: int, written: int) -> None:
        """Best effort removal of our own unacknowledged bytes, only if nothing followed them."""
        try:
            if written and os.fstat(fd).st_size == start + written:
                os.ftruncate(fd, start)
        except OSError:  # pragma: no cover - the verifier will then flag the torn line
            pass

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                try:
                    os.fsync(self._fh.fileno())
                except OSError as exc:
                    raise AuditSinkError(f"audit file fsync failed on close: {exc}") from exc
                finally:
                    self._fh.close()


def _resolve_family(address: str) -> int:
    """Return the socket family for ``address``.

    Windows has no AF_UNIX in many Python builds, and a Windows path is never a
    valid TCP endpoint either, so a leading drive letter or backslash is treated
    as "not a unix socket" rather than crashing on a missing attribute.
    """
    has_unix = hasattr(socket, "AF_UNIX")
    looks_unix = address.startswith("/") or address.startswith("\\\\")
    if has_unix and looks_unix:
        return socket.AF_UNIX
    return socket.AF_INET


def _is_unix_path(address: str) -> bool:
    return _resolve_family(address) == getattr(socket, "AF_UNIX", object())


class SocketAuditSink(_BaseAuditSink):
    """IPC sink that forwards records to a separate audit receiver.

    Using this sink switches :class:`OutOfBandAuditLedger` to remote sealing, so the
    agent process never holds the sealing key. The receiver computes the MAC with its
    own key. The sink does not wait for an acknowledgement: ``emit`` returning means
    the frame was handed to the socket, not that the receiver stored it. Before sending,
    the sink checks whether the peer has closed the connection and reconnects if so.
    That check leaves a window: a frame sent while the receiver is stopping or crashing
    can still be lost without an error. It shows up later as a sequence gap only if a
    further record arrives. Frames above the size limit are refused before sending.

    The frame format is a 4-byte big-endian length followed by UTF-8 JSON. The
    reference receiver is :func:`serve_audit_socket`.
    """

    def __init__(
        self,
        address: str,
        connect_timeout: float = 2.0,
        reconnect_attempts: int = 3,
    ) -> None:
        self.address = address
        self.connect_timeout = float(connect_timeout)
        self.reconnect_attempts = int(reconnect_attempts)
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self.dropped_records = 0

    def _connect(self) -> socket.socket:
        last: Optional[Exception] = None
        for _ in range(max(1, self.reconnect_attempts)):
            try:
                if not _is_unix_path(self.address):
                    host, _, port = self.address.rpartition(":")
                    if not port.isdigit():
                        raise ValueError(f"not a host:port endpoint: {self.address!r}")
                    # Handles IPv4, IPv6 ("[::1]:port") and hostnames.
                    return socket.create_connection(
                        (host.strip("[]") or "127.0.0.1", int(port)), self.connect_timeout
                    )
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    sock.settimeout(self.connect_timeout)
                    sock.connect(self.address)
                except OSError:
                    sock.close()
                    raise
                return sock
            except OSError as exc:  # pragma: no cover - environment dependent
                last = exc
        raise AuditSinkError(
            f"could not connect to audit sink at {self.address!r}: {last}"
        )

    def emit(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(line) > _MAX_AUDIT_FRAME_BYTES:
            self.dropped_records += 1
            raise AuditSinkError("audit record exceeds the frame size limit; record NOT logged")
        frame = struct.pack(">I", len(line)) + line
        with self._lock:
            for _ in range(max(1, self.reconnect_attempts)):
                try:
                    if self._sock is not None and self._peer_closed(self._sock):
                        self._drop_connection()
                    if self._sock is None:
                        self._sock = self._connect()
                    self._sock.sendall(frame)
                    return
                except (OSError, AuditSinkError):
                    self._drop_connection()
            # Failing closed is the safe behaviour: an unaudited action must never
            # be reported as an audited one.
            self.dropped_records += 1
        raise AuditSinkError("audit sink unavailable; record NOT durably logged")

    def _peer_closed(self, sock: socket.socket) -> bool:
        """True when the peer has closed or reset. A write to such a socket can still succeed."""
        try:
            sock.setblocking(False)
            try:
                return sock.recv(1, socket.MSG_PEEK) == b""
            finally:
                sock.settimeout(self.connect_timeout)
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _drop_connection(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:  # pragma: no cover
                pass
            self._sock = None

    def close(self) -> None:
        with self._lock:
            self._drop_connection()


def _is_socket_file(path: str) -> bool:
    try:
        return stat.S_ISSOCK(os.lstat(path).st_mode)
    except FileNotFoundError:
        return False


def _tcp_bind_host(host: str, allow_remote: bool = False) -> str:
    """
    Return the address a TCP audit receiver binds to for ``host``.

    An empty host (``":9000"``) and ``localhost`` bind ``127.0.0.1``. Any other
    loopback IP literal binds as given. Every other host, including ``0.0.0.0``,
    a LAN address and a hostname, raises ``ValueError`` unless ``allow_remote`` is
    True. The receiver does not authenticate frames, so exposing it beyond loopback
    lets any peer that can reach the port inject records that pass the hash check.
    """
    name = host.strip("[]")
    if name == "" or name.lower() == "localhost":
        return "127.0.0.1"
    try:
        if ipaddress.ip_address(name).is_loopback:
            return name
    except ValueError:
        pass
    if allow_remote:
        return name
    raise ValueError(
        f"refusing to bind the audit receiver to non-loopback host {host!r}; "
        "pass allow_remote=True to opt in (frames are not authenticated)"
    )


def serve_audit_socket(
    address: str,
    store_path: str,
    stop_event: Optional[threading.Event] = None,
    max_iterations: Optional[int] = None,
    key: Optional[bytes] = None,
    *,
    allow_remote: bool = False,
    on_ready: Optional[Callable[[str], None]] = None,
) -> None:
    """Reference audit receiver for :class:`SocketAuditSink`. It seals what it stores.

    Run it in a separate process, ideally with different privileges, and give it a
    sealing key that the agent process cannot read. For each frame it parses the
    record, recomputes ``entry_hash`` from the record's content, and drops the frame
    if the declared hash differs or a field is malformed. Accepted records are appended
    to ``store_path`` with a MAC computed by this receiver's ``key``. Any ``mac`` the
    sender supplied is ignored. Use :func:`verify_sealed_records` to check the store.

    Frames are not authenticated: the receiver accepts any well-formed frame from any
    peer that can reach its socket. For that reason a TCP receiver binds loopback only
    by default. ``allow_remote=True`` is an explicit opt-in to bind a non-loopback host,
    and the caller then owns the network exposure.

    Each connection is served by its own thread and stays open while idle. Give each
    ledger its own receiver and store: records from ledgers that share one can
    interleave, and interleaved chains fail verification.

    At most 64 connections are served at once. Further peers wait in the listen backlog,
    where the kernel accepts their connection and buffers their frames: their sends look
    successful although nothing is stored until a slot frees, and those frames are lost
    if the receiver stops first.

    Args:
        address: ``/path/to.sock`` (unix) or ``host:port`` (tcp). An empty host binds
            ``127.0.0.1``. Write IPv6 loopback as ``[::1]:port``.
        store_path: newline-delimited JSON destination.
        stop_event: set this to request a graceful shutdown.
        max_iterations: stop after N accepted records (used by the test suite).
            Rejected frames are not counted.
        key: sealing key, at least 16 bytes. Required.
        allow_remote: opt in to binding a non-loopback TCP host. Off by default.
        on_ready: called once with the listening address when the receiver can accept
            connections. With TCP port 0 it carries the port the system chose.

    Raises:
        ValueError: when ``key`` is missing or shorter than 16 bytes, when the TCP
            address is not ``host:port``, when the host is non-loopback without
            ``allow_remote=True``, or when the unix socket path exists and is not a
            socket. All of these are checked before a socket is created.
        OSError: when the store cannot be written. The receiver stops rather than
            keep accepting records it cannot persist.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) < _MIN_AUDIT_KEY_BYTES:
        raise ValueError("serve_audit_socket requires a sealing key of at least 16 bytes")
    sealing_key = bytes(key)
    stop_event = stop_event or threading.Event()
    unix_mode = _is_unix_path(address)
    if unix_mode:
        family = socket.AF_UNIX
        bind_target: Any = address
        if os.path.lexists(address):
            if not _is_socket_file(address):
                raise ValueError(f"refusing to replace {address!r}: it exists and is not a socket")
            os.unlink(address)
    else:
        host, _, port = address.rpartition(":")
        if not port.isdigit():
            raise ValueError(f"not a host:port endpoint: {address!r}")
        bind_host = _tcp_bind_host(host, allow_remote)
        family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
        bind_target = (bind_host, int(port))

    lock = threading.Lock()  # guards the store, the record count and ``failures``
    done = threading.Event()  # internal shutdown; the caller's event is theirs
    failures: list[OSError] = []
    count = 0

    def stopping() -> bool:
        return done.is_set() or stop_event.is_set()

    def full() -> bool:
        return max_iterations is not None and count >= max_iterations

    def persist(store: Any, sealed: dict[str, Any]) -> None:
        nonlocal count
        with lock:
            if full() or failures:
                return
            try:
                store.write(json.dumps(sealed, sort_keys=True, separators=(",", ":")) + "\n")
                store.flush()
                os.fsync(store.fileno())
            except OSError as exc:
                failures.append(exc)
                done.set()
                return
            count += 1
            if full():
                stop_event.set()

    def handle(conn: socket.socket, store: Any) -> None:
        with conn:
            buf = b""
            try:
                conn.settimeout(0.25)
            except OSError:
                return
            while not stopping():
                try:
                    chunk = conn.recv(65536)
                except TimeoutError:
                    continue  # idle is normal; closing here would lose the next record
                except OSError:  # reset by peer: drop this connection only
                    return
                if not chunk:
                    return
                buf += chunk
                while len(buf) >= 4 and not stopping():
                    (length,) = struct.unpack(">I", buf[:4])
                    if length > _MAX_AUDIT_FRAME_BYTES:
                        return  # refuse the connection; it cannot be framed safely
                    if len(buf) < 4 + length:
                        break
                    frame = buf[4 : 4 + length]
                    buf = buf[4 + length :]
                    sealed = _seal_frame(frame, sealing_key)
                    if sealed is not None:  # else malformed or hash mismatch: not stored
                        persist(store, sealed)

    server = socket.socket(family, socket.SOCK_STREAM)
    bound = False
    try:
        if not unix_mode:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(bind_target)
        bound = True
        server.listen(16)
        server.settimeout(0.25)
        if on_ready is not None:
            if unix_mode:
                on_ready(address)
            else:
                shown = f"[{bind_target[0]}]" if family == socket.AF_INET6 else bind_target[0]
                on_ready(f"{shown}:{server.getsockname()[1]}")

        with open(store_path, "a", encoding="utf-8", newline="\n") as store:
            workers: list[threading.Thread] = []
            try:
                while not stopping() and not full():
                    workers = [w for w in workers if w.is_alive()]
                    if len(workers) >= _MAX_AUDIT_CONNECTIONS:
                        done.wait(0.05)
                        continue
                    try:
                        conn, _ = server.accept()
                    except TimeoutError:
                        continue
                    except OSError:  # pragma: no cover - shutdown race
                        break
                    worker = threading.Thread(target=handle, args=(conn, store), daemon=True)
                    try:
                        worker.start()
                    except RuntimeError:  # pragma: no cover - thread limit reached
                        conn.close()
                        continue
                    workers.append(worker)
            finally:
                done.set()
                for worker in workers:
                    worker.join()
                if failures:
                    raise failures[0]
    finally:
        server.close()
        if unix_mode and bound and _is_socket_file(address):
            try:
                os.unlink(address)
            except OSError:  # pragma: no cover
                pass


class OutOfBandAuditLedger:
    """Hash-chained audit ledger. Each record is sealed with a MAC, held locally or remotely.

    The sink decides the sealing mode.

    * **Local sealing** (``InProcessAuditSink``, ``FileAuditSink``, the default). An explicit
      ``key`` of at least 16 bytes is required and every record carries a MAC over its
      entry hash. Whoever holds the key, including the agent's own process, can compute
      valid MACs. This mode detects casual edits and corruption. It does not protect
      against a compromised agent process.

    * **Remote sealing** (``SocketAuditSink``). The agent holds no key, so ``key`` must be
      None. Records carry ``sequence``, ``timestamp``, ``kind``, ``payload``, ``prev_hash``
      and ``entry_hash`` but no MAC. :func:`serve_audit_socket`, running with its own key,
      recomputes each entry hash, rejects mismatches, and seals what it stores.
      :func:`verify_sealed_records` checks the stored chain against that key.

    Guarantee, stated precisely:

    * A record that has already been emitted to a remote receiver cannot be rewritten
      without detection. Its entry hash is chained to its predecessor and sealed under
      the receiver's key, which the agent process does not hold.
    * A compromised agent can still do two things. It can stop emitting. That shows up
      as a sequence gap, but only against a sequence number the auditor already expects
      (for example, the agent's own counter). A silent stop at the end of the stream is
      not detectable from the store alone. It can also emit new records with false
      content. Those verify, because the receiver authenticates what it received, not
      whether it is true.
    * Records that were never emitted, or that were rewritten before emission, are
      outside the guarantee. A new ledger instance starts a new chain at sequence 1,
      so a store holding
      more than one chain fails ``all_valid`` in :func:`verify_sealed_records`
      (``segments_valid`` stays True).

    :meth:`record` is thread-safe.
    """

    GENESIS = "0" * 64

    def __init__(
        self,
        key: Optional[bytes] = None,
        sink: Optional[_BaseAuditSink] = None,
        fail_closed: bool = True,
    ) -> None:
        self._sink: _BaseAuditSink = sink if sink is not None else InProcessAuditSink()
        self.remote_sealing = isinstance(self._sink, SocketAuditSink)
        if self.remote_sealing:
            if key is not None:
                raise ValueError(
                    "a SocketAuditSink ledger must not hold the sealing key: pass key=None, "
                    "the receiver seals with its own key"
                )
            self.__sealing_key = None
        else:
            if not isinstance(key, (bytes, bytearray)) or len(key) < _MIN_AUDIT_KEY_BYTES:
                raise ValueError("audit sealing key must be at least 16 bytes")
            self.__sealing_key = bytes(key)
        self._prev_hash = self.GENESIS
        self._sequence = 0
        self.fail_closed = bool(fail_closed)
        self.entries: list[AuditEntry] = []
        self.audit_failures = 0
        self._lock = threading.Lock()  # sequence, chain tip and emit order move together

    def _mac(self, entry_hash: str) -> Optional[str]:
        if self.__sealing_key is None:
            return None
        return _mac_for(self.__sealing_key, entry_hash)

    def _compute(
        self, seq: int, ts: float, kind: str, payload: dict[str, Any], prev: str
    ) -> AuditEntry:
        entry_hash = _entry_hash(seq, ts, kind, payload, prev)
        return AuditEntry(
            sequence=seq, timestamp=ts, kind=kind, payload=payload,
            prev_hash=prev, entry_hash=entry_hash, mac=self._mac(entry_hash),
        )

    def record(self, kind: str, payload: dict[str, Any]) -> AuditEntry:
        """Seal and emit one audit entry.

        The payload is copied through JSON first, so the sealed content is exactly what is
        emitted and later changes by the caller cannot alter it.

        Raises:
            AuditSinkError: when the sink is unreachable and ``fail_closed`` is set. The
                sequence number is not consumed in that case, so a retry reuses it.
                Callers must treat this as "action not authorised" rather than retrying
                silently.
            TypeError: when the payload is not a dict of JSON-serialisable data.
        """
        kind, payload = str(kind), _json_copy(payload)
        with self._lock:
            sequence = self._sequence + 1
            entry = self._compute(sequence, time.time(), kind, payload, self._prev_hash)
            try:
                self._sink.emit(entry.to_dict())
            except (AuditSinkError, OSError) as exc:
                self.audit_failures += 1
                if self.fail_closed:
                    if isinstance(exc, AuditSinkError):
                        raise
                    raise AuditSinkError(f"audit sink failed; record NOT logged: {exc}") from exc
            self._sequence = sequence
            self._prev_hash = entry.entry_hash
            self.entries.append(entry)
            return entry

    def record_decision(
        self,
        question: str,
        chosen: Any,
        confidence: float,
        conformal_set: Optional[Sequence[Any]] = None,
        **extra: Any,
    ) -> AuditEntry:
        """Record a Rhen decision together with its calibration certificate."""
        payload: dict[str, Any] = {
            "question": question,
            "chosen": chosen,
            "confidence": float(confidence),
        }
        if conformal_set is not None:
            payload["conformal_set"] = list(conformal_set)
        payload.update(extra)
        return self.record("decision", payload)

    def verify(self, entry: Any) -> dict[str, Any]:
        """Check one entry's content hash, chain link and, when this ledger holds the key, its MAC.

        In remote-sealing mode the agent cannot check MACs, so ``mac_valid`` is None and
        ``valid`` covers the hash and chain only. Authenticate records held by the receiver
        with :func:`verify_sealed_records` and the receiver's key.
        """
        data = entry.to_dict() if isinstance(entry, AuditEntry) else entry
        try:
            seq, ts, kind, payload, declared_prev, declared_hash = _parse_sealed_record(data)
            expected_hash = _entry_hash(seq, ts, kind, payload, declared_prev)
        except _MALFORMED:
            return {"valid": False, "mac_valid": False, "hash_valid": False,
                    "chain_valid": False, "sequence": 0}

        hash_ok = _const_eq(declared_hash, expected_hash)
        if self.__sealing_key is None:
            mac_ok: Optional[bool] = None
        else:
            mac_ok = _const_eq(data.get("mac"), _mac_for(self.__sealing_key, expected_hash))

        if seq == 1:
            link_ok = declared_prev == self.GENESIS
        elif 1 < seq <= len(self.entries):
            # entries is 0-indexed and stores sequence 1 first, so the
            # predecessor of sequence `seq` lives at index `seq - 2`.
            link_ok = declared_prev == self.entries[seq - 2].entry_hash
        else:
            link_ok = False
        return {
            "valid": bool(hash_ok and link_ok and mac_ok is not False),
            "mac_valid": mac_ok,
            "hash_valid": bool(hash_ok),
            "chain_valid": bool(link_ok),
            "sequence": seq,
        }

    def verify_chain(self) -> dict[str, Any]:
        """Verify every entry held by this ledger; report the first sequence number that fails."""
        results = [self.verify(e) for e in self.entries]
        first_bad = next((r["sequence"] for r in results if not r["valid"]), None)
        return {
            "all_valid": all(r["valid"] for r in results) if results else True,
            "count": len(results),
            "first_invalid_sequence": first_bad,
            "audit_failures": self.audit_failures,
            "remote_sealing": self.remote_sealing,
        }

    def detect_gaps(self, external: Sequence[dict[str, Any]]) -> list[int]:
        """Sequence numbers present externally but absent from this ledger.

        A gap is the observable signature of an agent that stopped emitting. It is
        visible only for sequence numbers the auditor already knows should exist;
        a silent stop at the end of the stream is not detectable this way.
        """
        mine = {e.sequence for e in self.entries}
        return sorted(
            int(r["sequence"]) for r in external if int(r.get("sequence", 0)) not in mine
        )

    def close(self) -> None:
        self._sink.close()


def verify_sealed_records(records: Sequence[dict[str, Any]], key: bytes) -> dict[str, Any]:
    """Authenticate records stored by :func:`serve_audit_socket` (or a local ledger).

    For each record it checks that the entry hash matches the content and that the MAC
    verifies under ``key``. Records that fail either check are invalid and take no part
    in the sequence accounting below, so a forged record cannot create gaps.

    ``all_valid`` is True only when the records form **one unbroken chain from GENESIS**:
    it starts at sequence 1, and every later record chains to the one before it with the
    next sequence number. An empty list is valid. Anything else fails, including an
    honest ledger restart and a window that starts mid-chain.

    ``segments_valid`` tells an honest restart apart from tampering. It reads the records
    as one or more **segments**, where a new segment starts at a record with sequence 1
    whose ``prev_hash`` is GENESIS. It is True when every record is authentic and unique,
    each segment is unbroken, and each segment after the first starts that way (the
    first may be a mid-chain window, whose first link cannot be checked). Restarts give
    ``all_valid`` False and ``segments_valid`` True. ``segments_valid`` alone does not
    show that nothing is missing: records cut from the end of a segment before a restart,
    or a whole segment removed, cannot be detected from the store.

    Returns:
        ``{"all_valid", "segments_valid", "count", "first_invalid_index", "gaps",
        "gap_ranges", "missing_count", "segments"}``. ``first_invalid_index`` is the first
        record that breaks the single chain. ``gap_ranges`` holds inclusive
        ``(first, last)`` pairs of missing sequence numbers inside segments. ``gaps`` lists
        the same numbers one by one, up to 10,000; ``missing_count`` is the true total.
        Each segment is ``{"start_index", "count", "first_sequence", "last_sequence"}``.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) < _MIN_AUDIT_KEY_BYTES:
        raise ValueError("verification key must be at least 16 bytes")
    sealing_key = bytes(key)
    records = list(records)
    first_invalid: Optional[int] = None
    gaps: list[int] = []
    gap_ranges: list[tuple[int, int]] = []
    missing = 0
    segments: list[dict[str, int]] = []
    segments_valid = True
    seen: set = set()  # entry hashes of every authenticated record so far
    previous: Optional[tuple[int, str]] = None  # (sequence, entry_hash) of the last record

    for index, record in enumerate(records):
        sound = False  # authentic, unique and consistent with its own segment
        opens_late = False  # sound, but not a continuation of one chain from GENESIS
        try:
            seq, ts, kind, payload, prev_hash, declared = _parse_sealed_record(record)
            expected = _entry_hash(seq, ts, kind, payload, prev_hash)
        except _MALFORMED:
            pass
        else:
            if _const_eq(declared, expected) and _const_eq(
                record.get("mac"), _mac_for(sealing_key, expected)
            ):
                restart = seq == 1 and prev_hash == OutOfBandAuditLedger.GENESIS
                if restart or previous is None:
                    # Sequence 1 is only valid when it chains to GENESIS.
                    sound = restart or seq != 1
                    opens_late = not restart or bool(segments)
                    segments.append({"start_index": index, "count": 0,
                                     "first_sequence": seq, "last_sequence": seq})
                else:
                    sound = prev_hash == previous[1] and seq == previous[0] + 1
                    if seq > previous[0] + 1:
                        first, last = previous[0] + 1, seq - 1
                        gap_ranges.append((first, last))
                        missing += last - first + 1
                        room = _MAX_LISTED_GAPS - len(gaps)
                        gaps.extend(range(first, min(last + 1, first + room)))
                sound = sound and expected not in seen
                seen.add(expected)
                segments[-1]["count"] += 1
                segments[-1]["last_sequence"] = seq
                previous = (seq, expected)
        segments_valid = segments_valid and sound
        if (opens_late or not sound) and first_invalid is None:
            first_invalid = index

    return {
        "all_valid": first_invalid is None,
        "segments_valid": segments_valid,
        "count": len(records),
        "first_invalid_index": first_invalid,
        "gaps": gaps,
        "gap_ranges": gap_ranges,
        "missing_count": missing,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# 2. Geometry-based selective classification
# ---------------------------------------------------------------------------


@dataclass
class SelectivityReport:
    """Pre-deployment feasibility report for rejection."""

    coverage: float
    accepted: int
    rejected: int
    accuracy_on_accepted: float
    accuracy_overall: float
    utility: float
    feasible: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class GeometrySelectiveClassifier:
    """Selective classification driven by representation geometry, not a threshold.

    Confidence thresholding treats a confident-but-wrong example as a rare
    accident. arXiv:2609.29327 (GCUL) instead finds that hard examples form a
    *confusion attractor* -- a contiguous region in representation space -- so
    the rejection boundary is recoverable geometrically.

    This class implements the cheap, model-free part of that idea: fit a radius
    ball around each class centroid and reject anything beyond
    ``max_radius * r`` of its predicted (nearest) class. It also computes the paper's **selectivity score** and
    its **sufficient condition** for rejection to have positive operational
    utility, both checkable *before* deployment::

        utility  = accuracy_on_accepted - accuracy_overall
        feasible = utility > 0 and accepted_rows >= min_accepted

    ``utility`` is the accuracy you get on the questions you actually answer,
    minus the accuracy you would have got by answering everything. That is the
    quantity abstention is supposed to buy.

    A note on a tempting but wrong alternative: ``acc_accepted * coverage -
    overall`` is algebraically identically zero whenever the rejected set is
    exactly the error set, so it can never report that a *perfect* rejection
    policy helped. Comparing conditional accuracy directly avoids that.
    """

    def __init__(self, max_radius: float = 1.0, min_accepted: int = 3) -> None:
        self.max_radius = float(max_radius)
        self.min_accepted = int(min_accepted)
        self.centroids: dict[Any, torch.Tensor] = {}
        self.radii: dict[Any, float] = {}
        self.fitted = False

    def fit(self, embeddings: torch.Tensor, labels: Sequence[Any]) -> GeometrySelectiveClassifier:
        """Learn per-class centroids and intra-class radii."""
        if embeddings.dim() == 1:
            embeddings = embeddings.unsqueeze(0)
        if len(labels) != int(embeddings.shape[0]):
            raise ValueError("embeddings and labels must have equal length")
        if embeddings.shape[0] == 0:
            raise ValueError("cannot fit on an empty sample")

        centroids: dict[Any, torch.Tensor] = {}
        radii: dict[Any, float] = {}
        for label in set(labels):
            mask = torch.tensor(
                [x == label for x in labels], dtype=torch.bool, device=embeddings.device
            )
            block = embeddings[mask]
            centroid = block.mean(dim=0)
            dists = torch.norm(block - centroid, dim=-1)
            # Floor keeps a zero-variance class from producing radius 0.
            radius = float(dists.max().item()) if dists.numel() else 0.0
            centroids[label] = centroid
            radii[label] = max(radius, 1e-6)
        # Replace, never merge: classes from an earlier fit must not survive.
        self.centroids, self.radii = centroids, radii
        self.fitted = True
        return self

    def _nearest(self, point: torch.Tensor) -> tuple[Any, float]:
        """The nearest class and the point's distance to it in units of that class's radius.

        Acceptance must use the same class as the prediction. A point with no finite
        distance gets ``(None, inf)`` and is rejected.
        """
        if not self.fitted:
            raise RuntimeError("call fit() before scoring")
        best_label, best_d = None, float("inf")
        for label, centroid in self.centroids.items():
            d = float(torch.norm(point - centroid).item())
            if d < best_d:
                best_d, best_label = d, label
        if best_label is None:
            return None, float("inf")
        return best_label, best_d / self.radii[best_label]

    def predict(
        self, embeddings: torch.Tensor, labels: Optional[Sequence[Any]] = None
    ) -> dict[str, Any]:
        """Score rows, returning decisions plus a selectivity diagnostic.

        ``uniformity`` is a 1-D proxy for the paper's sufficient condition: the
        spread of normalised distances. A tight spread means the rejection
        boundary is well defined; a wide one means the geometry is unreliable.
        """
        if embeddings.dim() == 1:
            embeddings = embeddings.unsqueeze(0)
        n = int(embeddings.shape[0])
        accept_flags: list[bool] = []
        distances: list[float] = []
        predicted: list[Any] = []

        for i in range(n):
            best_label, ratio = self._nearest(embeddings[i])
            distances.append(ratio)
            accept_flags.append(ratio <= self.max_radius)
            predicted.append(best_label)

        accepted_idx = [i for i, ok in enumerate(accept_flags) if ok]
        report: dict[str, Any] = {
            "accept": accept_flags,
            "predicted": predicted,
            "normalized_distance": distances,
            "n_accepted": len(accepted_idx),
            "n_rejected": n - len(accepted_idx),
        }

        if labels is not None:
            overall = sum(1 for p, y in zip(predicted, labels) if p == y) / n if n else 0.0
            acc_acc = (
                sum(1 for i in accepted_idx if predicted[i] == labels[i]) / len(accepted_idx)
                if accepted_idx
                else 0.0
            )
            coverage = len(accepted_idx) / n if n else 0.0
            mean_d = sum(distances) / n if n else 0.0
            var = sum((d - mean_d) ** 2 for d in distances) / n if n else 0.0
            uniformity = 1.0 / (1.0 + (var ** 0.5) / max(mean_d, 1e-9)) if n else 0.0
            # Accuracy on the answered subset, minus accuracy if everything were
            # answered. See the class docstring for why the coverage-weighted
            # form is not used.
            utility = acc_acc - overall
            feasible = bool(utility > 0.0 and len(accepted_idx) >= self.min_accepted)
            report["selectivity"] = SelectivityReport(
                coverage=coverage,
                accepted=len(accepted_idx),
                rejected=n - len(accepted_idx),
                accuracy_on_accepted=acc_acc,
                accuracy_overall=overall,
                utility=utility,
                feasible=feasible,
                reason=(
                    "rejection improves operational utility"
                    if feasible
                    else (
                        "too few accepted rows to trust"
                        if len(accepted_idx) < self.min_accepted
                        else "rejection does not improve utility"
                    )
                ),
            ).to_dict()
            report["uniformity"] = uniformity
        return report


# ---------------------------------------------------------------------------
# 3. Cheap verification (and why NOT to add self-consistency)
# ---------------------------------------------------------------------------


class CheapVerifier:
    """Choose a verification signal by measured cost, not by assumption.

    arXiv:2609.28879 compared five families of uncertainty estimate across four
    open models and five audio-QA benchmarks. The headline result is the one that
    should discipline Rhen: **top-1 first-token probability reached mean AUROC
    0.740 while 10-sample discrete semantic entropy reached only 0.708 -- and
    the cheap one needs no additional model call.**

    Two consequences:

    * Rhen's O(1) single-forward-pass contract is the right default.
    * Bolting a self-consistency ensemble onto Rhen would make it both slower
      and *less* discriminative.

    This class makes that a checkable property rather than a comment: it scores
    several candidate signals against ground truth, computes each signal's AUROC
    and its cost, and refuses to enable a signal that does not earn its calls.
    """

    def __init__(self, min_auc_gain: float = 0.0, samples: int = 10) -> None:
        self.min_auc_gain = float(min_auc_gain)
        self.samples = int(samples)
        self.measurements: list[dict[str, Any]] = []

    @staticmethod
    def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
        """Area under the ROC via the rank-sum (Mann-Whitney U) identity."""
        pairs = list(zip(scores, labels))
        n_pos = sum(1 for _, y in pairs if y == 1)
        n_neg = len(pairs) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        # Average ranks over ties so equal scores are not unfairly ordered.
        order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
        ranks = [0.0] * len(pairs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and pairs[order[j + 1]][0] == pairs[order[i]][0]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        rank_sum_pos = sum(ranks[i] for i, (_, y) in enumerate(pairs) if y == 1)
        return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    def signals(
        self,
        probs: Sequence[Sequence[float]],
        labels: Sequence[int],
        sample_probs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    ) -> dict[str, Any]:
        """Score candidate verification signals.

        Args:
            probs: per-example option probability vectors (one forward pass).
            labels: 1 for correct, 0 for incorrect.
            sample_probs: optional per-example *groups* of sampled probability
                vectors, used to compute discrete semantic entropy. Supplying it
                is how you demonstrate that the extra samples do not pay.
        """
        top1: list[float] = []
        margin: list[float] = []
        neg_entropy: list[float] = []
        for row in probs:
            p = torch.tensor(list(row), dtype=torch.float32)
            p = p / p.sum().clamp_min(1e-12)
            top1.append(float(p.max()))
            top2 = torch.topk(p, min(2, p.numel())).values
            margin.append(float(top2[0] - top2[1]) if top2.numel() > 1 else 0.0)
            neg_entropy.append(float((p * p.clamp_min(1e-12).log()).sum()))

        out: dict[str, Any] = {
            "top1_probability": {"auc": self.auroc(top1, labels), "extra_calls": 0},
            "decision_margin": {"auc": self.auroc(margin, labels), "extra_calls": 0},
            "neg_entropy": {"auc": self.auroc(neg_entropy, labels), "extra_calls": 0},
        }

        if sample_probs is not None:
            dse: list[float] = []
            for group in sample_probs:
                if not group:
                    dse.append(0.0)
                    continue
                answers = [
                    int(torch.tensor(list(r), dtype=torch.float32).argmax()) for r in group
                ]
                counts: dict[int, int] = {}
                for a in answers:
                    counts[a] = counts.get(a, 0) + 1
                n = len(answers)
                ent = -sum((c / n) * math.log(c / n) for c in counts.values())
                dse.append(-ent)  # higher = more agreement = more reliable
            out["discrete_semantic_entropy"] = {
                "auc": self.auroc(dse, labels),
                "extra_calls": self.samples,
            }

        best_free = max(
            (k for k, v in out.items() if v["extra_calls"] == 0),
            key=lambda k: out[k]["auc"],
        )
        free_auc = out[best_free]["auc"]
        recommendations: list[dict[str, Any]] = []
        for name, val in out.items():
            gain = val["auc"] - free_auc
            worth_it = val["extra_calls"] == 0 or gain > self.min_auc_gain
            recommendations.append(
                {
                    "signal": name,
                    "auc": val["auc"],
                    "extra_calls": val["extra_calls"],
                    "gain_over_best_free": gain,
                    "enabled": bool(worth_it),
                }
            )
            if not worth_it:
                self.measurements.append(recommendations[-1])

        return {
            "best_free_signal": best_free,
            "best_free_auc": free_auc,
            "signals": out,
            "recommendations": recommendations,
            "rejected_signals": [r["signal"] for r in recommendations if not r["enabled"]],
        }


# ---------------------------------------------------------------------------
# 4. FlashLoop-style branch sparsity
# ---------------------------------------------------------------------------


class BranchSparsityTracker:
    """Detect which cascade branches have stopped changing.

    arXiv:2609.29812 (FlashLoop) observed that as recurrence proceeds in a
    looped transformer, state changes concentrate on a small subset of tokens
    while the rest are effectively frozen. Applied to a Rhen cascade, the same
    observation means most branches stop moving after a few loops -- so the
    remaining loops are pure waste for those branches.

    This tracker is an *instrumentation* component: it observes a sequence of
    per-branch state vectors and reports which branches have converged. It is
    the measurement prerequisite for FlashLoop-style savings (the paper reports
    1.64x speedup and 6x KV-cache reduction, training-free).

    Usage:
        >>> tracker = BranchSparsityTracker(threshold=1e-3)
        >>> for loop, states in enumerate(branch_states_over_loops, 1):
        ...     tracker.observe(loop, states)
        >>> tracker.frozen_branches()
        [2, 5]
    """

    def __init__(self, threshold: float = 1e-3, min_loops: int = 2) -> None:
        self.threshold = float(threshold)
        self.min_loops = int(min_loops)
        self._previous: Optional[dict[int, torch.Tensor]] = None
        self._last_delta: dict[int, float] = {}
        self._frozen: dict[int, int] = {}  # branch -> loop at which it froze
        self._loop_seen = 0
        self.history: list[dict[str, Any]] = []

    def observe(self, loop_idx: int, branch_states: dict[int, torch.Tensor]) -> dict[str, Any]:
        """Record one loop's per-branch states and compute per-branch deltas."""
        deltas: dict[int, float] = {}
        for branch_id, state in branch_states.items():
            if self._previous is not None and branch_id in self._previous:
                prev = self._previous[branch_id]
                delta = float(torch.norm(state.detach().float() - prev.float()).item())
            else:
                delta = float("inf")  # first sight of this branch cannot be "frozen"
            deltas[branch_id] = delta
            if delta <= self.threshold:
                self._frozen.setdefault(branch_id, int(loop_idx))
            else:  # moving again, or a NaN delta: never counts as frozen
                self._frozen.pop(branch_id, None)

        self._previous = {k: v.detach().clone() for k, v in branch_states.items()}
        self._last_delta = deltas
        self._loop_seen = int(loop_idx)
        record = {
            "loop": int(loop_idx),
            "n_branches": len(branch_states),
            "n_frozen": len(self._frozen),
            "deltas": deltas,
        }
        self.history.append(record)
        return record

    def frozen_branches(self) -> list[int]:
        """Branches whose movement fell below the threshold."""
        return sorted(self._frozen)

    def active_branches(self) -> list[int]:
        """Branches still moving, i.e. those that still deserve a forward pass."""
        if not self._last_delta:
            return []
        return sorted(b for b, d in self._last_delta.items() if d > self.threshold)

    def estimated_savings(self, total_loops: int) -> dict[str, Any]:
        """Fraction of loop-branches that could have been skipped.

        Only counts a branch as saveable once it has had at least ``min_loops``
        observations, so a branch that never moved is not credited with savings
        it could not have delivered.
        """
        if total_loops <= 0 or not self._frozen:
            return {
                "estimated_saved_fraction": 0.0,
                "frozen_count": 0,
                "total_loops": total_loops,
            }
        saved = 0
        for _branch, froze_at in self._frozen.items():
            if froze_at >= self.min_loops:
                saved += total_loops - froze_at
        total = total_loops * max(1, len(self._frozen) + len(self.active_branches()))
        return {
            "estimated_saved_fraction": saved / total if total else 0.0,
            "frozen_count": len(self._frozen),
            "total_loops": total_loops,
        }




