# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent low-latency raw TCP transport for Network Parallelism."""

from __future__ import annotations

import contextlib
import errno
import selectors
import socket
import threading
import time
from collections.abc import Sequence

import torch

from np_core.protocol import (
    HEADER_SIZE,
    NPError,
    OpCode,
    PacketHeader,
    ProtocolError,
    ReqIdMismatchError,
    deserialize_tensors,
    hash_req_id,
    pack_control_header,
    pack_header,
    prepare_forward_buffers,
    unpack_header,
)

DEFAULT_SOCKET_BUFFER_SIZE: int = 4 * 1024 * 1024  # 4 MiB
DEFAULT_TIMEOUT: float = 30.0
DEFAULT_CONNECT_TIMEOUT: float = 10.0


class TransportError(NPError):
    """Raised on TCP connection, framing, or socket I/O failures."""


class ConnectionClosedError(TransportError):
    """Raised when the remote peer closes the TCP connection unexpectedly."""


class TransportTimeoutError(TransportError, TimeoutError):
    """Raised when a socket connect, send, or receive operation times out."""


def parse_address(
    addr: str,
    *,
    allow_ephemeral_port: bool = False,
) -> tuple[str, int]:
    """Parse `'host:port'` or `'[ipv6]:port'` into `(host, port)`."""
    if not isinstance(addr, str) or not addr.strip():
        raise ValueError(
            f"Address must be a non-empty 'host:port' string, got {addr!r}"
        )
    addr = addr.strip()
    if addr.startswith("["):
        bracket_end = addr.find("]")
        if (
            bracket_end == -1
            or bracket_end + 1 >= len(addr)
            or addr[bracket_end + 1] != ":"
        ):
            raise ValueError(f"Invalid IPv6 address format: {addr!r}")
        host = addr[1:bracket_end]
        port_str = addr[bracket_end + 2 :]
    else:
        if addr.count(":") != 1:
            raise ValueError(
                f"Invalid address format {addr!r}; "
                "expected 'host:port' or '[ipv6]:port'"
            )
        host, port_str = addr.split(":", 1)

    if not host:
        raise ValueError(f"Missing host in address: {addr!r}")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port in address {addr!r}") from exc

    min_port = 0 if allow_ephemeral_port else 1
    if not (min_port <= port <= 65535):
        raise ValueError(f"Port must be in [{min_port}, 65535], got {port} in {addr!r}")
    return host, port


def format_address(host: str, port: int) -> str:
    """Format `(host, port)` as `'host:port'` or `'[ipv6]:port'`."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _configure_socket(
    sock: socket.socket,
    *,
    buffer_size: int,
    timeout: float | None,
) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if buffer_size > 0:
        for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            # Gracefully ignore OS buffer caps (e.g. macOS maxsockbuf / Linux rmem_max).
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, opt, buffer_size)
    sock.settimeout(timeout)


def _send_all_buffers(
    sock: socket.socket,
    buffers: Sequence[bytes | bytearray | memoryview],
) -> None:
    pending = [memoryview(b).cast("B") for b in buffers if len(b) > 0]
    if not pending:
        return

    if hasattr(sock, "sendmsg") and len(pending) > 1:
        idx = 0
        offset = 0
        while idx < len(pending):
            iov = [pending[idx][offset:], *pending[idx + 1 :]]
            try:
                sent = sock.sendmsg(iov)
            except InterruptedError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EMSGSIZE, errno.EINVAL):
                    break
                raise
            if sent == 0:
                raise ConnectionClosedError("Socket connection broken during sendmsg")
            remaining = sent
            while remaining > 0 and idx < len(pending):
                cur_avail = len(pending[idx]) - offset
                if remaining < cur_avail:
                    offset += remaining
                    remaining = 0
                else:
                    remaining -= cur_avail
                    idx += 1
                    offset = 0
        if idx >= len(pending):
            return
        # Fallback for remaining tail after EMSGSIZE / EINVAL.
        tail = [pending[idx][offset:], *pending[idx + 1 :]]
        for view in tail:
            sock.sendall(view)
        return

    for view in pending:
        sock.sendall(view)


def _recv_exact_into(
    sock: socket.socket,
    buf: bytearray | memoryview,
    *,
    allow_eof_at_start: bool = False,
) -> bool:
    total = len(buf)
    if total == 0:
        return True
    mv = memoryview(buf)
    offset = 0
    while offset < total:
        try:
            n = sock.recv_into(mv[offset:])
        except InterruptedError:
            continue
        except TimeoutError as exc:
            raise TransportTimeoutError(
                f"Timed out receiving {total} bytes (received {offset} bytes)"
            ) from exc
        except OSError as exc:
            if (
                allow_eof_at_start
                and offset == 0
                and isinstance(exc, (ConnectionResetError, ConnectionAbortedError))
            ):
                return False
            raise TransportError(
                f"Socket error receiving {total} bytes (received {offset}): {exc}"
            ) from exc
        if n == 0:
            if allow_eof_at_start and offset == 0:
                return False
            raise ConnectionClosedError(
                f"Peer closed connection after {offset}/{total} bytes"
            )
        offset += n
    return True


class NPTransport:
    """Persistent raw TCP transport supporting Loopback Proxy and multi-hop chaining.

    - Host (Loopback Proxy): configure both `next_device` (first worker) and
      `listen_addr` (`--host-device` return listener).
    - Middle worker (multi-hop): configure both `listen_addr` and `next_device`.
    - Final worker: configure `listen_addr` and `next_device=host_device`.
    - Client-only (e.g., preflight/ping): configure only `next_device`.
    - Server-only: configure only `listen_addr`.
    """

    def __init__(
        self,
        next_device: str | None = None,
        listen_addr: str | None = None,
        *,
        timeout: float | None = DEFAULT_TIMEOUT,
        connect_timeout: float | None = DEFAULT_CONNECT_TIMEOUT,
        socket_buffer_size: int = DEFAULT_SOCKET_BUFFER_SIZE,
        max_reconnect_attempts: int = 1,
        send_dtype: torch.dtype | None = None,
        recv_dtype: torch.dtype | None = None,
    ) -> None:
        if next_device is None and listen_addr is None:
            raise ValueError("At least one of next_device or listen_addr must be set")
        if max_reconnect_attempts < 0:
            raise ValueError("max_reconnect_attempts must be >= 0")

        self._next_device: str | None = next_device
        self._next_addr: tuple[str, int] | None = (
            parse_address(next_device, allow_ephemeral_port=False)
            if next_device is not None
            else None
        )
        self._listen_addr: str | None = listen_addr
        self._timeout: float | None = timeout
        self._connect_timeout: float | None = connect_timeout
        self._socket_buffer_size: int = socket_buffer_size
        self._max_reconnect_attempts: int = max_reconnect_attempts
        self._send_dtype: torch.dtype | None = send_dtype
        self._recv_dtype: torch.dtype | None = recv_dtype

        self._closed: bool = False
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()

        self._outbound_sock: socket.socket | None = None
        self._server_sock: socket.socket | None = None
        self._bound_addr: tuple[str, int] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._inbound_socks: set[socket.socket] = set()
        self._last_inbound_sock: socket.socket | None = None

        if listen_addr is not None:
            self._start_listener(listen_addr)

    def _start_listener(self, listen_addr: str) -> None:
        host, port = parse_address(listen_addr, allow_ephemeral_port=True)
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
        last_exc: OSError | None = None
        for family, socktype, proto, _, sockaddr in infos:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if self._socket_buffer_size > 0:
                    with contextlib.suppress(OSError):
                        sock.setsockopt(
                            socket.SOL_SOCKET,
                            socket.SO_RCVBUF,
                            self._socket_buffer_size,
                        )
                sock.bind(sockaddr)
                sock.listen(16)
                bound = sock.getsockname()
                self._server_sock = sock
                self._bound_addr = (str(bound[0]), int(bound[1]))
                self._selector = selectors.DefaultSelector()
                self._selector.register(sock, selectors.EVENT_READ)
                return
            except OSError as exc:
                last_exc = exc
                if sock is not None:
                    sock.close()
        raise TransportError(
            f"Failed to bind listener on {listen_addr}: {last_exc}"
        ) from last_exc

    @property
    def next_device(self) -> str | None:
        return self._next_device

    @property
    def listen_addr(self) -> str | None:
        return self._listen_addr

    @property
    def bound_addr(self) -> tuple[str, int] | None:
        return self._bound_addr

    @property
    def bound_address_str(self) -> str | None:
        if self._bound_addr is None:
            return None
        return format_address(self._bound_addr[0], self._bound_addr[1])

    def _ensure_open(self) -> None:
        if self._closed:
            raise TransportError("Transport is closed")

    def _close_outbound_locked(self) -> None:
        if self._outbound_sock is not None:
            with contextlib.suppress(OSError):
                self._outbound_sock.close()
            self._outbound_sock = None

    def _connect_locked(self) -> socket.socket:
        self._ensure_open()
        if self._outbound_sock is not None:
            return self._outbound_sock
        if self._next_addr is None:
            raise TransportError("Cannot send: next_device is not configured")

        host, port = self._next_addr
        try:
            sock = socket.create_connection((host, port), timeout=self._connect_timeout)
        except TimeoutError as exc:
            raise TransportTimeoutError(
                f"Timed out connecting to {self._next_device}"
            ) from exc
        except OSError as exc:
            raise TransportError(
                f"Failed to connect to {self._next_device}: {exc}"
            ) from exc

        _configure_socket(
            sock,
            buffer_size=self._socket_buffer_size,
            timeout=self._timeout,
        )
        self._outbound_sock = sock
        return sock

    def connect(self) -> None:
        """Eagerly establish the persistent outbound TCP connection."""
        with self._send_lock:
            self._connect_locked()

    def _send_with_reconnect_locked(
        self,
        buffers: Sequence[bytes | bytearray | memoryview],
    ) -> None:
        attempts = self._max_reconnect_attempts + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            had_existing = self._outbound_sock is not None
            sock = self._connect_locked()
            try:
                _send_all_buffers(sock, buffers)
                return
            except TimeoutError as exc:
                self._close_outbound_locked()
                raise TransportTimeoutError(
                    f"Timed out sending to {self._next_device}"
                ) from exc
            except (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                ConnectionClosedError,
                OSError,
            ) as exc:
                self._close_outbound_locked()
                last_exc = exc
                if attempt + 1 >= attempts or not had_existing:
                    break
        raise TransportError(
            f"Failed to send packet to {self._next_device}: {last_exc}"
        ) from last_exc

    def send_packet(
        self,
        header: PacketHeader,
        payload: (
            bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview]
        ) = b"",
    ) -> None:
        """Send a raw packet header and payload over the outbound connection."""
        header_bytes = pack_header(header)
        if isinstance(payload, (bytes, bytearray, memoryview)):
            payload_parts: list[bytes | bytearray | memoryview] = (
                [payload] if len(payload) > 0 else []
            )
        else:
            payload_parts = [p for p in payload if len(p) > 0]

        actual_len = sum(len(p) for p in payload_parts)
        expected_len = header.payload_nbytes
        if actual_len != expected_len:
            raise ProtocolError(
                f"Payload length mismatch on send: got {actual_len} bytes, "
                f"expected {expected_len} bytes"
            )

        with self._send_lock:
            self._send_with_reconnect_locked([header_bytes, *payload_parts])

    def send_tensor(
        self,
        req_id: str | int,
        seq_pos: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Send a FORWARD packet with `hidden_states` and optional `residual`."""
        wire_dtype = dtype if dtype is not None else self._send_dtype
        _, header_bytes, kept_tensors, payload_views = prepare_forward_buffers(
            req_id=req_id,
            seq_pos=seq_pos,
            hidden_states=hidden_states,
            residual=residual,
            dtype=wire_dtype,
        )
        try:
            with self._send_lock:
                self._send_with_reconnect_locked([header_bytes, *payload_views])
        finally:
            del kept_tensors

    def send_clear_kv(self, req_id: str | int) -> None:
        """Send a Clear KV Cache (0x02) control packet to `next_device`."""
        header_bytes = pack_control_header(OpCode.CLEAR_KV, req_id)
        with self._send_lock:
            self._send_with_reconnect_locked([header_bytes])

    def ping(self, req_id: str | int = 0) -> float:
        """Send a Ping (0x03) to `next_device` and return RTT in seconds."""
        expected_req_id = hash_req_id(req_id)
        header_bytes = pack_control_header(OpCode.PING, expected_req_id)
        reply_buf = bytearray(HEADER_SIZE)

        with self._send_lock:
            attempts = self._max_reconnect_attempts + 1
            last_exc: Exception | None = None
            for attempt in range(attempts):
                had_existing = self._outbound_sock is not None
                sock = self._connect_locked()
                t0 = time.perf_counter()
                try:
                    _send_all_buffers(sock, [header_bytes])
                    _recv_exact_into(sock, reply_buf, allow_eof_at_start=False)
                    rtt = time.perf_counter() - t0
                    break
                except TransportTimeoutError:
                    self._close_outbound_locked()
                    raise
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    ConnectionClosedError,
                    TransportError,
                    OSError,
                ) as exc:
                    self._close_outbound_locked()
                    last_exc = exc
                    if attempt + 1 >= attempts or not had_existing:
                        raise TransportError(
                            f"Ping to {self._next_device} failed: {exc}"
                        ) from exc
            else:
                raise TransportError(
                    f"Ping to {self._next_device} failed: {last_exc}"
                ) from last_exc

        reply = unpack_header(reply_buf)
        if reply.op_code != OpCode.PING:
            raise ProtocolError(
                f"Expected PING response (0x03), got {reply.op_code.name}"
            )
        if reply.req_id != expected_req_id:
            raise ReqIdMismatchError(
                f"Ping req_id mismatch: expected {expected_req_id}, got {reply.req_id}"
            )
        return rtt

    def _drop_inbound_sock_locked(self, sock: socket.socket) -> None:
        if self._selector is not None:
            with contextlib.suppress(KeyError, ValueError):
                self._selector.unregister(sock)
        self._inbound_socks.discard(sock)
        if self._last_inbound_sock is sock:
            self._last_inbound_sock = None
        with contextlib.suppress(OSError):
            sock.close()

    def _accept_inbound_locked(self) -> None:
        assert self._server_sock is not None
        assert self._selector is not None
        conn, _ = self._server_sock.accept()
        _configure_socket(
            conn,
            buffer_size=self._socket_buffer_size,
            timeout=self._timeout,
        )
        self._inbound_socks.add(conn)
        self._selector.register(conn, selectors.EVENT_READ)

    def _reply_ping_on_sock(self, sock: socket.socket, req_id: int) -> None:
        header_bytes = pack_control_header(OpCode.PING, req_id)
        try:
            _send_all_buffers(sock, [header_bytes])
        except TimeoutError as exc:
            raise TransportTimeoutError("Timed out sending PING reply") from exc
        except OSError as exc:
            raise TransportError(f"Failed to send PING reply: {exc}") from exc

    def reply_ping(self, req_id: int = 0) -> None:
        """Send a Ping (0x03) response back on the most recent inbound connection."""
        with self._recv_lock:
            self._ensure_open()
            sock = self._last_inbound_sock
            if sock is None:
                raise TransportError("No active inbound connection to reply to")
            self._reply_ping_on_sock(sock, req_id)

    def _recv_packet_locked(self) -> tuple[PacketHeader, bytearray]:
        self._ensure_open()
        if self._server_sock is None or self._selector is None:
            raise TransportError("Cannot receive: listen_addr is not configured")

        deadline = (
            time.monotonic() + self._timeout if self._timeout is not None else None
        )
        header_buf = bytearray(HEADER_SIZE)

        while True:
            self._ensure_open()
            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportTimeoutError(
                        f"Timed out waiting for packet on {self.bound_address_str}"
                    )

            try:
                events = self._selector.select(timeout=remaining)
            except InterruptedError:
                continue
            except OSError as exc:
                if self._closed:
                    raise TransportError("Transport is closed") from exc
                raise TransportError(f"Selector error on receive: {exc}") from exc

            if not events:
                raise TransportTimeoutError(
                    f"Timed out waiting for packet on {self.bound_address_str}"
                )

            ready_clients: list[socket.socket] = []
            for key, _ in events:
                fileobj = key.fileobj
                if fileobj is self._server_sock:
                    self._accept_inbound_locked()
                elif isinstance(fileobj, socket.socket):
                    ready_clients.append(fileobj)

            for conn in ready_clients:
                got_header = _recv_exact_into(conn, header_buf, allow_eof_at_start=True)
                if not got_header:
                    self._drop_inbound_sock_locked(conn)
                    continue

                try:
                    header = unpack_header(header_buf)
                except ProtocolError:
                    self._drop_inbound_sock_locked(conn)
                    raise

                payload = bytearray(header.payload_nbytes)
                if header.payload_nbytes > 0:
                    try:
                        _recv_exact_into(conn, payload, allow_eof_at_start=False)
                    except TransportError:
                        self._drop_inbound_sock_locked(conn)
                        raise

                self._last_inbound_sock = conn
                return header, payload

    def recv_packet(self) -> tuple[PacketHeader, bytearray]:
        """Receive the next raw packet `(header, payload)` from `listen_addr`."""
        with self._recv_lock:
            return self._recv_packet_locked()

    def recv_tensor(
        self,
        req_id: str | int | None = None,
        *,
        dtype: torch.dtype | None = None,
        ndim: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Receive a FORWARD packet and return `(hidden_states, residual)`.

        Transparently answers incoming PING packets while waiting for FORWARD.
        """
        expected_req_id = hash_req_id(req_id) if req_id is not None else None
        target_dtype = dtype if dtype is not None else self._recv_dtype

        with self._recv_lock:
            while True:
                header, payload = self._recv_packet_locked()
                if header.op_code == OpCode.PING:
                    assert self._last_inbound_sock is not None
                    self._reply_ping_on_sock(self._last_inbound_sock, header.req_id)
                    continue
                if header.op_code != OpCode.FORWARD:
                    raise ProtocolError(
                        f"Expected FORWARD packet (0x01), got {header.op_code.name}"
                    )
                if expected_req_id is not None and header.req_id != expected_req_id:
                    raise ReqIdMismatchError(
                        f"Received req_id {header.req_id} does not match "
                        f"expected req_id {expected_req_id}"
                    )
                return deserialize_tensors(
                    header,
                    payload,
                    target_dtype=target_dtype,
                    ndim=ndim,
                )

    def close(self) -> None:
        """Close all outbound, inbound, and listening sockets."""
        self._closed = True
        with self._send_lock:
            self._close_outbound_locked()
        with self._recv_lock:
            for sock in list(self._inbound_socks):
                self._drop_inbound_sock_locked(sock)
            self._last_inbound_sock = None
            if self._server_sock is not None:
                if self._selector is not None:
                    with contextlib.suppress(KeyError, ValueError):
                        self._selector.unregister(self._server_sock)
                with contextlib.suppress(OSError):
                    self._server_sock.close()
                self._server_sock = None
            if self._selector is not None:
                with contextlib.suppress(OSError):
                    self._selector.close()
                self._selector = None

    def __enter__(self) -> NPTransport:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
