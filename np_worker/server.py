# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from threading import Event

from np_core import (
    NPError,
    NPTransport,
    OpCode,
    TransportTimeoutError,
    deserialize_tensors,
)

from .backend import WorkerBackend

logger = logging.getLogger(__name__)


def serve(
    backend: WorkerBackend,
    transport: NPTransport,
    *,
    forward_clear: bool,
    stop: Event | None = None,
) -> None:
    """Dispatch packets in receive order through one local decoder backend."""
    logger.info("Listening on %s", transport.bound_address_str)
    while stop is None or not stop.is_set():
        try:
            header, payload = transport.recv_packet()
        except TransportTimeoutError:
            continue
        except NPError as exc:
            logger.warning("Could not receive NP packet: %s", exc)
            continue

        try:
            req_id = header.req_id
            if header.op_code == OpCode.PING:
                transport.reply_ping(req_id)
            elif header.op_code == OpCode.CLEAR_KV:
                backend.clear_kv(req_id)
                if forward_clear:
                    transport.send_clear_kv(req_id)
            else:
                hidden, residual = deserialize_tensors(header, payload)
                hidden, residual = backend.forward(
                    req_id, header.seq_pos, hidden, residual
                )
                transport.send_tensor(req_id, header.seq_pos, hidden, residual)
        except (NPError, RuntimeError, ValueError) as exc:
            logger.warning(
                "NP %s failed for request %d: %s", header.op_code.name, req_id, exc
            )
