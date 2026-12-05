# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from np_core import NPTransport, OpCode
from scripts import np_validate


def run_cli(*args):
    script = Path(np_validate.__file__)
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_plan_split_prints_contiguous_ranges_and_routes(tmp_path):
    model = tmp_path / "test model"
    model.mkdir()
    (model / "config.json").write_text('{"num_hidden_layers": 8}')
    result = run_cli(
        "--mode",
        "plan-split",
        "--model",
        str(model),
        "--host-gib",
        "4",
        "--host-device",
        "127.0.0.1:29501",
        "--worker",
        "127.0.0.1:29502=2",
        "--worker",
        "127.0.0.1:29503=2",
        "--tp",
        "2",
        "--pp",
        "2",
    )
    assert result.returncode == 0, result.stderr
    assert f"vllm serve '{model}'" in result.stdout
    assert "--np-local-layers 0:4 --next-device 127.0.0.1:29502" in result.stdout
    assert "--tensor-parallel-size 2 --pipeline-parallel-size 2" in result.stdout
    assert "--no-enable-prefix-caching" in result.stdout
    assert "--np-local-layers 4:6 --listen 127.0.0.1:29502" in result.stdout
    assert "--next-device 127.0.0.1:29503" in result.stdout
    assert "--np-local-layers 6:8 --listen 127.0.0.1:29503" in result.stdout
    assert result.stdout.rstrip().endswith("--host-device 127.0.0.1:29501")


def test_preflight_pings_worker_and_roundtrips_both_tensor_sizes(capsys):
    with (
        NPTransport(listen_addr="127.0.0.1:0", timeout=5) as worker,
        NPTransport(listen_addr="127.0.0.1:0", timeout=5) as echo,
        NPTransport(listen_addr="127.0.0.1:0") as host,
        ThreadPoolExecutor(max_workers=2) as threads,
    ):

        def ping():
            header, _ = worker.recv_packet()
            assert header.op_code == OpCode.PING
            worker.reply_ping(header.req_id)

        def respond():
            with NPTransport(next_device=host.bound_address_str, timeout=5) as reply:
                for seq_len in (1, 1, 2048, 2048):
                    header, payload = echo.recv_packet()
                    assert header.seq_len == seq_len and header.has_residual
                    reply.send_packet(header, payload)

        pinged = threads.submit(ping)
        echoed = threads.submit(respond)
        # Preflight owns the Host listener, so release the selected port first.
        host_device = host.bound_address_str
        host.close()
        assert (
            np_validate._preflight(
                SimpleNamespace(
                    echo_listen=None,
                    next_device=worker.bound_address_str,
                    ping_only=False,
                    echo_device=echo.bound_address_str,
                    host_device=host_device,
                    timeout=5,
                    samples=1,
                    hidden_dim=32,
                    dtype="float16",
                )
            )
            == 0
        )
        pinged.result()
        echoed.result()
    output = capsys.readouterr().out
    assert "Ping " in output
    assert "(1, 1, 32): median RTT" in output
    assert "(1, 2048, 32): median RTT" in output


@pytest.mark.parametrize("split_token", [17, 19])
def test_parity_compares_actual_ids_when_generated_text_matches(split_token):
    requests = []

    class Completions(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            token_id = 17 if self.path == "/baseline/completions" else split_token
            choice = {
                "text": "same text",
                "token_ids": [token_id],
                "logprobs": {"top_logprobs": [{"token_id:17": -0.125 * token_id}]},
            }
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Completions) as server,
        ThreadPoolExecutor(max_workers=1) as threads,
    ):
        threads.submit(server.serve_forever)
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            result = run_cli(
                "--mode",
                "parity",
                "--model",
                "test",
                "--baseline-url",
                f"{url}/baseline/completions",
                "--np-url",
                f"{url}/np/completions",
                "--prompt",
                "prompt",
            )
        finally:
            server.shutdown()
    if split_token == 17:
        assert result.returncode == 0, result.stderr
        assert "Exact parity: 1/1 prompts" in result.stdout
    else:
        assert result.returncode == 1, result.stderr
        assert "first token mismatch at index 0, [17] != [19]" in result.stdout
        assert "max shared top-token logprob diff 0.25" in result.stdout
    assert "TTFT" in result.stdout and "tokens/s" in result.stdout
    assert requests[0] == requests[1]
    assert requests[0]["temperature"] == 0 and requests[0]["seed"] == 42
