# Validate Network Parallelism

Network Parallelism (NP) lets a vLLM host run the first decoder layers and
delegate the remaining layers to one or more standalone workers. The last
worker returns activations to the host for normalization and generation.

Use a vLLM build with the NP host stage and a checkout containing
`np_core`, `np_worker`, and `scripts/np_validate.py`. The host commands below
use a CUDA vLLM installation. An Apple Silicon host needs a
`vllm-metal` runner that calls the [NP bridge](#integrate-a-vllm-metal-host).
On a Mac worker, install
PyTorch and safetensors for the [standalone Torch worker][worker].
For a checkout with the optional MLX backend, install MLX in the worker
environment and select `--backend mlx`.

Run the Python module commands from the checkout. Replace the example
addresses with the devices' LAN addresses. Open the Worker listen port on the
Mac and the NP return port on the host to their respective peers. NP traffic is
unencrypted and unauthenticated. Use an isolated network with trusted peers.
See the [inter-node security guide](security.md#inter-node-communication).

## Validate a two-device split

Copy the same Llama 3.1 8B checkpoint revision and tokenizer to both devices.
This example uses 32 decoder layers split evenly, a PC at `192.168.1.10`,
and a Mac at `192.168.1.20`. Use the same model path on both machines or
adjust `--model` on the Mac and set the same `--served-model-name` on both
vLLM servers.

On the Mac, start the second half of the model.

```bash
python -m np_worker --model /models/llama-3.1-8b \
    --backend torch --device mps --dtype float16 --np-local-layers 16:32 \
    --listen 192.168.1.20:29500 --host-device 192.168.1.10:29501
```

On the PC, ping the worker before starting the split host.

```bash
python -m scripts.np_validate --mode preflight --ping-only \
    --next-device 192.168.1.20:29500
```

To measure the link, run the echo listener in a second terminal on the Mac.
Use a separate port for the Host diagnostic listener so it can coexist with
vLLM. Stop the echo listener after the measurement.

```bash
python -m scripts.np_validate --mode preflight \
    --echo-listen 192.168.1.20:29502 --host-device 192.168.1.10:29503
```

Run the measurement on the PC. It reports median round-trip time and aggregate
payload throughput in MB/s across both directions. The echo returns the
original hidden-state and residual bytes for both decode and prefill shapes.

```bash
python -m scripts.np_validate --mode preflight \
    --next-device 192.168.1.20:29500 --echo-device 192.168.1.20:29502 \
    --host-device 192.168.1.10:29503 --hidden-dim 4096 --dtype float16
```

Start an unsplit baseline and an NP server on the PC in separate terminals.
These examples use one GPU per server. On a 16 GiB GPU, the unsplit baseline
offloads weights to CPU memory so weights and KV cache fit. Baseline latency
will include those transfers. With one GPU total, run the servers on different
devices or use a smaller model that fits both processes.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /models/llama-3.1-8b \
    --port 8000 --dtype float16 --max-model-len 2048 --generation-config vllm \
    --cpu-offload-gb 4 \
    --enforce-eager --max-num-seqs 1 --no-enable-prefix-caching
```

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve /models/llama-3.1-8b \
    --port 8001 --dtype float16 --max-model-len 2048 --generation-config vllm \
    --enforce-eager --max-num-seqs 1 --no-enable-prefix-caching \
    --np-enable --np-local-layers 0:16 \
    --next-device 192.168.1.20:29500 --host-device 192.168.1.10:29501
```

The client sends the same short and long prompts with `temperature=0` and a
fixed seed. It compares every generated token ID and the decoded text, reports
time to first token (TTFT), mean inter-token latency (ITL), and tokens per
second, and exits with status 1 if any prompt differs. For other compatible
servers that expose token strings via completion logprobs, pass
`--openai-only`. Use `OPENAI_API_KEY` if both selected endpoints require the
same bearer token.

```bash
python -m scripts.np_validate --mode parity --model /models/llama-3.1-8b \
    --baseline-url http://127.0.0.1:8000/v1/completions \
    --np-url http://127.0.0.1:8001/v1/completions
```

## Plan a 70B deployment

For an 80-layer model and a PC with two 16 GiB GPUs, start with 46 host
layers and 34 worker layers for a 32 GiB to 24 GiB budget ratio. Supply
available memory after reserving room for the OS, KV cache, runtime buffers,
embedding, and output head. The planner divides decoder layers in proportion
to the budgets. Actual fit depends on the checkpoint and runtime.

```bash
python -m scripts.np_validate --mode plan-split --model /models/llama-70b-4bit \
    --num-hidden-layers 80 --host-gib 32 --host-device 192.168.1.10:29501 \
    --worker 192.168.1.20:29500=24 --worker-device mps --worker-backend mlx --tp 2
```

Use these commands when the host and worker builds support the respective
quantized weight formats for the same model revision. Adjust the local paths
to each backend's checkpoint. The host size options require two devices for
TP 2 or PP 2 and four when both are set to 2. To use PP 2 instead, replace
`--tensor-parallel-size 2` with `--pipeline-parallel-size 2`.

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /models/llama-70b-4bit-cuda \
    --tensor-parallel-size 2 --dtype float16 --max-model-len 2048 \
    --enforce-eager --max-num-seqs 1 --no-enable-prefix-caching \
    --np-enable --np-local-layers 0:46 --next-device 192.168.1.20:29500 \
    --host-device 192.168.1.10:29501
```

```bash
python -m np_worker --model /models/llama-70b-4bit-mlx \
    --backend mlx --dtype float16 --np-local-layers 46:80 \
    --listen 192.168.1.20:29500 --host-device 192.168.1.10:29501
```

The Torch MPS worker currently accepts unquantized safetensors. Its 34-layer
70B shard in FP16 exceeds the 24 GiB Mac budget. Use a larger-memory worker
with an unquantized shard for Torch MPS and recalculate the split.

```bash
python -m np_worker --model /models/llama-70b-unquantized \
    --backend torch --device mps --dtype float16 --np-local-layers 46:80 \
    --listen 192.168.1.20:29500 --host-device 192.168.1.10:29501
```

## Add a worker hop

The following chain runs layers `0:16` on the host, `16:24` on the first
Mac, and `24:32` on the second. Use the same host flags as in the two-device
example. A Mac-to-Mac deployment can use an NP-enabled `vllm-metal` build for
the host. Keep the same listener and next-device layout.

```bash
# First Mac
python -m np_worker --model /models/llama-3.1-8b \
    --backend torch --device mps --dtype float16 --np-local-layers 16:24 \
    --listen 192.168.1.20:29500 --next-device 192.168.1.21:29500

# Second Mac
python -m np_worker --model /models/llama-3.1-8b \
    --backend torch --device mps --dtype float16 --np-local-layers 24:32 \
    --listen 192.168.1.21:29500 --host-device 192.168.1.10:29501
```

To generate a chain with different memory budgets, repeat `--worker` in hop
order in plan-split mode. Layer intervals have exclusive ends.

## Integrate a vLLM-Metal host

The NP bridge is available to downstream runners in
`vllm.distributed.network_parallel.metal_adapter`. A stock vLLM-Metal runner
needs explicit integration in its model load, forward and cleanup paths.
The following contract applies to a single-rank MLX decoder-only host using
the `MetalModelRunner` execution path. Keep the plugin's existing attention
backend for local layers. See the [vLLM-Metal runner source][metal-runner].

1. In the runner's model-load path, read `network_parallel_config` from
   `vllm_config.parallel_config`. When enabled, load the embedding, the local
   layer range, the final norm and the output head. Use the same local range
   when enumerating layers for the plugin's attention and KV-cache setup.
   After parallel state is ready, build the manager and stage once.

   ```python
   from vllm.distributed.network_parallel import (
       maybe_build_np_manager,
       maybe_build_np_stage,
   )

   np_manager = maybe_build_np_manager(vllm_config)
   np_stage = maybe_build_np_stage(vllm_config)
   ```

2. Around each real forward in `MetalModelRunner.execute_model`, bind the
   scheduled request ID. Pass the number of tokens already computed for that
   request as `seq_pos`. Call the bridge inside the decoder after its last
   local layer and before the final norm. MLX decoders that already fold their
   local residual pass `None`. Apply the final norm and output head in the
   existing model path.

   ```python
   from vllm.distributed.network_parallel.metal_adapter import forward_mlx

   with np_manager.bind_forward_context([request_id]):
       hidden, residual = forward_mlx(np_stage, hidden, residual, seq_pos)
   norm_input = hidden if residual is None else hidden + residual
   ```

   Bind `is_dummy_run=True` for profiling and warmup. Transfer uses CPU wire
   tensors between MLX and TCP and preserves BF16 bits.

3. Call `np_manager.on_requests_finished(...)` with finished, aborted and
   preempted request IDs before dispatching the next forward. Call
   `np_manager.shutdown()` at worker shutdown. The manager and stage share
   one connection. NP disables cross-request prefix caching so a newly bound
   remote request starts with a complete prefix.

## Troubleshooting

- If Ping fails, check the worker logs for checkpoint loading errors, confirm
  the listener is bound to the Mac's LAN address, and allow the incoming
  worker port in the firewall. If Ping works and generation times out, check
  the host return listener and both directions of every chained connection.
- Keep `--enforce-eager` and `--max-num-seqs 1` on NP hosts. For parity runs,
  use the same model revision, tokenizer, dtype, generation defaults, and
  sequence limit on both servers. NP disables prefix caching automatically.
  Use `--no-enable-prefix-caching` on the baseline for comparable latency.
- If MPS falls back from BF16 to FP16, rounding can change greedy choices.
  Try matching FP16 on both sides. On a token mismatch, the parity tool shows
  the first differing position and the largest difference among shared
  returned top-token logprobs when available. The synthetic loopback test
  requests full-vocabulary raw logits to diagnose a mismatch.
- Measure raw LAN performance with preflight and serving latency with parity.
  A prefill payload grows with prompt length and hidden size. Every decode step
  incurs another network round trip.

[worker]: ../features/network_parallel_worker.md
[metal-runner]: https://github.com/vllm-project/vllm-metal/blob/v0.34.0/vllm_metal/v1/model_runner.py
