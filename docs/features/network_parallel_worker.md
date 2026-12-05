# Standalone Network Parallel Worker

The standalone worker executes a contiguous slice of decoder layers on a remote
CPU, Apple Silicon GPU using PyTorch MPS, or CUDA GPU. It accepts the hidden
states and residual over the NP TCP connection, keeps a KV cache per request,
and returns the resulting pair to the next worker or the host.

Run from a checkout that contains both `np_worker` and `np_core` using a Python
environment with PyTorch and safetensors installed. The `--model` path must point
to a local Hugging Face model directory or cache snapshot with `config.json`
and unquantized safetensors weights for Llama, Qwen2, or Qwen3. The worker opens
only the files needed for its assigned layers and loads only those layers'
parameters.

```bash
python -m np_worker \
    --model /path/to/model \
    --device mps \
    --np-local-layers 40:80 \
    --listen 192.168.1.20:29500 \
    --host-device 192.168.1.10:29501
```

Layer ranges are zero-indexed and exclude the end layer. Use `--next-device`
in place of `--host-device` for an intermediate worker. Intermediate workers
forward cache clears downstream. The host should clear each completed or
abandoned request to release its KV cache on the workers.

By default, the torch backend selects CUDA, MPS, or CPU in that order and derives
the compute dtype from the checkpoint. Use `--dtype float16`, `bfloat16`, or
`float32` to override it. If MPS cannot execute bfloat16, the worker computes in
float16 and keeps the original wire dtype. The worker supports standard RoPE and
Llama 3 RoPE scaling with full causal attention.

NP traffic uses unauthenticated, unencrypted TCP. Run the worker and host on an
isolated network with only trusted peers, as described in the
[security guide](../usage/security.md#inter-node-communication).
