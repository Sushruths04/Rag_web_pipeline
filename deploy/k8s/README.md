# GRAFT on Kubernetes: vLLM on one A100

Nothing here has been applied to a cluster yet. The user runs `kubectl`; validate first with
`kubectl apply --dry-run=client -f deploy/k8s/`.

| File | What |
|---|---|
| `pvc.yaml` | 60 GiB volume for the Hugging Face cache (model is ~18 GB) |
| `vllm-a100-80g.yaml` | vLLM Deployment for A100 80 GB (`max-num-seqs 128`) |
| `vllm-a100-40g.yaml` | Same for A100 40 GB (`max-num-seqs 48`, `gpu-memory-utilization 0.92`) |
| `vllm-service.yaml` | ClusterIP `vllm:8000` (OpenAI-compatible `/v1`) |
| `bench-job.yaml` | One-off Job running `scripts/bench_llm.py` against `http://vllm:8000/v1` |

Apply **one** of the two deployments.

## Pinned versions

| Item | Pin | Checked |
|---|---|---|
| vLLM image | `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` | Docker Hub API, tag pushed 2026-11-16 |
| Model | `cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit` @ `8d3f99eda08b18a8090de5289ff02e6dc51d47e2` | HF API: compressed-tensors, pack-quantized 4-bit, 18.1 GB, 4 safetensors |

The model is a community 4-bit quantization of `Qwen/Qwen3-30B-A3B-Instruct-2507` (no official Qwen AWQ exists; Qwen's own FP8 build needs Hopper/Ada for native FP8). 4-bit compressed-tensors runs on Ampere through vLLM's Marlin kernels. The Instruct-2507 model has no thinking mode, so no `enable_thinking` switch is needed.

## Before applying (placeholders to fill)

1. `nodeSelector`: replace `REPLACE_WITH_A100_NODE_LABEL` with the real label (`kubectl get nodes --show-labels | grep -i a100`). It is a placeholder on purpose; the L40S node must not be used.
2. `namespace`: replace `graft` if the cluster uses another namespace.
3. The pod needs internet once to download the model into the PVC (`HF_HUB_OFFLINE=0` on first start). After the first load, set `HF_HUB_OFFLINE=1`.

## First A100 hour (runbook)

1. `kubectl apply -f deploy/k8s/pvc.yaml -f deploy/k8s/vllm-a100-80g.yaml -f deploy/k8s/vllm-service.yaml`
2. Wait for `kubectl get pods -l app=vllm` to show Ready (first start downloads ~18 GB).
3. Smoke test: `curl http://vllm:8000/v1/models` from a pod in the namespace.
4. `kubectl apply -f deploy/k8s/bench-job.yaml`; read the summary with `kubectl logs job/graft-bench`.
5. Pick `max-num-seqs` from the knee of `out_tok/s` vs p95 latency, then point GRAFT at it:
   `API_BASE_URL=http://vllm:8000/v1 API_GT_MODEL=cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit API_ANSWER_MODEL=<same> API_KEY=unused`.

## Smaller GPUs (V100 16 GB etc.)

This 30B model needs ≥24 GB with useful KV-cache headroom, so it does not fit a V100 16 GB. A V100 can only exercise the manifests and the benchmark path with a small model, and vLLM's support for compute capability 7.0 must be checked for the pinned version before relying on it.
