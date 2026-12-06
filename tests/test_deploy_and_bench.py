"""Item 4c: pinned vLLM manifests stay consistent; the benchmark script works
against an OpenAI-compatible endpoint (a local fake server here)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "deploy" / "k8s"
DIGEST = "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
REVISION = "8d3f99eda08b18a8090de5289ff02e6dc51d47e2"


def _load(name):
    return list(yaml.safe_load_all((K8S / name).read_text()))


def _vllm_container(name):
    (dep,) = _load(name)
    return dep, dep["spec"]["template"]["spec"]["containers"][0]


@pytest.mark.parametrize("name", sorted(p.name for p in K8S.glob("*.yaml")))
def test_every_manifest_parses(name):
    for doc in _load(name):
        assert doc["apiVersion"] and doc["kind"] and doc["metadata"]["name"]


@pytest.mark.parametrize("name", ["vllm-a100-80g.yaml", "vllm-a100-40g.yaml"])
def test_vllm_pins_and_safety(name):
    dep, c = _vllm_container(name)
    assert c["image"].endswith("@" + DIGEST)  # pinned by digest, not a moving tag
    assert f"--revision={REVISION}" in c["args"]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert dep["spec"]["strategy"]["type"] == "Recreate"
    node_sel = dep["spec"]["template"]["spec"]["nodeSelector"]
    assert "REPLACE_WITH_A100_NODE_LABEL" in node_sel  # placeholder until label confirmed
    assert "l40s" not in json.dumps(dep).lower()


def test_variants_differ_only_in_capacity_knobs():
    _, a = _vllm_container("vllm-a100-80g.yaml")
    _, b = _vllm_container("vllm-a100-40g.yaml")
    knob = lambda args: [x for x in args if not x.startswith(("--max-num-seqs", "--gpu-memory-utilization"))]
    assert a["image"] == b["image"] and knob(a["args"]) == knob(b["args"])
    seqs = lambda c: int(next(x for x in c["args"] if x.startswith("--max-num-seqs")).split("=")[1])
    assert seqs(a) > seqs(b)


def test_service_targets_vllm_pods():
    (svc,) = _load("vllm-service.yaml")
    assert svc["spec"]["selector"] == {"app": "vllm"} and svc["spec"]["ports"][0]["port"] == 8000


# -- benchmark ------------------------------------------------------------------

def _bench():
    import importlib.util
    import sys

    if "graft_bench_llm" not in sys.modules:
        spec = importlib.util.spec_from_file_location("graft_bench_llm", ROOT / "scripts" / "bench_llm.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["graft_bench_llm"] = mod  # dataclasses need the module registered
        spec.loader.exec_module(mod)
    return sys.modules["graft_bench_llm"]


class _Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers.get("Authorization") == "Bearer test-key"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}  # extra body merged
        if "FAIL" in body["messages"][0]["content"][:10]:
            self.send_response(500); self.end_headers(); return
        out = json.dumps({"choices": [{"message": {"content": "ok"}}],
                          "usage": {"prompt_tokens": 100, "completion_tokens": 10}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def fake_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_bench_builds_real_prompt_mix():
    bench = _bench()
    reqs = bench.build_requests(80, bench.DEFAULT_PDFS, seed=1)
    assert {r.kind for r in reqs} == {"segment", "canonical", "selfcont", "edge"}
    assert all("{" not in r.prompt[:5] for r in reqs)
    assert reqs == bench.build_requests(80, bench.DEFAULT_PDFS, seed=1)  # deterministic


def test_bench_against_fake_endpoint(fake_server, tmp_path, monkeypatch):
    bench = _bench()
    monkeypatch.setenv("API_KEY", "test-key")
    out = tmp_path / "b.json"
    rc = bench.main(["--base-url", fake_server, "--model", "m", "--concurrency", "1", "4",
                     "--requests", "12", "--extra-body", '{"chat_template_kwargs":{"enable_thinking":false}}',
                     "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text())
    lvl = rep["levels"]["4"]
    assert lvl["ok"] == 12 and lvl["errors"] == {} and lvl["out_tok_per_s"] > 0
    assert "test-key" not in out.read_text()  # key never written


def test_bench_records_http_errors(fake_server):
    bench = _bench()
    reqs = [bench.Req("edge", "FAIL now", 8), bench.Req("edge", "fine", 8)]
    s = bench.run_level(reqs, 2, fake_server, "m", "test-key",
                        {"chat_template_kwargs": {"enable_thinking": False}}, 10)
    assert s["ok"] == 1 and s["errors"] == {"HTTP 500": 1}
