"""Security, UI-only startup, CORS, path-traversal, and graph codegen regression tests."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from weather_toy import server
from weather_toy.graph.codegen import generate_pytorch_code
from weather_toy.graph.schema import DatasetConfig, EdgeSpec, GraphSpec, ModelIR, NodeSpec, validate_and_infer

PRESETS_DIR = Path(__file__).resolve().parents[1] / "weather_toy" / "presets"


def _asgi_request(
    app: Any,
    method: str,
    target: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
) -> tuple[int, dict[str, str], bytes]:
    """Execute an in-process ASGI HTTP request without requiring httpx/TestClient."""
    parsed = urlsplit(target)
    raw_path = parsed.path.encode("latin-1")
    query_string = parsed.query.encode("latin-1")

    req_headers: list[tuple[bytes, bytes]] = []
    body_bytes = b""
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    if headers:
        for k, v in headers.items():
            req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parsed.path,
        "raw_path": raw_path,
        "query_string": query_string,
        "headers": req_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


class TestUIOnlyAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)
        self._prev_work_dir = os.environ.get("WEATHER_TOY_WORK_DIR")
        self._prev_static_dir = os.environ.get("WEATHER_TOY_STATIC_DIR")
        os.environ["WEATHER_TOY_WORK_DIR"] = str(self.work_dir)

        # Create a minimal fake frontend dist with a sibling secret file outside dist
        self.dist_dir = self.work_dir / "fake_dist"
        self.dist_dir.mkdir(parents=True, exist_ok=True)
        (self.dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        (self.work_dir / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
        os.environ["WEATHER_TOY_STATIC_DIR"] = str(self.dist_dir)

        server._RUNS.clear()
        server._FETCH_JOBS.clear()
        self.app = server.create_app()

    def tearDown(self) -> None:
        server._RUNS.clear()
        server._FETCH_JOBS.clear()
        if self._prev_work_dir is None:
            os.environ.pop("WEATHER_TOY_WORK_DIR", None)
        else:
            os.environ["WEATHER_TOY_WORK_DIR"] = self._prev_work_dir
        if self._prev_static_dir is None:
            os.environ.pop("WEATHER_TOY_STATIC_DIR", None)
        else:
            os.environ["WEATHER_TOY_STATIC_DIR"] = self._prev_static_dir
        self._tmp.cleanup()

    def test_ui_only_core_endpoints_work_without_ml_deps(self) -> None:
        for path in (
            "/api/health",
            "/api/presets",
            "/api/losses",
            "/api/data/datasets",
            "/api/data/cache",
            "/api/verify/runs",
        ):
            status, _, body = _asgi_request(self.app, "GET", path)
            self.assertEqual(status, 200, f"GET {path} failed: {body!r}")

        # Demo manifest fetch works without numpy
        status, _, body = _asgi_request(
            self.app,
            "POST",
            "/api/data/fetch-demo",
            json_body={"dataset": DatasetConfig().model_dump()},
        )
        self.assertEqual(status, 200, body.decode("utf-8", errors="replace"))
        _, _, ds_body = _asgi_request(self.app, "GET", "/api/data/datasets")
        packs = json.loads(ds_body)
        self.assertEqual(len(packs), 1)

        # Sim training works without numpy/torch and sanitizes run_id
        ir = json.loads((PRESETS_DIR / "tiny_vit.json").read_text(encoding="utf-8"))
        ir["name"] = "../../evil:model/name"
        status, _, sim_body = _asgi_request(
            self.app,
            "POST",
            "/api/train/start",
            json_body={
                "ir": ir,
                "dataset": DatasetConfig().model_dump(),
                "mode": "sim",
                "train": {"epochs": 2, "rollout_curriculum": False},
            },
        )
        self.assertEqual(status, 200, sim_body.decode("utf-8", errors="replace"))
        run_id = json.loads(sim_body)["run_id"]
        self.assertNotIn("/", run_id)
        self.assertNotIn("..", run_id)
        self.assertNotIn(":", run_id)

    def test_cors_blocks_arbitrary_external_origin_and_allows_localhost(self) -> None:
        _, evil_headers, _ = _asgi_request(
            self.app,
            "OPTIONS",
            "/api/losses/dry-run",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertNotEqual(evil_headers.get("access-control-allow-origin"), "*")
        self.assertIsNone(evil_headers.get("access-control-allow-origin"))

        _, lookalike_headers, _ = _asgi_request(
            self.app,
            "OPTIONS",
            "/api/losses/dry-run",
            headers={
                "Origin": "https://localhost.evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(lookalike_headers.get("access-control-allow-origin"))

        _, local_headers, _ = _asgi_request(
            self.app,
            "OPTIONS",
            "/api/losses/dry-run",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(local_headers.get("access-control-allow-origin"), "http://localhost:5173")

        _, custom_port_headers, _ = _asgi_request(
            self.app,
            "OPTIONS",
            "/api/losses/dry-run",
            headers={
                "Origin": "http://127.0.0.1:8080",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(custom_port_headers.get("access-control-allow-origin"), "http://127.0.0.1:8080")

    def test_path_traversal_blocked_on_all_endpoints(self) -> None:
        # Target outside datasets/runs/dist that must never be touched or leaked
        victim_dir = self.work_dir / "victim_dir"
        victim_dir.mkdir(parents=True, exist_ok=True)
        (victim_dir / "keep.txt").write_text("safe", encoding="utf-8")

        # fetch-demo pack_name traversal
        st_demo, _, _ = _asgi_request(
            self.app,
            "POST",
            "/api/data/fetch-demo",
            json_body={"dataset": DatasetConfig().model_dump(), "pack_name": "../victim_dir"},
        )
        self.assertEqual(st_demo, 400)

        # dataset delete traversal
        st_del_ds, _, _ = _asgi_request(self.app, "DELETE", "/api/data/datasets/..%2Fvictim_dir")
        self.assertIn(st_del_ds, (400, 404))
        self.assertTrue(victim_dir.exists())

        # cache delete traversal
        st_del_cache, _, _ = _asgi_request(self.app, "DELETE", "/api/data/cache?cache_id=../../victim_dir")
        self.assertEqual(st_del_cache, 400)
        self.assertTrue(victim_dir.exists())

        # verify run get / patch / delete traversal
        st_get, _, _ = _asgi_request(self.app, "GET", "/api/verify/runs/..%2Fvictim_dir")
        st_patch, _, _ = _asgi_request(
            self.app, "PATCH", "/api/verify/runs/..%2Fvictim_dir", json_body={"run_name": "x"}
        )
        st_del, _, _ = _asgi_request(self.app, "DELETE", "/api/verify/runs/..%2Fvictim_dir")
        self.assertIn(st_get, (400, 404))
        self.assertIn(st_patch, (400, 404))
        self.assertIn(st_del, (400, 404))
        self.assertTrue(victim_dir.exists())

        # SPA static serving traversal must not read sibling secret.txt
        _, _, spa_body = _asgi_request(self.app, "GET", "/../secret.txt")
        self.assertNotIn(b"TOP_SECRET", spa_body)
        _, _, spa_body_enc = _asgi_request(self.app, "GET", "/..%2Fsecret.txt")
        self.assertNotIn(b"TOP_SECRET", spa_body_enc)

    def test_codegen_filename_sanitized(self) -> None:
        ir = json.loads((PRESETS_DIR / "tiny_vit.json").read_text(encoding="utf-8"))
        ir["name"] = '../bad "model"/name'
        status, _, raw_body = _asgi_request(
            self.app,
            "POST",
            "/api/graph/codegen",
            json_body={"ir": ir, "dataset": DatasetConfig().model_dump()},
        )
        self.assertEqual(status, 200, raw_body.decode("utf-8", errors="replace"))
        body = json.loads(raw_body)
        self.assertNotIn("/", body["filename"])
        self.assertNotIn("..", body["filename"])
        ast.parse(body["code"])


class TestGraphCodegenEdgeCases(unittest.TestCase):
    def test_forecast_head_in_dim_independent_of_edge_order(self) -> None:
        """Even if base edge precedes delta edge, ForecastHead must use delta's channel dim."""
        raw = json.loads((PRESETS_DIR / "tiny_vit.json").read_text(encoding="utf-8"))
        # Move m_skip (base) before m4 (delta)
        edges = raw["macro_graph"]["edges"]
        m_skip = [e for e in edges if e["target_handle"] == "base"]
        others = [e for e in edges if e["target_handle"] != "base"]
        raw["macro_graph"]["edges"] = m_skip + others

        ir = ModelIR.model_validate(raw)
        ds = DatasetConfig(variables=["Z500"], history_steps=2)
        val = validate_and_infer(ir, ds)
        self.assertTrue(val.valid, val.errors)

        code = generate_pytorch_code(ir, ds)
        ast.parse(code)
        # patch_decoder outputs out_dim=64, so ForecastHead must be constructed with 64 (not c_prog=1)
        self.assertIn("ForecastHead(64, out_vars", code)

    def test_macro_layer_scale_add_generates_valid_two_arg_call(self) -> None:
        ir = ModelIR(
            name='macro-lsa """test"""',
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput"),
                    NodeSpec(id="p1", op="Linear", params={"out_dim": 16}),
                    NodeSpec(id="p2", op="Linear", params={"out_dim": 16}),
                    NodeSpec(id="lsa", op="LayerScaleAdd", params={"init_value": 0.1}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="p1", target_handle="in"),
                    EdgeSpec(id="e2", source="p1", source_handle="out", target="p2", target_handle="in"),
                    EdgeSpec(id="e3", source="p1", source_handle="out", target="lsa", target_handle="a"),
                    EdgeSpec(id="e4", source="p2", source_handle="out", target="lsa", target_handle="b"),
                    EdgeSpec(id="e5", source="in", source_handle="prog_last", target="head", target_handle="base"),
                    EdgeSpec(id="e6", source="lsa", source_handle="out", target="head", target_handle="delta"),
                ],
            ),
            subgraphs={},
        )
        ds = DatasetConfig(variables=["Z500"], history_steps=2)
        val = validate_and_infer(ir, ds)
        self.assertTrue(val.valid, val.errors)

        code = generate_pytorch_code(ir, ds)
        ast.parse(code)
        self.assertIn("self.lsa(h_p1, h_p2)", code)
        self.assertIn("ForecastHead(16, out_vars", code)

    def test_default_preset_is_unet(self) -> None:
        presets = server.load_presets()
        self.assertEqual([p.name for p in presets[:4]], ["UNet型", "ViT型", "GNN型", "AFNO型"])

    def test_patch_free_hybrid_and_new_ops_validate_codegen_and_compile(self) -> None:
        """CNN-Downsample -> GridToTokens -> MHSA -> TokensToGrid -> Depthwise ConvNeXt-style block."""
        ir = ModelIR(
            name="hybrid-no-patch",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="enc", op="Subgraph", params={"ref": "cnn_tok_enc"}),
                    NodeSpec(id="proc", op="Subgraph", params={"ref": "tok_attn_block"}),
                    NodeSpec(id="dec", op="Subgraph", params={"ref": "tok_cnn_dec"}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                ],
                edges=[
                    EdgeSpec(id="m1", source="in", source_handle="x", target="enc", target_handle="in"),
                    EdgeSpec(id="m2", source="enc", source_handle="out", target="proc", target_handle="in"),
                    EdgeSpec(id="m3", source="proc", source_handle="out", target="dec", target_handle="in"),
                    EdgeSpec(id="m4", source="dec", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="m5", source="in", source_handle="prog_last", target="head", target_handle="base"),
                ],
            ),
            subgraphs={
                "cnn_tok_enc": GraphSpec(
                    domain="Grid",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="c1", op="CircularConv2d", params={"kernel_size": 3, "out_dim": 32, "pad_mode": "spherical"}),
                        NodeSpec(id="act1", op="Activation", params={"act": "silu"}),
                        NodeSpec(id="down", op="GridDownsample", params={"scale": 2, "out_dim": 64}),
                        NodeSpec(id="dw", op="CircularConv2d", params={"kernel_size": 7, "dilation": 2, "depthwise": True, "out_dim": 128, "pad_mode": "spherical"}),
                        NodeSpec(id="g2t", op="GridToTokens", params={"pos_embed": "sin2d"}),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="e1", source="i", source_handle="out", target="c1", target_handle="in"),
                        EdgeSpec(id="e2", source="c1", source_handle="out", target="act1", target_handle="in"),
                        EdgeSpec(id="e3", source="act1", source_handle="out", target="down", target_handle="in"),
                        EdgeSpec(id="e4", source="down", source_handle="out", target="dw", target_handle="in"),
                        EdgeSpec(id="e5", source="dw", source_handle="out", target="g2t", target_handle="in"),
                        EdgeSpec(id="e6", source="g2t", source_handle="out", target="o", target_handle="in"),
                    ],
                ),
                "tok_attn_block": GraphSpec(
                    domain="Tokens",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="ln", op="LayerNorm", params={"eps": 1e-5}),
                        NodeSpec(id="attn", op="MultiHeadSelfAttention", params={"heads": 4, "dropout": 0.0}),
                        NodeSpec(id="drop", op="Dropout", params={"p": 0.1}),
                        NodeSpec(id="add", op="Add"),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="t1", source="i", source_handle="out", target="ln", target_handle="in"),
                        EdgeSpec(id="t2", source="ln", source_handle="out", target="attn", target_handle="in"),
                        EdgeSpec(id="t3", source="attn", source_handle="out", target="drop", target_handle="in"),
                        EdgeSpec(id="t4", source="i", source_handle="out", target="add", target_handle="a"),
                        EdgeSpec(id="t5", source="drop", source_handle="out", target="add", target_handle="b"),
                        EdgeSpec(id="t6", source="add", source_handle="out", target="o", target_handle="in"),
                    ],
                ),
                "tok_cnn_dec": GraphSpec(
                    domain="Tokens",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="t2g", op="TokensToGrid", params={"scale_div": "auto"}),
                        NodeSpec(id="up", op="GridUpsample", params={"scale": 2, "out_dim": 32}),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="d1", source="i", source_handle="out", target="t2g", target_handle="in"),
                        EdgeSpec(id="d2", source="t2g", source_handle="out", target="up", target_handle="in"),
                        EdgeSpec(id="d3", source="up", source_handle="out", target="o", target_handle="in"),
                    ],
                ),
            },
        )
        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
        val = validate_and_infer(ir, ds)
        self.assertTrue(val.valid, val.errors)
        # Depthwise conv keeps channel dim=64 even though out_dim param was 128
        self.assertEqual(val.subgraph_node_shapes["cnn_tok_enc"]["dw"]["out"].dims, [1, 16, 32, 64])
        self.assertEqual(val.subgraph_node_shapes["cnn_tok_enc"]["g2t"]["out"].dims, [1, 512, 64])
        self.assertEqual(val.subgraph_node_shapes["tok_cnn_dec"]["t2g"]["out"].dims, [1, 16, 32, 64])
        self.assertEqual(val.subgraph_node_shapes["tok_cnn_dec"]["up"]["out"].dims, [1, 32, 64, 32])

        code = generate_pytorch_code(ir, ds)
        ast.parse(code)
        self.assertIn("GridToTokens(64, lat=16, lon=32, pos_embed='sin2d')", code)
        self.assertIn("TokensToGrid(lat=16, lon=32)", code)
        self.assertIn("nn.SiLU()", code)
        self.assertIn("nn.Dropout(p=0.1)", code)
        self.assertIn("dilation=2, depthwise=True", code)

        # Also check odd-lat 240x121 auto resolution matching & high-token warning
        ds_hi = DatasetConfig(variables=["Z500"], history_steps=2, resolution="240x121")
        val_hi = validate_and_infer(ir, ds_hi)
        self.assertTrue(val_hi.valid, val_hi.errors)
        self.assertEqual(val_hi.subgraph_node_shapes["cnn_tok_enc"]["g2t"]["out"].dims, [1, 61 * 120, 64])
        self.assertEqual(val_hi.subgraph_node_shapes["tok_cnn_dec"]["t2g"]["out"].dims, [1, 61, 120, 64])
        self.assertTrue(any(w.code == "VIT_TOKEN_EXPLOSION" for w in val_hi.warnings))

        if server.TORCH_AVAILABLE:
            import torch
            from weather_toy.graph.compiler import compile_model

            model = compile_model(ir, ds)
            c_total = ds.history_steps * len(ds.variables) + len(ds.resolved_static_features()) + len(ds.resolved_forcing_features())
            # Count exact input channels from WeatherInput inferred shape
            c_in = val.macro_node_shapes["in"]["x"].dims[-1]
            self.assertGreaterEqual(c_in, c_total)
            x = torch.randn(2, 32, 64, c_in)
            base = torch.randn(2, 32, 64, 1)
            y = model(x, base)
            self.assertEqual(tuple(y.shape), (2, 32, 64, 1))

    def test_vram_estimation_reflects_attention_quadratic_memory(self) -> None:
        """Patch-free 2048-token ViT (64x32 GridToTokens + 4x MHSA) must show realistic high VRAM and warnings."""
        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
        unet_ir = ModelIR.model_validate(json.loads((PRESETS_DIR / "tiny_unet.json").read_text(encoding="utf-8")))
        vit_ir = ModelIR.model_validate(json.loads((PRESETS_DIR / "tiny_vit.json").read_text(encoding="utf-8")))
        val_unet = validate_and_infer(unet_ir, ds)
        val_vit = validate_and_infer(vit_ir, ds)

        # Build a patch-free 2048-token ViT on 64x32 (exact scenario that OOMs a 15GB T4)
        vit_nopatch = ModelIR(
            name="vit-nopatch-2048",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="proj", op="Linear", params={"out_dim": 128}),
                    NodeSpec(id="g2t", op="GridToTokens", params={"pos_embed": "sin2d"}),
                    NodeSpec(id="proc", op="RepeatBlock", params={"ref": "vit_block", "repeat": 4}),
                    NodeSpec(id="t2g", op="TokensToGrid", params={"scale_div": "auto"}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="proj", target_handle="in"),
                    EdgeSpec(id="e2", source="proj", source_handle="out", target="g2t", target_handle="in"),
                    EdgeSpec(id="e3", source="g2t", source_handle="out", target="proc", target_handle="in"),
                    EdgeSpec(id="e4", source="proc", source_handle="out", target="t2g", target_handle="in"),
                    EdgeSpec(id="e5", source="t2g", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="e6", source="in", source_handle="prog_last", target="head", target_handle="base"),
                ],
            ),
            subgraphs={"vit_block": vit_ir.subgraphs["vit_block"]},
        )
        val_2048 = validate_and_infer(vit_nopatch, ds, batch_size=32, max_rollout_steps=1, vram_budget_gb=14.6)
        self.assertTrue(val_2048.valid, val_2048.errors)
        codes = {w.code for w in val_2048.warnings}
        self.assertIn("VIT_TOKEN_EXPLOSION", codes)
        self.assertIn("HIGH_VRAM_RISK", codes)
        self.assertEqual(val_2048.estimated_vram_batch_size, 32)
        self.assertAlmostEqual(val_2048.vram_budget_gb, 14.6, places=1)
        self.assertTrue(val_2048.vram_budget_detected)
        # Realistic ordering: UNet < 512-tok ViT << 2048-tok patch-free ViT (~15-17 GB at B=32)
        self.assertLess(val_unet.estimated_vram_gb, 2.0)
        self.assertGreater(val_vit.estimated_vram_gb, 1.0)
        self.assertGreater(val_2048.estimated_vram_gb, 12.0)
        self.assertGreater(val_2048.estimated_vram_gb, val_vit.estimated_vram_gb * 5.0)

        # Dynamic GPU budget: same 2048-tok ViT at B=32 fits comfortably on A100 (40 GB) -> no HIGH_VRAM_RISK
        val_a100 = validate_and_infer(vit_nopatch, ds, batch_size=32, max_rollout_steps=1, vram_budget_gb=40.0)
        self.assertNotIn("HIGH_VRAM_RISK", {w.code for w in val_a100.warnings})
        self.assertNotIn("VRAM_ROLLOUT_IMPOSSIBLE", {w.code for w in val_a100.warnings})

        # Rollout-only caution: B=16 1-step fits (~8 GB < 12.4 GB), 4-step exceeds T4 (~31 GB), B=1 fits (~2.3 GB)
        val_roll_caution = validate_and_infer(vit_nopatch, ds, batch_size=16, max_rollout_steps=4, vram_budget_gb=14.6)
        self.assertIn("ROLLOUT_VRAM_CAUTION", {w.code for w in val_roll_caution.warnings})
        self.assertLess(val_roll_caution.estimated_vram_gb, 12.4)
        self.assertGreater(val_roll_caution.estimated_rollout_vram_gb, 14.6)
        self.assertLess(val_roll_caution.estimated_rollout_min_vram_gb, 12.0)

        # Rollout impossible even at B=1: 128x64 (8192 tokens) patch-free ViT with 4-step rollout on T4 (14.6 GB)
        ds_128 = DatasetConfig(variables=["Z500"], history_steps=2, resolution="128x64")
        val_impossible = validate_and_infer(vit_nopatch, ds_128, batch_size=8, max_rollout_steps=4, vram_budget_gb=14.6)
        imp_warns = [w for w in val_impossible.warnings if w.code == "VRAM_ROLLOUT_IMPOSSIBLE"]
        self.assertEqual(len(imp_warns), 1)
        self.assertEqual(imp_warns[0].severity, "error")
        self.assertGreater(val_impossible.estimated_rollout_min_vram_gb, 14.6)

    def test_gnn_preset_and_mesh_ops_validate_codegen_and_compile(self) -> None:
        """GNN型 preset validates across all resolutions, detects Pre-LN, generates clean PyTorch code, and enforces Mesh domain."""
        raw = json.loads((PRESETS_DIR / "tiny_gnn.json").read_text(encoding="utf-8"))
        gnn_ir = ModelIR.model_validate(raw)
        self.assertEqual(gnn_ir.name, "GNN型")

        ds_64 = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
        val_64 = validate_and_infer(gnn_ir, ds_64)
        self.assertTrue(val_64.valid, val_64.errors)
        self.assertEqual(val_64.ln_style, "pre")
        self.assertEqual(val_64.subgraph_node_shapes["mesh_encoder"]["g2m"]["out"].domain, "Mesh")
        self.assertEqual(val_64.subgraph_node_shapes["mesh_encoder"]["g2m"]["out"].dims, [1, 642, 96])
        self.assertEqual(val_64.subgraph_node_shapes["gnn_block"]["mpnn"]["out"].dims, [1, 642, 96])
        self.assertEqual(val_64.subgraph_node_shapes["mesh_decoder"]["m2g"]["out"].domain, "Grid")
        self.assertEqual(val_64.subgraph_node_shapes["mesh_decoder"]["m2g"]["out"].dims, [1, 32, 64, 64])

        # Multi-Mesh has more FLOPs than single-level mesh (preset defaults to multimesh=False)
        mm_ir = gnn_ir.model_copy(deep=True)
        for n in mm_ir.subgraphs["gnn_block"].nodes:
            if n.op == "MeshGraphConv":
                n.params["multimesh"] = True
        val_mm = validate_and_infer(mm_ir, ds_64)
        self.assertTrue(val_mm.valid, val_mm.errors)
        self.assertGreater(val_mm.flops_per_sample, val_64.flops_per_sample)

        # Level 2 copy on 240x121 recommends L3; default Level 3 preset does not
        ds_240 = DatasetConfig(variables=["Z500"], history_steps=2, resolution="240x121")
        l2_ir = gnn_ir.model_copy(deep=True)
        for n in l2_ir.subgraphs["mesh_encoder"].nodes:
            if n.op == "GridToMesh":
                n.params["mesh_level"] = 2
        val_240_l2 = validate_and_infer(l2_ir, ds_240)
        self.assertTrue(val_240_l2.valid, val_240_l2.errors)
        self.assertIn("GNN_MESH_LEVEL_RECOMMEND", {w.code for w in val_240_l2.warnings})
        self.assertEqual(val_240_l2.subgraph_node_shapes["mesh_decoder"]["m2g"]["out"].dims, [1, 121, 240, 64])

        val_240_l3 = validate_and_infer(gnn_ir, ds_240)
        self.assertTrue(val_240_l3.valid, val_240_l3.errors)
        self.assertEqual(val_240_l3.subgraph_node_shapes["mesh_encoder"]["g2m"]["out"].dims, [1, 642, 96])
        self.assertNotIn("GNN_MESH_LEVEL_RECOMMEND", {w.code for w in val_240_l3.warnings})

        # Domain guard: connecting Grid directly to MeshGraphConv must fail validation
        bad_ir = gnn_ir.model_copy(deep=True)
        bad_ir.subgraphs["mesh_encoder"].nodes = [
            NodeSpec(id="min", op="Input", params={"port": "in"}),
            NodeSpec(id="lin", op="Linear", params={"out_dim": 96}),
            NodeSpec(id="mout", op="Output", params={"port": "out"}),
        ]
        bad_ir.subgraphs["mesh_encoder"].edges = [
            EdgeSpec(id="e1", source="min", source_handle="out", target="lin", target_handle="in"),
            EdgeSpec(id="e2", source="lin", source_handle="out", target="mout", target_handle="in"),
        ]
        val_bad = validate_and_infer(bad_ir, ds_64)
        self.assertFalse(val_bad.valid)
        self.assertTrue(any("Mesh 入力が必要" in err for err in val_bad.errors))

        # Standalone PyTorch codegen must be valid Python with Pure-PyTorch icosahedron GNN ops
        code = generate_pytorch_code(gnn_ir, ds_64)
        ast.parse(code)
        self.assertIn("class GNN(nn.Module):", code)
        self.assertIn("def build_icosahedron_mesh(", code)
        self.assertIn("def local_tangent_edge_attr(", code)
        self.assertIn("GridToMesh(", code)
        self.assertIn("MeshGraphConv(96, mesh_level=3, multimesh=False, aggr='mean')", code)
        self.assertIn("MeshToGrid(96, 64, mesh_level=3, k_neighbors=3, lat=32, lon=64)", code)

        # If PyTorch is installed, compile & run real forward + backward + exact param count check
        if server.TORCH_AVAILABLE:
            import torch
            from weather_toy.graph.compiler import compile_model, real_dry_run

            dry = real_dry_run(gnn_ir, ds_64)
            self.assertTrue(dry["torch_verified"])
            self.assertFalse(dry["has_nan"])
            self.assertEqual(dry["output_shape"], [2, 32, 64, 1])
            self.assertEqual(dry["actual_params"], val_64.total_params)

            model_240 = compile_model(gnn_ir, ds_240)
            c_in = val_240_l3.macro_node_shapes["in"]["x"].dims[-1]
            y_240 = model_240(torch.randn(1, 121, 240, c_in), torch.randn(1, 121, 240, 1))
            self.assertEqual(tuple(y_240.shape), (1, 121, 240, 1))

    def test_unet_preset_has_true_macro_skip_across_all_resolutions(self) -> None:
        """UNet型 preset has a genuine Macro Concat skip connection (stem -> skip_cat.b) across all 3 resolutions."""
        raw = json.loads((PRESETS_DIR / "tiny_unet.json").read_text(encoding="utf-8"))
        unet_ir = ModelIR.model_validate(raw)
        self.assertEqual(unet_ir.name, "UNet型")

        skip_edges = [
            e for e in unet_ir.macro_graph.edges
            if e.source == "stem" and e.target == "skip_cat" and e.target_handle == "b"
        ]
        self.assertEqual(len(skip_edges), 1)
        up_edges = [
            e for e in unet_ir.macro_graph.edges
            if e.source == "up" and e.target == "skip_cat" and e.target_handle == "a"
        ]
        self.assertEqual(len(up_edges), 1)

        for res, lat, lon in (("64x32", 32, 64), ("128x64", 64, 128), ("240x121", 121, 240)):
            ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution=res)
            val = validate_and_infer(unet_ir, ds)
            self.assertTrue(val.valid, f"UNet型 failed at {res}: {val.errors}")
            self.assertEqual(val.ln_style, "pre")
            self.assertTrue(val.has_global_skip)
            self.assertEqual(val.macro_node_shapes["skip_cat"]["out"].dims, [1, lat, lon, 128])
            self.assertEqual(val.macro_node_shapes["dec"]["out"].dims, [1, lat, lon, 64])
            code = generate_pytorch_code(unet_ir, ds)
            ast.parse(code)
            self.assertIn("torch.cat(", code)

        if server.TORCH_AVAILABLE:
            import torch
            from weather_toy.graph.compiler import compile_model, real_dry_run

            ds_64 = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
            val_64 = validate_and_infer(unet_ir, ds_64)
            dry = real_dry_run(unet_ir, ds_64)
            self.assertTrue(dry["torch_verified"])
            self.assertFalse(dry["has_nan"])
            self.assertEqual(dry["output_shape"], [2, 32, 64, 1])
            self.assertEqual(dry["actual_params"], val_64.total_params)

            ds_240 = DatasetConfig(variables=["Z500"], history_steps=2, resolution="240x121")
            val_240 = validate_and_infer(unet_ir, ds_240)
            model_240 = compile_model(unet_ir, ds_240)
            c_in = val_240.macro_node_shapes["in"]["x"].dims[-1]
            y_240 = model_240(torch.randn(1, 121, 240, c_in), torch.randn(1, 121, 240, 1))
            self.assertEqual(tuple(y_240.shape), (1, 121, 240, 1))

    def test_mhsa_on_mesh_aifs_style_and_macro_parallel_branches(self) -> None:
        """MHSA works on Mesh (AIFS-style), still rejects Grid, and Macro dual-branch (Conv + GNN -> Add) runs end-to-end."""
        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")

        # (a) AIFS-style: GridToMesh -> RepeatBlock(LN + MHSA + LN + MLP on Mesh) -> MeshToGrid -> ForecastHead
        aifs_ir = ModelIR(
            name="aifs-hybrid",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="enc", op="GridToMesh", params={"mesh_level": 2, "embed_dim": 64, "k_neighbors": 3}),
                    NodeSpec(id="proc", op="RepeatBlock", params={"ref": "mesh_attn_block", "repeat": 2, "share_weights": False}),
                    NodeSpec(id="dec", op="MeshToGrid", params={"out_dim": 32, "k_neighbors": 3}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                ],
                edges=[
                    EdgeSpec(id="a1", source="in", source_handle="x", target="enc", target_handle="in"),
                    EdgeSpec(id="a2", source="enc", source_handle="out", target="proc", target_handle="in"),
                    EdgeSpec(id="a3", source="proc", source_handle="out", target="dec", target_handle="in"),
                    EdgeSpec(id="a4", source="dec", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="a_skip", source="in", source_handle="prog_last", target="head", target_handle="base"),
                ],
            ),
            subgraphs={
                "mesh_attn_block": GraphSpec(
                    domain="Mesh",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="ln1", op="LayerNorm", params={"eps": 1e-5}),
                        NodeSpec(id="attn", op="MultiHeadSelfAttention", params={"heads": 4, "dropout": 0.0}),
                        NodeSpec(id="add1", op="Add"),
                        NodeSpec(id="ln2", op="LayerNorm", params={"eps": 1e-5}),
                        NodeSpec(id="mlp", op="MLP", params={"ratio": 2, "act": "gelu", "out_dim": 64}),
                        NodeSpec(id="add2", op="Add"),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="e1", source="i", source_handle="out", target="ln1", target_handle="in"),
                        EdgeSpec(id="e2", source="ln1", source_handle="out", target="attn", target_handle="in"),
                        EdgeSpec(id="e3", source="i", source_handle="out", target="add1", target_handle="a"),
                        EdgeSpec(id="e4", source="attn", source_handle="out", target="add1", target_handle="b"),
                        EdgeSpec(id="e5", source="add1", source_handle="out", target="ln2", target_handle="in"),
                        EdgeSpec(id="e6", source="ln2", source_handle="out", target="mlp", target_handle="in"),
                        EdgeSpec(id="e7", source="add1", source_handle="out", target="add2", target_handle="a"),
                        EdgeSpec(id="e8", source="mlp", source_handle="out", target="add2", target_handle="b"),
                        EdgeSpec(id="e9", source="add2", source_handle="out", target="o", target_handle="in"),
                    ],
                ),
            },
        )
        val_aifs = validate_and_infer(aifs_ir, ds)
        self.assertTrue(val_aifs.valid, val_aifs.errors)
        self.assertEqual(val_aifs.subgraph_node_shapes["mesh_attn_block"]["attn"]["out"].domain, "Mesh")
        self.assertEqual(val_aifs.subgraph_node_shapes["mesh_attn_block"]["attn"]["out"].dims, [1, 162, 64])
        self.assertEqual(val_aifs.ln_style, "pre")
        self.assertGreater(val_aifs.estimated_vram_gb, 0.4)
        aifs_code = generate_pytorch_code(aifs_ir, ds)
        ast.parse(aifs_code)
        self.assertIn("MultiHeadSelfAttention(64, heads=4", aifs_code)

        # (b) MHSA must still reject Grid domain directly
        bad_grid_attn = ModelIR(
            name="bad-grid-attn",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="proj", op="Linear", params={"out_dim": 32}),
                    NodeSpec(id="attn", op="MultiHeadSelfAttention", params={"heads": 4, "dropout": 0.0}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "direct"}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="proj", target_handle="in"),
                    EdgeSpec(id="e2", source="proj", source_handle="out", target="attn", target_handle="in"),
                    EdgeSpec(id="e3", source="attn", source_handle="out", target="head", target_handle="delta"),
                ],
            ),
            subgraphs={},
        )
        val_bad = validate_and_infer(bad_grid_attn, ds)
        self.assertFalse(val_bad.valid)
        self.assertTrue(any("Tokens または Mesh" in err for err in val_bad.errors))

        # (c) Macro parallel dual-branch: CircularConv2d branch + GridToMesh -> MeshGraphConv -> MeshToGrid merged via Macro Add
        dual_ir = ModelIR(
            name="macro-dual-conv-gnn",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="conv_br", op="CircularConv2d", params={"kernel_size": 3, "out_dim": 32, "pad_mode": "spherical"}),
                    NodeSpec(id="g2m", op="GridToMesh", params={"mesh_level": 1, "embed_dim": 32, "k_neighbors": 3}),
                    NodeSpec(id="mpnn", op="MeshGraphConv", params={"multimesh": True, "aggr": "mean"}),
                    NodeSpec(id="m2g", op="MeshToGrid", params={"out_dim": 32, "k_neighbors": 3}),
                    NodeSpec(id="merge", op="Add"),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                ],
                edges=[
                    EdgeSpec(id="d1", source="in", source_handle="x", target="conv_br", target_handle="in"),
                    EdgeSpec(id="d2", source="in", source_handle="x", target="g2m", target_handle="in"),
                    EdgeSpec(id="d3", source="g2m", source_handle="out", target="mpnn", target_handle="in"),
                    EdgeSpec(id="d4", source="mpnn", source_handle="out", target="m2g", target_handle="in"),
                    EdgeSpec(id="d5", source="conv_br", source_handle="out", target="merge", target_handle="a"),
                    EdgeSpec(id="d6", source="m2g", source_handle="out", target="merge", target_handle="b"),
                    EdgeSpec(id="d7", source="merge", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="d_skip", source="in", source_handle="prog_last", target="head", target_handle="base"),
                ],
            ),
            subgraphs={},
        )
        val_dual = validate_and_infer(dual_ir, ds)
        self.assertTrue(val_dual.valid, val_dual.errors)
        self.assertEqual(val_dual.macro_node_shapes["merge"]["out"].dims, [1, 32, 64, 32])
        dual_code = generate_pytorch_code(dual_ir, ds)
        ast.parse(dual_code)

        if server.TORCH_AVAILABLE:
            from weather_toy.graph.compiler import real_dry_run

            dry_aifs = real_dry_run(aifs_ir, ds)
            self.assertTrue(dry_aifs["torch_verified"])
            self.assertFalse(dry_aifs["has_nan"])
            self.assertEqual(dry_aifs["output_shape"], [2, 32, 64, 1])
            self.assertEqual(dry_aifs["actual_params"], val_aifs.total_params)

            dry_dual = real_dry_run(dual_ir, ds)
            self.assertTrue(dry_dual["torch_verified"])
            self.assertFalse(dry_dual["has_nan"])
            self.assertEqual(dry_dual["output_shape"], [2, 32, 64, 1])
            self.assertEqual(dry_dual["actual_params"], val_dual.total_params)

    def test_japanese_model_slugs_do_not_collide_and_crud_is_idempotent(self) -> None:
        self.assertEqual(server._safe_slug("tiny_vit"), "tiny_vit")
        self.assertEqual(server._safe_slug("my-unet-01"), "my-unet-01")

        tmp = tempfile.TemporaryDirectory()
        prev_work = os.environ.get("WEATHER_TOY_WORK_DIR")
        os.environ["WEATHER_TOY_WORK_DIR"] = tmp.name
        try:
            app = server.create_app()
            raw = json.loads((PRESETS_DIR / "tiny_unet.json").read_text(encoding="utf-8"))
            names = ["UNet型", "UNet型改", "自作モデル", "実験モデル"]
            ids: list[str] = []
            for name in names:
                ir = dict(raw, name=name)
                st, _, body = _asgi_request(app, "POST", "/api/models", json_body={"ir": ir})
                self.assertEqual(st, 200, body.decode("utf-8", errors="replace"))
                ids.append(json.loads(body)["id"])

            self.assertEqual(len(set(ids)), len(names), f"Slug collision detected: {ids}")

            st, _, list_body = _asgi_request(app, "GET", "/api/models")
            self.assertEqual(st, 200)
            listed = {m["id"]: m for m in json.loads(list_body)}
            self.assertEqual(set(listed.keys()), set(ids))

            # Idempotent PATCH and DELETE on non-ASCII-derived ID
            target_id = ids[0]
            st, _, patch_body = _asgi_request(
                app,
                "PATCH",
                f"/api/models/{target_id}",
                json_body={"folder": "実験", "description": "updated"},
            )
            self.assertEqual(st, 200, patch_body.decode("utf-8", errors="replace"))
            patched = json.loads(patch_body)
            self.assertEqual(patched["id"], target_id)
            self.assertEqual(patched["folder"], "実験")
            self.assertEqual(patched["ir"]["description"], "updated")

            st, _, del_body = _asgi_request(app, "DELETE", f"/api/models/{target_id}")
            self.assertEqual(st, 200, del_body.decode("utf-8", errors="replace"))
            self.assertEqual(json.loads(del_body)["deleted"], target_id)

            _, _, after_body = _asgi_request(app, "GET", "/api/models")
            remaining_ids = {m["id"] for m in json.loads(after_body)}
            self.assertEqual(remaining_ids, set(ids[1:]))
        finally:
            if prev_work is None:
                os.environ.pop("WEATHER_TOY_WORK_DIR", None)
            else:
                os.environ["WEATHER_TOY_WORK_DIR"] = prev_work
            tmp.cleanup()

    def test_codegen_non_ascii_digit_names_unwired_ops_and_orphans(self) -> None:
        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
        base_raw = json.loads((PRESETS_DIR / "tiny_unet.json").read_text(encoding="utf-8"))

        for model_name in ("モデル1", "1st_unet", "日本語モデル", "stem_block"):
            ir = ModelIR.model_validate(dict(base_raw, name=model_name))
            code = generate_pytorch_code(ir, ds)
            ast.parse(code)

        # Unwired Macro Add / Concat / LayerScaleAdd must not crash codegen
        unwired_ir = ModelIR(
            name="unwired-macro-ops",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="lin", op="Linear", params={"out_dim": 16}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                    NodeSpec(id="u_add", op="Add"),
                    NodeSpec(id="u_cat", op="Concat"),
                    NodeSpec(id="u_lsa", op="LayerScaleAdd", params={"init_value": 0.1}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="lin", target_handle="in"),
                    EdgeSpec(id="e2", source="lin", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="e3", source="in", source_handle="prog_last", target="head", target_handle="base"),
                ],
            ),
            subgraphs={},
        )
        unwired_code = generate_pytorch_code(unwired_ir, ds)
        ast.parse(unwired_code)

        # Orphaned subgraph is excluded from generated .py and warnings
        orphan_ir = ModelIR.model_validate(base_raw)
        orphan_ir.subgraphs["orphan_vit_sg"] = GraphSpec(
            domain="Grid",
            nodes=[
                NodeSpec(id="oi", op="Input", params={"port": "in"}),
                NodeSpec(id="op", op="PatchEmbed", params={"patch_size": 1, "embed_dim": 64, "pos_embed": "sin2d"}),
                NodeSpec(id="oo", op="Output", params={"port": "out"}),
            ],
            edges=[
                EdgeSpec(id="oe1", source="oi", source_handle="out", target="op", target_handle="in"),
                EdgeSpec(id="oe2", source="op", source_handle="out", target="oo", target_handle="in"),
            ],
        )
        val_orphan = validate_and_infer(orphan_ir, ds)
        self.assertTrue(val_orphan.valid, val_orphan.errors)
        self.assertNotIn("VIT_TOKEN_EXPLOSION", {w.code for w in val_orphan.warnings})
        orphan_code = generate_pytorch_code(orphan_ir, ds)
        ast.parse(orphan_code)
        self.assertNotIn("class OrphanVitSg", orphan_code)

        # Generated grid_unit_xyz uses N->S latitude ordering
        self.assertIn("torch.linspace(0.5 * math.pi, -0.5 * math.pi", orphan_code)
        self.assertIn("torch.linspace(0.5 * math.pi - 0.5 * step, -0.5 * math.pi + 0.5 * step", orphan_code)

    def test_repeat_block_shape_invariance_and_duplicate_subgraph_ref(self) -> None:
        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")

        # RepeatBlock (repeat=3) with channel-changing subgraph must fail validation
        rep_ir = ModelIR(
            name="bad-repeat-shape",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="proc", op="RepeatBlock", params={"ref": "grow_sg", "repeat": 3}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "direct"}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="proc", target_handle="in"),
                    EdgeSpec(id="e2", source="proc", source_handle="out", target="head", target_handle="delta"),
                ],
            ),
            subgraphs={
                "grow_sg": GraphSpec(
                    domain="Grid",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="l", op="Linear", params={"out_dim": 64}),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="s1", source="i", source_handle="out", target="l", target_handle="in"),
                        EdgeSpec(id="s2", source="l", source_handle="out", target="o", target_handle="in"),
                    ],
                )
            },
        )
        val_rep = validate_and_infer(rep_ir, ds)
        self.assertFalse(val_rep.valid)
        self.assertTrue(any("RepeatBlock" in err and "一致" in err for err in val_rep.errors), val_rep.errors)

        # Duplicate subgraph ref with mismatched input dimensions must fail validation
        dup_ir = ModelIR(
            name="bad-dup-ref",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="s1", op="Subgraph", params={"ref": "shared_sg"}),
                    NodeSpec(id="s2", op="Subgraph", params={"ref": "shared_sg"}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "direct"}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="s1", target_handle="in"),
                    EdgeSpec(id="e2", source="s1", source_handle="out", target="s2", target_handle="in"),
                    EdgeSpec(id="e3", source="s2", source_handle="out", target="head", target_handle="delta"),
                ],
            ),
            subgraphs={
                "shared_sg": GraphSpec(
                    domain="Grid",
                    nodes=[
                        NodeSpec(id="i", op="Input", params={"port": "in"}),
                        NodeSpec(id="l", op="Linear", params={"out_dim": 32}),
                        NodeSpec(id="o", op="Output", params={"port": "out"}),
                    ],
                    edges=[
                        EdgeSpec(id="sg1", source="i", source_handle="out", target="l", target_handle="in"),
                        EdgeSpec(id="sg2", source="l", source_handle="out", target="o", target_handle="in"),
                    ],
                )
            },
        )
        val_dup = validate_and_infer(dup_ir, ds)
        self.assertFalse(val_dup.valid)
        self.assertTrue(any("異なる入力形状" in err for err in val_dup.errors), val_dup.errors)

    def test_grid_unit_xyz_ns_order_and_dangling_macro_branch_forward(self) -> None:
        if not server.TORCH_AVAILABLE:
            self.skipTest("torch not installed")
        import torch
        from weather_toy.graph.compiler import compile_model
        from weather_toy.graph.ops import grid_unit_xyz

        for lat, lon in ((32, 64), (121, 240)):
            xyz = grid_unit_xyz(lat, lon).view(lat, lon, 3)
            self.assertGreater(float(xyz[0, 0, 2]), 0.0)
            self.assertLess(float(xyz[-1, 0, 2]), 0.0)

        ds = DatasetConfig(variables=["Z500"], history_steps=2, resolution="64x32")
        ir = ModelIR(
            name="dangling-macro-branch",
            macro_graph=GraphSpec(
                nodes=[
                    NodeSpec(id="in", op="WeatherInput", params={"history_steps": 2, "static": True, "forcing": True}),
                    NodeSpec(id="p", op="Linear", params={"out_dim": 16}),
                    NodeSpec(id="head", op="ForecastHead", params={"mode": "residual_diff_norm"}),
                    NodeSpec(id="dangling", op="Linear", params={"out_dim": 24}),
                ],
                edges=[
                    EdgeSpec(id="e1", source="in", source_handle="x", target="p", target_handle="in"),
                    EdgeSpec(id="e2", source="p", source_handle="out", target="head", target_handle="delta"),
                    EdgeSpec(id="e3", source="in", source_handle="prog_last", target="head", target_handle="base"),
                    EdgeSpec(id="e4", source="in", source_handle="x", target="dangling", target_handle="in"),
                ],
            ),
            subgraphs={},
        )
        val = validate_and_infer(ir, ds)
        self.assertTrue(val.valid, val.errors)
        code = generate_pytorch_code(ir, ds)
        ast.parse(code)
        self.assertIn("return h_head", code)

        model = compile_model(ir, ds)
        c_in = val.macro_node_shapes["in"]["x"].dims[-1]
        y = model(torch.randn(2, 32, 64, c_in), torch.randn(2, 32, 64, 1))
        self.assertEqual(tuple(y.shape), (2, 32, 64, 1))

    def test_all_presets_validate_match_params_codegen_exec_and_enu_equivariance(self) -> None:
        """All 4 presets validate across 3 resolutions, match exact params, execute generated code, and ENU features are lon-equivariant."""
        import math

        presets = server.load_presets()
        self.assertGreaterEqual(len(presets), 4)
        ds_default = DatasetConfig()
        self.assertEqual(ds_default.variables, ["Z500", "T850", "U500", "V500", "MSLP"])
        self.assertEqual((ds_default.start_year, ds_default.end_year, ds_default.train_end_year, ds_default.val_year), (2015, 2020, 2018, 2019))

        for ir in presets[:4]:
            for res in ("64x32", "128x64", "240x121"):
                ds = DatasetConfig(resolution=res)
                val = validate_and_infer(ir, ds, batch_size=32, max_rollout_steps=4, vram_budget_gb=12.0)
                self.assertTrue(val.valid, f"{ir.name}@{res} invalid: {val.errors}")
                if res == "64x32":
                    self.assertNotIn(
                        "VRAM_ROLLOUT_IMPOSSIBLE",
                        {w.code for w in val.warnings},
                        f"{ir.name}@64x32 triggered VRAM_ROLLOUT_IMPOSSIBLE: {val.warnings}",
                    )

        if not server.TORCH_AVAILABLE:
            return

        import torch
        from weather_toy.graph.compiler import real_dry_run
        from weather_toy.graph.ops import local_tangent_edge_attr

        # ENU longitudinal equivariance under arbitrary rotations around Z-axis
        base_dst = torch.tensor([[math.cos(0.6), 0.0, math.sin(0.6)]], dtype=torch.float32)
        base_src = torch.tensor([[math.cos(0.65) * math.cos(0.12), math.cos(0.65) * math.sin(0.12), math.sin(0.65)]], dtype=torch.float32)
        ref_e, ref_d = local_tangent_edge_attr(base_src, base_dst)
        for deg in (37.0, 90.0, 180.0, 273.5):
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
            rot_e, rot_d = local_tangent_edge_attr(base_src @ rz.T, base_dst @ rz.T)
            self.assertTrue(torch.allclose(ref_e, rot_e, atol=1e-5), f"ENU mismatch at {deg} deg: {ref_e} vs {rot_e}")
            self.assertTrue(torch.allclose(ref_d, rot_d, atol=1e-5))

        # Exact param match + standalone generated code exec/forward/backward for all 4 presets
        ds_64 = DatasetConfig(resolution="64x32")
        c_prog = len(ds_64.variables)
        expected_c_in = c_prog * ds_64.history_steps + ds_64.static_channel_count() + ds_64.forcing_channel_count()
        for ir in presets[:4]:
            val = validate_and_infer(ir, ds_64, batch_size=32, max_rollout_steps=4, vram_budget_gb=12.0)
            dry = real_dry_run(ir, ds_64)
            self.assertTrue(dry["torch_verified"])
            self.assertFalse(dry["has_nan"], f"NaN in {ir.name}")
            self.assertEqual(dry["output_shape"], [2, 32, 64, c_prog])
            self.assertEqual(
                dry["actual_params"],
                val.total_params,
                f"Param mismatch for {ir.name}: actual={dry['actual_params']} vs schema={val.total_params}",
            )

            code = generate_pytorch_code(ir, ds_64)
            ast.parse(code)
            ns: dict[str, Any] = {}
            exec(compile(code, f"codegen_{ir.name}.py", "exec"), ns)
            # Identify the generated top-level model class matching the snippet at EOF
            top_cls = None
            for line in reversed(code.splitlines()):
                if line.startswith("class ") and "(nn.Module):" in line:
                    cls_name = line.split()[1].split("(")[0]
                    top_cls = ns[cls_name]
                    break
            self.assertIsNotNone(top_cls, f"No top-level class found for {ir.name}")
            gen_model = top_cls()
            x = torch.randn(2, 32, 64, expected_c_in)
            base = torch.randn(2, 32, 64, c_prog)
            y = gen_model(x, prog_last=base)
            self.assertEqual(tuple(y.shape), (2, 32, 64, c_prog), f"Codegen shape mismatch for {ir.name}")
            self.assertFalse(bool(torch.isnan(y).any().item()), f"Codegen NaN for {ir.name}")
            y.pow(2).mean().backward()


if __name__ == "__main__":
    unittest.main()
