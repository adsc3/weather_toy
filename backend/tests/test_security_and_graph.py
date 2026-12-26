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


if __name__ == "__main__":
    unittest.main()
