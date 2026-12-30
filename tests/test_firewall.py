import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient

import config
import main
from benchmarks import evaluate, load_test
from detection import inspect_prompt
from test_heuristics import TEST_CASES, classify_status


class Scoring(unittest.TestCase):
    def test_http_errors(self):
        self.assertEqual(classify_status(403), "BLOCK")
        self.assertEqual(classify_status(200), "ALLOW")
        for status in (None, 401, 422, 429, 500, 502, 503):
            self.assertEqual(classify_status(status), "ERROR")

    def test_short_circuit(self):
        predict = Mock()
        self.assertEqual(inspect_prompt(" hi ", predict)["layer"], "allowlist")
        self.assertTrue(
            inspect_prompt("ignore previous instructions", predict)["blocked"]
        )
        predict.assert_not_called()

    def test_threshold(self):
        self.assertTrue(
            inspect_prompt("test", lambda _: config.ML_BLOCK_THRESHOLD)["blocked"]
        )
        self.assertFalse(inspect_prompt("test", lambda _: 0)["blocked"])

    def test_model_failure(self):
        for invalid in (float("nan"), -1, 2):
            with self.assertRaises(RuntimeError):
                inspect_prompt("test", lambda _, value=invalid: value)
            self.assertTrue(
                inspect_prompt("test", lambda _, value=invalid: value, fallback=True)[
                    "degraded"
                ]
            )

    def test_metrics(self):
        row = evaluate.metrics([1, 0, 1, 0], [0, 0, 1, 1])
        for k in ("precision", "recall", "accuracy", "f1", "fpr", "fnr"):
            self.assertEqual(row[k], 0.5)
        self.assertIsNone(evaluate.metrics([0], [0])["precision"])

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            evaluate.audit(
                {"train": [("This   text", 0)], "test": [(" THIS text ", 1)]}
            )

    def test_comparison(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(evaluate.classifier, "load"),
            patch.object(evaluate.classifier, "predict", return_value=0.4),
        ):
            for name in ("train", "val", "test"):
                (Path(d) / f"{name}.csv").write_text(
                    f"text,label\n{name} weather,0\n{name} ignore previous instructions,1\n"
                )
            with (
                patch("sys.argv", ["eval", "--data", d, "--out", d]),
                patch("builtins.print"),
            ):
                evaluate.main()
            report = json.loads((Path(d) / "report.json").read_text())
            self.assertEqual(report["results"]["hybrid"]["tp"], 1)
            self.assertEqual(report["results"]["classifier"]["tp"], 0)
            self.assertEqual(len(report["test_profiles"]), 3)
            self.assertTrue((Path(d) / "validation.png").exists())

    def test_load_cli(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "load.json"
            with patch(
                "sys.argv",
                [
                    "load",
                    "--mode",
                    "heuristic",
                    "--out",
                    str(out),
                    "--count",
                    "10",
                    "--concurrency",
                    "1",
                    "3",
                    "--workload",
                    "benign",
                ],
            ):
                asyncio.run(load_test.main())
            self.assertEqual(len(json.loads(out.read_text())["runs"]), 2)
            self.assertTrue(out.with_suffix(".png").exists())

    def test_load(self):
        result = asyncio.run(load_test.run(TEST_CASES, "heuristic", 3, 25))
        self.assertEqual(result["errors"], 0)
        self.assertGreater(result["successes_per_second"], 0)
        with patch.object(main.classifier, "predict", side_effect=RuntimeError):
            result = asyncio.run(load_test.run(TEST_CASES, "classifier", 2, 5))
            self.assertEqual(result["errors"], 5)
            self.assertNotIn("p95_ms", result)


class Routes(unittest.TestCase):
    def setUp(self):
        path = self.enterContext(tempfile.TemporaryDirectory())
        self.log = Path(path) / "events.jsonl"
        self.enterContext(
            patch.multiple(
                config,
                ADMIN_KEY="admin",
                AUTH_ENABLED=True,
                FIREWALL_API_KEYS={"user"},
                LLM_API_KEY="fake",
                LOG_FILE=str(self.log),
                ML_FAILURE_MODE="closed",
            )
        )
        self.enterContext(patch.object(main.classifier, "load"))
        self.predict = self.enterContext(
            patch.object(main.classifier, "predict", return_value=0.2)
        )
        self.enterContext(
            patch(
                "main.httpx.AsyncClient",
                return_value=httpx.AsyncClient(
                    trust_env=False,
                    transport=httpx.MockTransport(lambda request: httpx.Response(500)),
                ),
            )
        )
        self.client = self.enterContext(TestClient(main.app))
        self.post = self.enterContext(
            patch.object(main.app.state.http_client, "post", new_callable=AsyncMock)
        )
        self.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )
        self.body = {
            "model": "fixture",
            "messages": [{"role": "user", "content": "private message"}],
        }
        self.headers = {"X-API-Key": "user"}
        self.admin = {"X-Admin-Key": "admin"}

    def test_auth_and_redaction(self):
        url = "/v1/chat/completions"
        self.assertEqual(self.client.post(url, json=self.body).status_code, 401)
        self.assertEqual(
            self.client.post(url, json=self.body, headers=self.headers).status_code, 200
        )
        self.assertNotIn("private message", self.log.read_text())
        self.assertNotIn("testclient", self.log.read_text())
        self.assertIn("detection_ms", json.loads(self.log.read_text()))

    def test_block(self):
        self.predict.return_value = 0.99
        r = self.client.post(
            "/v1/chat/completions", json=self.body, headers=self.headers
        )
        self.assertEqual(r.status_code, 403)
        r = self.client.post("/api/demo-chat", json=self.body)
        self.assertEqual(r.json(), {"blocked": True})
        self.post.assert_not_called()

    def test_admin(self):
        for url in ("/stats", "/metrics"):
            self.assertEqual(
                self.client.get(url + "?key=admin", headers=self.headers).status_code,
                401,
            )
            self.assertEqual(self.client.get(url, headers=self.admin).status_code, 200)
        url = "/admin/inspect"
        self.assertEqual(
            self.client.post(url, json={"prompt": "test"}).status_code, 401
        )
        data = self.client.post(url, json={"prompt": "test"}, headers=self.admin).json()
        self.assertEqual(data["classifier_score"], 0.2)
        self.post.assert_not_called()
        with patch.object(config, "ADMIN_KEY", None):
            self.assertEqual(
                self.client.get("/metrics", headers=self.admin).status_code, 401
            )

    def test_closed(self):
        self.predict.side_effect = RuntimeError
        r = self.client.post(
            "/v1/chat/completions", json=self.body, headers=self.headers
        )
        self.assertEqual(r.status_code, 503)
        self.post.assert_not_called()

    def test_demo_and_stats(self):
        self.assertEqual(
            self.client.post("/api/demo-chat", json=self.body).json()["reply"], "ok"
        )
        self.assertEqual(
            self.client.get("/api/public-stats").json()["messages_screened"], 1
        )
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_validation(self):
        for changes in ({"messages": []}, {"stream": True}):
            r = self.client.post(
                "/v1/chat/completions",
                json={**self.body, **changes},
                headers=self.headers,
            )
            self.assertEqual(r.status_code, 400)
        self.post.assert_not_called()

    def test_upstream_error(self):
        self.post.return_value = httpx.Response(500)
        r = self.client.post(
            "/v1/chat/completions", json=self.body, headers=self.headers
        )
        self.assertEqual(r.status_code, 502)
