import asyncio
import sys
import unittest
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import app  # noqa: E402


class ApiTests(unittest.TestCase):
    def request(self, method, path, **kwargs):
        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport,
                                         base_url="http://testserver") as client:
                return await client.request(method, path, **kwargs)
        return asyncio.run(run())

    def test_check_returns_claim_verdicts_and_evidence(self):
        response = self.request("POST", "/check", json={
            "reference": "Returns are allowed within 30 days. Shipping costs $5.",
            "answer": "Returns are allowed within 30 days. Shipping is free.",
        })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["backend"], "rules")
        self.assertEqual([r["verdict"] for r in body["results"]],
                         ["supported", "unsupported"])
        self.assertIn("Returns", body["results"][0]["evidence"])

    def test_bad_request_is_rejected(self):
        response = self.request("POST", "/check", json={"reference": "", "answer": "Hi"})
        self.assertEqual(response.status_code, 422)

    def test_health(self):
        self.assertEqual(self.request("GET", "/health").json(), {"status": "ok"})
