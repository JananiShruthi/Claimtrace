"""Run with RUN_MODEL_TESTS=1 after installing the optional model dependencies."""

import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@unittest.skipUnless(os.getenv("RUN_MODEL_TESTS") == "1", "set RUN_MODEL_TESTS=1")
class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model_checker import ModelChecker
        cls.checker = ModelChecker()

    def test_paraphrase_which_rules_miss(self):
        result = self.checker.check("Shipping is free.", "Delivery is complimentary.")
        self.assertEqual(result[0]["verdict"], "supported")

    def test_high_similarity_contradiction(self):
        result = self.checker.check("Returns are accepted within 30 days.",
                                    "Returns are accepted after 30 days.")
        self.assertEqual(result[0]["verdict"], "unsupported")

    def test_condition_that_nli_alone_misses(self):
        result = self.checker.check(
            "Refunds are available within 30 days provided the item is unopened.",
            "Refunds are available within 30 days.")
        self.assertEqual(result[0]["verdict"], "unsupported")

    def test_negated_paraphrase(self):
        result = self.checker.check("The store is closed on Sundays.",
                                    "The shop does not open on Sunday.")
        self.assertEqual(result[0]["verdict"], "supported")

    def test_model_backend_through_api(self):
        from api import app

        async def request():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport,
                                         base_url="http://testserver") as client:
                return await client.post("/check", json={
                    "reference": "Shipping is free.",
                    "answer": "Delivery is complimentary.",
                    "backend": "model",
                })

        with patch("api.get_model_checker", return_value=self.checker):
            response = asyncio.run(request())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"][0]["verdict"], "supported")
