import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded import check, split_claims  # noqa: E402


class GroundedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = (ROOT / "examples/policy.txt").read_text(encoding="utf-8")

    def example(self, name):
        answer = (ROOT / f"examples/{name}.txt").read_text(encoding="utf-8")
        return check(self.reference, answer)

    def test_required_examples(self):
        supported = self.example("supported")
        unsupported = self.example("unsupported")
        mixed = self.example("mixed")
        self.assertEqual([r["verdict"] for r in supported], ["supported"])
        self.assertEqual([r["verdict"] for r in unsupported], ["unsupported"])
        self.assertEqual([r["verdict"] for r in mixed], ["supported", "unsupported"])
        self.assertIn("receipt", supported[0]["evidence"].lower())

    def test_similar_but_conflicting_time_boundary(self):
        result = check("Refunds are allowed within 30 days.",
                       "Refunds are allowed after 30 days.")
        self.assertEqual(result[0]["verdict"], "unsupported")
        self.assertEqual(result[0]["reason"], "number or time boundary differs")

    def test_missing_condition_changes_scope(self):
        result = check("Refunds are available within 30 days with a receipt.",
                       "Refunds are available within 30 days.")
        self.assertEqual(result[0]["verdict"], "unsupported")
        self.assertIn("receipt", result[0]["reason"])

    def test_independent_clauses_get_independent_verdicts(self):
        claims = split_claims("Returns are allowed within 30 days and shipping is free.")
        self.assertEqual(len(claims), 2)

    def test_neighboring_rule_does_not_supply_unrelated_fact_or_negation(self):
        reference = "Returns are accepted. Shipping is not free."
        self.assertEqual(check(reference, "Returns are accepted.")[0]["verdict"], "supported")
        self.assertEqual(check(reference, "Returns are free.")[0]["verdict"], "unsupported")

    def test_without_receipt_contradicts_required_receipt(self):
        result = check("Returns are accepted within 30 days with a receipt.",
                       "Returns are accepted within 30 days without a receipt.")
        self.assertEqual(result[0]["verdict"], "unsupported")

    def test_provided_condition_is_not_ignored(self):
        result = check("Refunds are available within 30 days provided the item is unopened.",
                       "Refunds are available within 30 days.")
        self.assertEqual(result[0]["verdict"], "unsupported")


if __name__ == "__main__":
    unittest.main()
