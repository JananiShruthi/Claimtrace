"""A small, conservative checker for claims against a plain-text policy.

No model or API is required. A verdict of ``unsupported`` means the checker
could not establish the claim from the supplied text; it is not a truth claim.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


WORD = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
CLAUSE_VERB = re.compile(
    r"\b(?:is|are|was|were|can|may|must|will|has|have|do|does|"
    r"accepts?|allows?|requires?|costs?|ships?|refunds?)\b",
    re.I,
)
STOP = {
    "a", "an", "the", "to", "of", "for", "in", "on", "at", "by", "from",
    "and", "or", "is", "are", "was", "were", "be", "been", "can", "may",
    "you", "your", "we", "our", "it", "they", "their", "this", "that",
    "within", "up", "after", "before", "no", "later", "than", "with",
    "without", "if", "only", "all", "any", "as", "per", "an", "a",
    "item", "items", "product", "products", "purchase", "purchases",
}
CANONICAL = {
    "returns": "return", "returned": "return", "returning": "return",
    "refunds": "refund", "refunded": "refund", "refunding": "refund",
    "days": "day", "receipts": "receipt", "orders": "order",
    "accepted": "permit", "accept": "permit", "accepts": "permit",
    "allowed": "permit", "allow": "permit", "allows": "permit",
    "eligible": "permit", "permitted": "permit",
    "costs": "cost", "priced": "cost", "charges": "charge",
    "unopened": "unopened", "unused": "unused",
}
NEGATIVE = re.compile(r"\b(?:no|not|never|without|cannot|can't|won't|denied|prohibited|forbidden)\b", re.I)
NUMBER = re.compile(r"\b(\d+(?:\.\d+)?)\s*(days?|hours?|weeks?|months?|years?)\b", re.I)


def tokens(text: str) -> set[str]:
    """Normalize a few common policy words; deliberately avoid broad synonyms."""
    words = (CANONICAL.get(word, word) for word in WORD.findall(text.lower()))
    return {word for word in words if word not in STOP}


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE.split(text.strip()) if part.strip()]


def split_claims(answer: str) -> list[str]:
    """Split sentences and independent clauses joined by 'and'."""
    result = []
    for sentence in split_sentences(answer):
        for part in re.split(r"\s*;\s*", sentence):
            pieces = re.split(r"\s+and\s+", part, flags=re.I)
            if len(pieces) > 1 and all(CLAUSE_VERB.search(piece) for piece in pieces):
                result.extend(piece.strip(" .") for piece in pieces if piece.strip(" ."))
            elif part.strip(" ."):
                result.append(part.strip())
    return result


def passages(reference: str) -> list[str]:
    """Make adjacent-sentence windows within paragraphs for nearby conditions."""
    result = []
    for paragraph in re.split(r"\n\s*\n", reference.strip()):
        sentences = split_sentences(" ".join(paragraph.split()))
        if len(sentences) == 1:
            result.extend(sentences)
        else:
            result.extend(" ".join(sentences[i:i + 2]) for i in range(len(sentences) - 1))
    return result


def number_facts(text: str) -> set[tuple[str, str, str]]:
    facts = set()
    for match in NUMBER.finditer(text):
        prefix = text[max(0, match.start() - 25):match.start()].lower()
        if re.search(r"(?:after|more than|over|at least)\s*$", prefix):
            relation = "greater_or_equal" if prefix.rstrip().endswith("at least") else "greater"
        elif re.search(r"(?:within|up to|no later than|at most|before)\s*$", prefix):
            relation = "at_most"
        else:
            relation = "exact_or_unspecified"
        unit = match.group(2).lower().rstrip("s")
        facts.add((match.group(1), unit, relation))
    return facts


def required_terms(evidence: str) -> set[str]:
    """Extract a small set of explicit conditions; this is intentionally narrow."""
    required = set()
    for match in re.finditer(r"\bwith\s+(?:a|an|the)?\s*([a-z]+)", evidence, re.I):
        required.update(tokens(match.group(1)))
    for match in re.finditer(r"\b([a-z]+)\s+(?:is|are)\s+required\b", evidence, re.I):
        required.update(tokens(match.group(1)))
    for match in re.finditer(r"\b(?:if|only if|provided(?: that)?)\s+([^,.!?;]+)", evidence, re.I):
        required.update(tokens(match.group(1)))
    return required


def assess(claim: str, evidence: str) -> tuple[bool, str]:
    claim_terms = tokens(claim)
    evidence_terms = tokens(evidence)
    if not claim_terms:
        return False, "no checkable content words"
    coverage = len(claim_terms & evidence_terms) / len(claim_terms)
    if coverage < 0.72:
        return False, "insufficient matching facts"
    sentences = split_sentences(evidence)
    main_i = max(range(len(sentences)), key=lambda i: len(claim_terms & tokens(sentences[i])))
    main = sentences[main_i]
    conditions = required_terms(main)
    for sentence in sentences[main_i + 1:]:
        if re.search(r"\b(?:is|are) required\b|\bonly if\b|^if\b", sentence, re.I):
            conditions.update(required_terms(sentence))
    core_terms = claim_terms - conditions
    if core_terms and len(core_terms & tokens(main)) / len(core_terms) < 0.72:
        return False, "facts appear in different policy statements"
    if bool(NEGATIVE.search(claim)) != bool(NEGATIVE.search(main)):
        return False, "negation differs"
    claim_numbers = number_facts(claim)
    evidence_numbers = number_facts(main)
    if claim_numbers and not claim_numbers <= evidence_numbers:
        return False, "number or time boundary differs"
    missing = conditions - claim_terms
    if missing:
        return False, "policy condition missing: " + ", ".join(sorted(missing))
    return True, "matching facts and explicit conditions"


class PassageIndex:
    """Index passages once; retrieve candidates without scanning every passage per claim."""

    def __init__(self, reference: str):
        self.passages = passages(reference)
        self.terms = [tokens(passage) for passage in self.passages]
        self.postings: dict[str, set[int]] = defaultdict(set)
        for i, terms in enumerate(self.terms):
            for term in terms:
                self.postings[term].add(i)

    def candidates(self, claim: str, limit: int = 5) -> list[int]:
        claim_terms = tokens(claim)
        ids = set().union(*(self.postings.get(term, set()) for term in claim_terms)) if claim_terms else set()
        count = len(self.passages)
        def score(i: int) -> float:
            return sum(math.log(1 + (count + 1) / (1 + len(self.postings[term])))
                       for term in claim_terms & self.terms[i])
        return sorted(ids, key=lambda i: (-score(i), i))[:limit]


def check(reference: str, answer: str) -> list[dict[str, str | None]]:
    """Return a verdict and cited passage for every extracted answer claim."""
    index = PassageIndex(reference)
    results = []
    for claim in split_claims(answer):
        candidates = index.candidates(claim)
        best = None
        for i in candidates:
            supported, reason = assess(claim, index.passages[i])
            if best is None:
                best = (index.passages[i], reason, supported)
            if supported:
                best = (index.passages[i], reason, supported)
                break
        results.append({
            "claim": claim,
            "verdict": "supported" if best and best[2] else "unsupported",
            "evidence": best[0] if best else None,
            "reason": best[1] if best else "no related policy passage found",
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Check AI answer claims against a policy")
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("check", help="check two UTF-8 text files")
    command.add_argument("--reference-file", type=Path, required=True)
    command.add_argument("--answer-file", type=Path, required=True)
    command.add_argument("--backend", choices=("rules", "model"), default="rules")
    demo = sub.add_parser("demo", help="run the three bundled examples")
    demo.add_argument("--backend", choices=("rules", "model"), default="rules")
    args = parser.parse_args()
    if args.backend == "model":
        from model_checker import ModelChecker
        checker = ModelChecker().check
    else:
        checker = check
    if args.command == "demo":
        base = Path(__file__).resolve().parent / "examples"
        reference = (base / "policy.txt").read_text(encoding="utf-8")
        output = {name: checker(reference, (base / f"{name}.txt").read_text(encoding="utf-8"))
                  for name in ("supported", "unsupported", "mixed")}
    else:
        output = checker(args.reference_file.read_text(encoding="utf-8"),
                         args.answer_file.read_text(encoding="utf-8"))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
