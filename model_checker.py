"""Optional semantic retrieval followed by natural language inference (NLI)."""

from __future__ import annotations

import re

from grounded import NEGATIVE, number_facts, passages, required_terms, split_claims, split_sentences, tokens


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


def hard_conflict(claim: str, passage: str) -> str | None:
    """Guard against a few high-risk mistakes even when an NLI model is confident."""
    sentences = split_sentences(passage)
    main_i = max(range(len(sentences)), key=lambda i: len(tokens(claim) & tokens(sentences[i])))
    main = sentences[main_i]
    shared_terms = tokens(claim) & tokens(main)
    if (len(shared_terms) >= 2 and
            bool(NEGATIVE.search(claim)) != bool(NEGATIVE.search(main))):
        return "negation differs"
    if number_facts(claim) and not number_facts(claim) <= number_facts(main):
        return "number or time boundary differs"
    conditions = required_terms(main)
    for sentence in sentences[main_i + 1:]:
        if re.search(r"\b(?:is|are) required\b|\bonly if\b|^if\b", sentence, re.I):
            conditions.update(required_terms(sentence))
    missing = conditions - tokens(claim)
    if missing:
        return "policy condition missing: " + ", ".join(sorted(missing))
    return None


class ModelChecker:
    """Load models once and reuse them across checks.

    Encoder embeddings retrieve the top related policy windows. NLI sees each
    window as the premise and the answer claim as the hypothesis. Similarity
    never directly decides support.
    """

    def __init__(self, encoder=None, nli=None, top_k: int = 5,
                 min_similarity: float = 0.25, min_entailment: float = 0.60):
        if encoder is None or nli is None:
            from sentence_transformers import CrossEncoder, SentenceTransformer
            encoder = encoder or SentenceTransformer(EMBEDDING_MODEL)
            nli = nli or CrossEncoder(NLI_MODEL)
        self.encoder = encoder
        self.nli = nli
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.min_entailment = min_entailment
        labels = {str(label).lower(): int(index)
                  for index, label in nli.model.config.id2label.items()}
        needed = {"contradiction", "entailment", "neutral"}
        if not needed <= labels.keys():
            raise ValueError(f"NLI model must expose {sorted(needed)} labels")
        self.labels = labels

    def check(self, reference: str, answer: str) -> list[dict]:
        policy_passages = passages(reference)
        claims = split_claims(answer)
        if not claims:
            return []
        if not policy_passages:
            return [{"claim": claim, "verdict": "unsupported", "evidence": None,
                     "reason": "empty policy"} for claim in claims]

        passage_vectors = self.encoder.encode(policy_passages, normalize_embeddings=True)
        claim_vectors = self.encoder.encode(claims, normalize_embeddings=True)
        similarities = claim_vectors @ passage_vectors.T

        choices = []
        pairs = []
        for claim_i, claim in enumerate(claims):
            ranked = sorted(range(len(policy_passages)),
                            key=lambda i: -float(similarities[claim_i, i]))
            selected = [(i, float(similarities[claim_i, i])) for i in ranked[:self.top_k]
                        if float(similarities[claim_i, i]) >= self.min_similarity]
            choices.append(selected)
            pairs.extend((policy_passages[i], claim) for i, _ in selected)
        scores = self.nli.predict(pairs, apply_softmax=True) if pairs else []

        results = []
        offset = 0
        entailment_i = self.labels["entailment"]
        contradiction_i = self.labels["contradiction"]
        neutral_i = self.labels["neutral"]
        for claim, selected in zip(claims, choices):
            best = None
            claim_scores = scores[offset:offset + len(selected)]
            offset += len(selected)
            for (i, similarity), score in zip(selected, claim_scores):
                entailment = float(score[entailment_i])
                contradiction = float(score[contradiction_i])
                neutral = float(score[neutral_i])
                conflict = hard_conflict(claim, policy_passages[i])
                supported = (conflict is None and entailment >= self.min_entailment
                             and entailment > contradiction and entailment > neutral)
                reason = (conflict or ("NLI entailment" if supported else
                          "NLI contradiction" if contradiction > neutral and contradiction > entailment else
                          "NLI did not establish support"))
                result = {"claim": claim, "verdict": "supported" if supported else "unsupported",
                          "evidence": policy_passages[i], "reason": reason,
                          "similarity": round(similarity, 3),
                          "nli": {"entailment": round(entailment, 3),
                                  "contradiction": round(contradiction, 3),
                                  "neutral": round(neutral, 3)}}
                if best is None:
                    best = result
                if supported:
                    best = result
                    break
            results.append(best or {"claim": claim, "verdict": "unsupported",
                                    "evidence": None, "reason": "no related policy passage found"})
        return results
