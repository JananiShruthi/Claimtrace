# ClaimTrace

A checker for claims in an AI support answer. It takes a plain-text policy and
answer, and returns one verdict per extracted claim with a relevant policy
passage and reason. Python 3.10+ is needed. The default rules backend has no
dependencies; an optional model backend uses local open models and needs no
API key.

## HTTP API

Install the small API dependencies and start the local server:

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive request examples. Or call
`POST /check` directly:

```bash
curl -sS http://127.0.0.1:8000/check \
  -H 'Content-Type: application/json' \
  -d '{"reference":"Shipping costs $5.","answer":"Shipping is free."}'
```

The request fields are `reference`, `answer`, and optional `backend` (`rules`
by default, or `model`). The response has `backend` and a `results` list with
one verdict per claim. `GET /health` returns `{"status":"ok"}`. To use
`"backend":"model"`, also install `requirements-model.txt`. Models load on
the first model request and are reused for later requests.

## Run

From this directory, run all three bundled cases with one command:

```bash
python3 grounded.py demo
```

Check your own UTF-8 text files:

```bash
python3 grounded.py check --reference-file policy.txt --answer-file answer.txt
```

For the model backend, install its optional dependency once and then run:

```bash
python3 -m pip install -r requirements-model.txt
python3 grounded.py demo --backend model
python3 grounded.py check --backend model --reference-file policy.txt --answer-file answer.txt
```

The first model run downloads the public [MiniLM embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [DeBERTa NLI model](https://huggingface.co/cross-encoder/nli-deberta-v3-small)
to the normal Hugging Face cache. Both model cards list Apache 2.0 licenses.
Weights are not included in this repository. Later runs can use the cache
offline.

Use it as a function:

```python
from grounded import check

results = check("Returns are allowed within 30 days.",
                "Returns are allowed after 30 days.")
```

Each result has `claim`, `verdict` (`supported` or `unsupported`), `evidence`
(a passage or `null`), and `reason`. Here, `unsupported` means the supplied
policy did not establish the claim. It does **not** mean the claim is false.
Model results also show retrieval similarity and NLI scores for entailment,
contradiction, and neutral. These scores are diagnostic, not calibrated
probabilities of truth.

## Test

```bash
python3 -m unittest discover -s tests -v
```

After installing the optional dependency and downloading its models, run the
model integration tests with:

```bash
RUN_MODEL_TESTS=1 python3 -m unittest discover -s tests -v
```

## How it works

1. Split the answer into sentences and simple independent clauses.
2. Split policy paragraphs into windows of up to two adjacent sentences, so a
   rule and its nearby condition can be read together.
3. In rules mode, build an inverted index of normalized words and retrieve up
   to five passages per claim, weighting rare shared words more heavily.
   Support then requires enough matching content words and checks for
   negation, numeric time boundaries, and simple conditions.
4. In model mode, MiniLM embeds the policy windows and claims, then retrieves
   the five most similar windows. The DeBERTa cross-encoder reads each
   **policy passage as premise** and **answer claim as hypothesis**. Only an
   entailment score of at least 0.60 that beats contradiction and neutral can
   support a claim. Explicit number and condition checks remain in place.

Model objects are loaded once and reused. Neither backend is a production
search service: model retrieval still compares each claim vector with all
policy vectors. A vector index would be needed for a very large collection.

The three examples cover a supported paraphrase, an unsupported time claim,
and an answer containing one supported and one unsupported claim. The tests
also cover a highly similar contradiction and a missing receipt condition.

## Where it gets things wrong

Rules mode rejects many valid paraphrases. Model mode handles some of them,
such as `Shipping is free` → `Delivery is complimentary`, but still rejects
some others, including `take back` for `return` in one tested example. It can
also be confidently wrong: the NLI model gave high entailment to a refund
claim that omitted an `unopened` condition; the explicit condition check
caught that particular mistake. Other condition phrasing can slip through.

Both modes use a simple clause splitter. For example, `Refunds and exchanges
are allowed` can become a misleading fragment, `Refunds`, plus a second
claim. Two-sentence policy windows can combine unrelated rules. The tool also
does not check which important policy facts the answer omitted. Review a
`supported` verdict against its cited evidence, especially for consequential
decisions.

Given more time, I would improve claim splitting and build a labeled set of
policy/answer examples to tune the thresholds and measure false support.
