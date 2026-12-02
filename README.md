# Grounded or not

A small, conservative checker for claims in an AI support answer. It takes a
plain-text policy and answer, and returns one verdict per extracted claim with
the most relevant policy passage and a reason. It needs Python 3.10+ and no
API key, packages, or model download.

## Run

From this directory, run all three bundled cases with one command:

```bash
python3 grounded.py demo
```

Check your own UTF-8 text files:

```bash
python3 grounded.py check --reference-file policy.txt --answer-file answer.txt
```

Use it as a function:

```python
from grounded import check

results = check("Returns are allowed within 30 days.",
                "Returns are allowed after 30 days.")
```

Each result has `claim`, `verdict` (`supported` or `unsupported`), `evidence`
(a passage or `null`), and `reason`. Here, `unsupported` means the supplied
policy did not establish the claim. It does **not** mean the claim is false.

## Test

```bash
python3 -m unittest discover -s tests -v
```

## How it works

1. Split the answer into sentences and simple independent clauses.
2. Split policy paragraphs into windows of up to two adjacent sentences, so a
   rule and its nearby condition can be read together.
3. Build an inverted index of normalized words. Retrieve up to five passages
   per claim, with rare shared words weighted more heavily. The index avoids a
   full document scan for every claim.
4. Mark a claim supported only if a candidate has enough matching content
   words and passes explicit checks for negation, numeric time boundaries, and
   simple conditions such as `with a receipt` or `a receipt is required`.

The three examples cover a supported paraphrase, an unsupported time claim,
and an answer containing one supported and one unsupported claim. The tests
also cover a highly similar contradiction and a missing receipt condition.

## Where it gets things wrong

This is a heuristic, not a general entailment model. It can reject valid
paraphrases that use unfamiliar words. It can accept a claim when a subtle
condition is phrased outside the patterns above. A two-sentence window can
also combine unrelated neighboring rules, and simple clause splitting misses
some compound claims. A `supported` verdict should therefore be reviewed
against the cited evidence, especially for consequential decisions.

Given more time, I would test a local semantic retriever on a fresh machine
and add it as an optional passage-ranking mode. I would keep the explicit
support checks: related passages alone do not prove a claim.
