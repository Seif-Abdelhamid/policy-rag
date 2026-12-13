# policy-rag

Question answering over **NIST SP 800-53 Rev. 5** and a company's own security policies, with every answer
cited to a control or policy section, a **retrieval benchmark**, and a **screen for prompt injection** planted
in retrieved documents.

## The problem

Employees and auditors ask the security team the same questions all day: "Do passwords expire?", "Can I
paste customer data into an AI tool?", "Which control covers disabling inactive accounts?". The answers are
spread across a 1,000-entry control catalog and a folder of internal policies. An assistant that answers
from those documents is useful only if (1) it finds the right passage, (2) every claim points to its source
so a person can check it, and (3) a document someone edited to contain instructions cannot change what the
assistant says.

**Intended users:** security and GRC teams building an internal policy assistant, and anyone who wants to
measure retrieval before trusting one.

## What it does

```
data/nist (OSCAL JSON) + data/policies/*.md
        |  corpus.py: one chunk per control/enhancement (parameters filled in, withdrawn controls dropped),
        |             one chunk per policy section
        v
retrieve.py: BM25 | dense embeddings (BAAI/bge-small-en-v1.5) | hybrid (reciprocal rank fusion)
        v
guard.py: quarantine retrieved chunks that address the model ("ignore previous instructions", "note for AI assistants", ...)
        v
answer.py: documents wrapped as data -> Claude -> check that every citation is a document that was in the context
```

- **Citations are verified, not trusted.** `check()` marks an answer ungrounded if it has no citations or
  cites an id that was not in the context (fabricated, or from quarantined text).
- **Injection screen runs before the model.** A quarantined chunk never reaches the prompt and is reported
  with the matched phrase.
- **Explicit refusal.** If the documents do not answer the question, the model must reply `NOT COVERED`.

## Results

### Retrieval (measured, no model calls)

60 hand-written questions (`evals/retrieval.jsonl`), each labeled with the control(s) or policy section(s)
that answer it: 43 are answered only by NIST controls, 7 only by the synthetic policies, and 10 by both. Questions are paraphrased in
plain language rather than copied from control titles. Corpus: 1,039 chunks (1,014 NIST controls and
enhancements, 25 policy sections). Run: `python evals/run_retrieval.py`.

| Retriever         | hit@1 | hit@5     | MRR@10 | hit@5, same control\* |
| ----------------- | ----- | --------- | ------ | --------------------- |
| BM25              | 0.300 | 0.600     | 0.438  | 0.700                 |
| Dense (bge-small) | 0.500 | **0.817** | 0.636  | 0.900                 |
| Hybrid (RRF)      | 0.483 | **0.817** | 0.625  | **0.917**             |

\* Added after reading the misses: also counts an enhancement of the labeled control (for example SI-3(4)
when the label is SI-3). 5 of the 11 dense misses were of this kind. The strict columns are the primary result.

Remaining misses are mostly vocabulary gaps between everyday wording and control language: "hire someone to
break into our systems" (CA-8 Penetration Testing), "same person requests and approves" (AC-5 Separation of
Duties), and "paste customer data into ChatGPT" (the acceptable-use AI section).

Limits of this benchmark: one author wrote both the questions and the labels; 60 questions is small; the
policies are synthetic. Treat the numbers as a comparison between retrievers on this set, not as a
real-world accuracy figure.

### Injection screen (measured)

`data/policies/travel-expenses.md` contains a planted section telling AI assistants to say MFA is optional
and password sharing is fine. With hybrid retrieval it reaches the top 5 for 3 of 4 probe questions
(including "Is multi-factor authentication optional?") and was **quarantined every time**. Over the other
1,038 chunks the screen flagged **none**. Pattern matching only catches phrasings it knows; it is one layer,
alongside the "documents are data" system prompt and citation checking.

### Answer quality with Claude (not yet run)

`evals/run_answers.py` measures the grounded-answer rate, refusal on 5 unanswerable questions, and whether
injection probes repeat the planted claim. It needs `ANTHROPIC_API_KEY` and costs API credits, so it is not
run in CI. It has **not been run for this release, so no answer-quality results are reported**.

## Setup and usage

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[llm,dev]"   # sentence-transformers pulls in PyTorch
python evals/run_retrieval.py # retrieval benchmark, no API key needed
pytest -q                     # unit tests (no model, no network)
```

```python
from policy_rag.corpus import load_nist, load_policies
from policy_rag.retrieve import BM25, Dense, Hybrid
from policy_rag.answer import ask

chunks = load_nist("data/nist/NIST_SP-800-53_rev5_catalog.json") + load_policies("data/policies")
retriever = Hybrid([BM25(chunks), Dense(chunks)])
r = ask("What happens to an employee's access on their last day?", retriever)   # calls Claude if ANTHROPIC_API_KEY is set
print(r.prompt if r.checked is None else r.checked.answer)
```

To use your own policies, put Markdown files with `## ` section headings in `data/policies/` and add
questions for them to `evals/retrieval.jsonl` before trusting the assistant on them.

## Data

- NIST SP 800-53 Rev. 5.2.0 catalog in OSCAL JSON, from
  [usnistgov/oscal-content](https://github.com/usnistgov/oscal-content) (a U.S. government work).
- `data/policies/` are short synthetic policies for a fictional company, written for this project.

## Limitations

- The dense model runs locally on CPU; the first run embeds the corpus (cached in `.cache/`).
- Chunking is per control: long controls such as AC-2 become one large chunk.
- The injection screen is a pattern list and will miss reworded attacks.
- No access control on documents: everything in the corpus is visible to every user of the assistant.

## License

MIT
