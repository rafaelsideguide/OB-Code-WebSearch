# AGENTS.md

Commands, from the repo root.

```sh
uv venv && uv pip install -r requirements.txt
.venv/bin/python -B -m harness.answer data/questions.jsonl   # offline selftest, no API keys
.venv/bin/python -B -m tests.test_firecrawl_mcp               # offline test of the MCP lane, fake client, no network
.venv/bin/python -B -m harness.run --set public --dry        # canned replies, no spend; grades and writes the board
.venv/bin/python -B -m judge.grade SET.jsonl                 # each key's accepted request is on its docs page
```

A paid run (`harness.run` without `--dry`) starts only from a committed, pushed commit with a passing selftest, and
only when `budget_usd` in `benchmark.yaml` covers it; a held-out set is passed with `--questions` and must match the
sha256 `benchmark.yaml` names.

`requirements.txt` pins every dependency, compiled from `harness/requirements.in` with `uv pip compile --universal --no-header harness/requirements.in -o requirements.txt`. The runner refuses a venv that differs from it. Each setup's digest holds the code that turns a vendor's reply into an answer (every harness module, so any logic edit in `harness/` re-runs every arm), the question text and grader, the model settings, the setup's tools entry and the versions of the packages the harness imports directly; a run reuses an answer only under the digest it was asked with.
