# harness

Runs the benchmark and calls the search APIs. No grading code lives here.

- `config.yaml` — Model, reasoning effort, turn, search, fetch and result limits, and model prices.
- `run.py` — The runner: asks every setup every question of a set, asks our own failures again, holds spend under `budget_usd`, grades, and writes the run folder and board (`python -B -m harness.run --help`).
- `answer.py` — One answer with one setup, the request each setup sends (`probe`), each setup's digest, and the offline selftest.
- `agent.py` — Runs the agent loop and collects its final API call.
- `search.py` — API adapters for every search tool.
- `firecrawl_mcp.py`: Client for Firecrawl's hosted MCP server, the tool set of the `firecrawl_mcp` setup (Firecrawl MCP, Scout + Alexandria).
- `requirements.in` — The packages `requirements.txt` is compiled from.
