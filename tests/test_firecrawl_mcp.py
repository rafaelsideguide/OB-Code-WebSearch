"""Offline test of the MCP lane (agent.run_agent with a backend whose MCP client is a fake): the budget mapping, the
records and what the model is shown. `python -B -m tests.test_firecrawl_mcp`, or pytest."""

from __future__ import annotations

import json
from types import SimpleNamespace

from harness import agent, search
from harness.firecrawl_mcp import McpCall

PAGE = "# Workday docs\n" + "x" * 20_000
SEARCH_REPLY = json.dumps({"data": {"web": [{"url": "https://docs.example.com/a", "title": "A", "description": "d"}]}})


class FakeMcp:
    """What FirecrawlMcp exposes, with scripted replies and no network; each call leaves meta on the backend as
    vendor_call does."""

    def __init__(self, backend, replies):
        self.backend, self.replies, self.calls = backend, list(replies), []

    def tool_specs(self, *, allow_fetch=True):
        names = ["firecrawl_search", "alexandria_library_search", "alexandria_library_read"] + (
            ["firecrawl_scrape"] if allow_fetch else [])
        return [{"type": "function", "name": n, "description": n, "parameters": {"type": "object"}, "strict": False}
                for n in names]

    def system_instructions(self):
        return "Find a task's data source first."

    def is_free(self, name):
        return name == "alexandria_library_search"

    def is_fetch(self, name):
        return name == "firecrawl_scrape"

    def call(self, name, arguments):
        self.calls.append(name)
        reply = self.replies.pop(0)
        self.backend.last_meta = {"endpoint": "mcp", "http_status": reply.get("status", 200), "http_ms": 7,
                                  "request": {"method": "POST", "url": "mcp"}}
        if reply.get("raise"):
            raise RuntimeError(reply["raise"])
        text = reply.get("text", "")
        return McpCall(name, arguments, text, bool(reply.get("is_error")), 200, 7,
                       error=text if reply.get("is_error") else None)


class FakeLlm:
    """responses.create with scripted tool calls per turn; an empty turn answers."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.responses = self

    def create(self, **request):
        self.requests.append(request)
        turn = self.turns.pop(0)
        output = [{"type": "function_call", "call_id": f"c{i}", "name": name, "arguments": json.dumps(args)}
                  for i, (name, args) in enumerate(turn)]
        return SimpleNamespace(output=output, output_text="" if turn else "{}", usage=None, status="completed")


def run_lane(replies, turns, **limits):
    """run_agent on the firecrawl_mcp lane with a fake MCP client and a fake model."""
    backend = search.FirecrawlMcpBackend()
    backend._client = FakeMcp(backend, replies)
    llm = FakeLlm(turns)
    original = agent.get_backend
    agent.get_backend = lambda name: backend
    try:
        run = agent.run_agent("q", client=llm, backend_name="firecrawl_mcp", model="m", reasoning_effort="low",
                              max_turns=12, max_results=8, system="s", text_format={"type": "text"}, **limits)
    finally:
        agent.get_backend = original
    return run, llm, backend


def shown_outputs(llm):
    """Every tool output the model was shown, in order."""
    return [json.loads(item["output"]) for item in llm.requests[-1]["input"] if item.get("type") == "function_call_output"]


def test_budget_mapping():
    replies = [
        {"text": "catalogue listing"},                                       # free
        {"text": SEARCH_REPLY},                                              # search: one of the searches
        {"text": "provider error", "is_error": True},                        # read: tool-level error, not charged
        {"text": json.dumps({"markdown": PAGE})},                            # scrape: one of the fetches
        {"text": json.dumps({"data": {"alexandria": [{"records": [1]}]}})},  # read: the last search
        {"text": "catalogue listing"},                                       # free
    ]
    turns = [
        [("alexandria_library_search", {"command": "ls /library", "objective": "o"})],
        [("firecrawl_search", {"query": "workday", "objective": "o"})],
        [("alexandria_library_read", {"calls": [], "objective": "o"})],
        [("firecrawl_scrape", {"url": "https://docs.example.com/a", "objective": "o"})],
        [("alexandria_library_read", {"calls": [], "objective": "o"})],
        [("alexandria_library_search", {"command": "ls", "objective": "o"})],
        [("alexandria_library_search", {"command": "ls", "objective": "o"})],            # third free call: capped
        [("firecrawl_search", {"query": "x", "objective": "o"})],                       # searches spent
        [("firecrawl_scrape", {"url": "https://docs.example.com/b", "objective": "o"})],  # fetches spent
        [],
    ]
    run, llm, backend = run_lane(replies, turns, max_searches=2, max_fetches=1, allow_search=True, allow_fetch=True)
    assert run.error is None and run.answer == "{}"
    assert [t["name"] for t in llm.requests[0]["tools"]] == [
        "firecrawl_search", "alexandria_library_search", "alexandria_library_read", "firecrawl_scrape"]
    shown = shown_outputs(llm)
    assert shown[0] == {"tool": "alexandria_library_search", "budget": "used 0 of your searches, 2 left",
                        "result": "catalogue listing"}
    assert shown[1]["budget"] == "used 1 of your searches, 1 left" and shown[1]["result"] == SEARCH_REPLY
    assert shown[2] == {"tool": "alexandria_library_read", "error": "provider error"}
    assert shown[3]["tool"] == "firecrawl_scrape" and len(shown[3]["result"]) == search.DEFAULT_MAX_FETCH_CHARS
    assert shown[4]["budget"] == "used 1 of your searches, 0 left"
    assert shown[5]["budget"] == "used 0 of your searches, 0 left"
    assert [s["error"] for s in shown[6:]] == ["catalogue budget exhausted; answer now", "search budget exhausted; answer now",
                                               "fetch budget exhausted; answer now"]
    # records: a free call carries no query and no hit, the errored read is not charged, the scrape is one fetch
    assert [(s.n_queries, s.n_hits, s.error) for s in run.searches] == [
        (0, 0, None), (1, 1, None), (1, 0, "provider error"), (1, 1, None), (0, 0, None)]
    assert run.searches[1].query == json.dumps({"query": "workday", "objective": "o"})
    assert run.searches[1].hit_urls == ["https://docs.example.com/a"]
    assert all(s.request_attempted and s.failure_class in (None, "response_processing") for s in run.searches)
    assert [(f.url, f.error) for f in run.fetches] == [("https://docs.example.com/a", None)]
    assert backend._client.calls == ["alexandria_library_search", "firecrawl_search", "alexandria_library_read",
                                     "firecrawl_scrape", "alexandria_library_read", "alexandria_library_search"]


def test_search_only_and_http_failure():
    run, llm, backend = run_lane([{"raise": "503 for mcp", "status": 503}],
                                 [[("firecrawl_search", {"query": "x", "objective": "o"})], []],
                                 max_searches=2, max_fetches=0, allow_search=True, allow_fetch=False)
    assert [t["name"] for t in llm.requests[0]["tools"]] == [
        "firecrawl_search", "alexandria_library_search", "alexandria_library_read"]
    # an outage at the vendor stops the attempt, as it does for a failed web_search
    assert run.error == "RuntimeError: 503 for mcp" and run.searches[0].failure_class == "vendor_server"
    assert shown_outputs(llm)[0] == {"tool": "firecrawl_search",
                                     "error": "firecrawl_search failed (vendor_server, HTTP 503)"}
    assert backend.tool_kind("firecrawl_scrape") == "fetch" and backend.tool_kind("alexandria_library_read") == "search"


if __name__ == "__main__":
    test_budget_mapping()
    test_search_only_and_http_failure()
    print("mcp lane: 2 tests passed")
