"""Offline test of the MCP lane (agent.run_agent with a backend whose MCP client is a fake): the tool roster per mode,
the budget mapping, exact credit pricing, what stops the attempt and what the model is shown.
`python -B -m tests.test_firecrawl_mcp`, or pytest."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harness import agent, answer, search
from harness.firecrawl_mcp import MAX_TOOL_DESCRIPTION, FirecrawlMcp, McpCall

PAGE = "# Workday docs\n" + "x" * 20_000
SEARCH_REPLY = json.dumps({"creditsUsed": 7, "data": {"web": [{"url": "https://docs.example.com/a", "title": "A"}]}})
QUESTION = json.loads(Path("data/questions.jsonl").read_text().split("\n")[0])


class FakeMcp:
    """What FirecrawlMcp exposes, with scripted replies and no network; each call leaves meta on the backend as
    vendor_call does."""

    def __init__(self, backend, replies):
        self.backend, self.replies, self.calls = backend, list(replies), []

    def tool_specs(self, *, allow_fetch=True):
        names = [n for n in self.backend.tools if allow_fetch or n != "firecrawl_scrape"]
        return [{"type": "function", "name": n, "description": n, "parameters": {"type": "object"}, "strict": False}
                for n in names]

    def system_instructions(self, *, allow_fetch=True):
        return f"Find a task's data source first. allow_fetch={allow_fetch}"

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
                       error=text if reply.get("is_error") else None, raw=reply.get("raw"))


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


def mcp_backend(replies):
    backend = search.FirecrawlMcpBackend()
    backend._client = FakeMcp(backend, replies)
    return backend


def run_lane(replies, turns, **limits):
    """run_agent on the firecrawl_mcp lane with a fake MCP client and a fake model."""
    backend, llm = mcp_backend(replies), FakeLlm(turns)
    with mock.patch.object(agent, "get_backend", lambda name: backend):
        run = agent.run_agent("q", client=llm, backend_name="firecrawl_mcp", model="m", reasoning_effort="low",
                              max_turns=12, max_results=8, system="s", text_format={"type": "text"}, **limits)
    return run, llm, backend


def shown_outputs(llm):
    """Every tool output the model was shown, in order."""
    return [json.loads(item["output"]) for item in llm.requests[-1]["input"]
            if item.get("type") == "function_call_output"]


def test_budget_and_pricing():
    replies = [
        {"text": "catalogue listing"},                                                          # free
        {"text": SEARCH_REPLY},                                                                 # search: 7 credits
        {"text": "provider error", "is_error": True},                                           # read: not charged
        {"text": json.dumps({"markdown": PAGE})},                                               # scrape: 1 by default
        {"text": json.dumps({"data": {"alexandria": [{"creditsCost": 5}, {"credits": 10}]}})},  # read: 15 credits
        {"text": "catalogue listing"},                                                          # free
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
        "firecrawl_search", "firecrawl_scrape", "alexandria_library_search", "alexandria_library_read"]
    # the server's instructions, then the budget rule, in one system message after the harness prompt
    system = [m for m in llm.requests[0]["input"] if m.get("role") == "system"]
    assert [m["content"] for m in system[:1]] == ["s"] and system[1]["content"] == (
        "Find a task's data source first. allow_fetch=True\n\n"
        "Catalogue lookups (alexandria_library_search) are free, do not consume the search budget, and can run in "
        "the same turn alongside paid calls; data calls (firecrawl_search, alexandria_library_read) each count as "
        "one search; a page (firecrawl_scrape) counts as one fetch.")
    shown = shown_outputs(llm)
    assert shown[0] == {"tool": "alexandria_library_search", "result": "catalogue listing"}
    assert shown[1] == {"tool": "firecrawl_search", "result": SEARCH_REPLY}
    assert shown[2] == {"tool": "alexandria_library_read", "error": "provider error"}
    assert shown[3]["tool"] == "firecrawl_scrape" and len(shown[3]["result"]) == search.DEFAULT_MAX_FETCH_CHARS
    assert [s["error"] for s in shown[6:]] == [f"{kind} budget exhausted; answer now"
                                               for kind in ("catalogue", "search", "fetch")]
    # records: a free call carries no query and no hit, the errored read is not charged, the scrape is one fetch;
    # each call is priced from its credits at usd_per_credit (7 -> 0.00581, the Alexandria array summed)
    assert [(s.n_queries, s.n_hits, s.error, s.cost_usd, s.unbilled) for s in run.searches] == [
        (0, 0, None, 0.0, False), (1, 1, None, 0.00581, False), (1, 0, "provider error", 0.0, False),
        (1, 1, None, 0.01245, False), (0, 0, None, 0.0, False)]
    assert run.searches[1].query == json.dumps({"query": "workday", "objective": "o"})
    assert run.searches[1].hit_urls == ["https://docs.example.com/a"]
    assert all(s.request_attempted and s.failure_class in (None, "response_processing") for s in run.searches)
    assert [(f.url, f.error, f.cost_usd) for f in run.fetches] == [("https://docs.example.com/a", None, 0.00083)]
    assert backend._client.calls == ["alexandria_library_search", "firecrawl_search", "alexandria_library_read",
                                     "firecrawl_scrape", "alexandria_library_read", "alexandria_library_search"]


def test_search_only_roster_fallback_price_and_unbilled():
    replies = [{"text": json.dumps({"data": {"web": [{"url": "https://a.example"}]}})},   # no credits: 2 by default
               {"text": json.dumps({"creditsUsed": 0, "data": {"web": [{"url": "https://b.example"}]}})},
               {"text": "summary", "raw": {"structuredContent": {"credits": 3}}}]       # credits in structuredContent
    turns = [[("firecrawl_search", {"query": "x", "objective": "o"})],
             [("firecrawl_search", {"query": "y", "objective": "o"})],
             [("alexandria_library_read", {"calls": [], "objective": "o"})], []]
    run, llm, backend = run_lane(replies, turns, max_searches=5, max_fetches=0, allow_search=True, allow_fetch=False)
    assert [t["name"] for t in llm.requests[0]["tools"]] == [
        "firecrawl_search", "alexandria_library_search", "alexandria_library_read"]
    assert "allow_fetch=False" in llm.requests[0]["input"][1]["content"]
    assert "firecrawl_scrape" not in llm.requests[0]["input"][1]["content"]
    assert [(s.cost_usd, s.unbilled) for s in run.searches] == [(0.00166, False), (0.0, True), (0.00249, False)]
    assert backend.tool_kind("firecrawl_scrape") == "fetch" and backend.tool_kind("alexandria_library_read") == "search"


def test_http_failure_and_refused_key_stop_the_attempt():
    run, llm, _ = run_lane([{"raise": "503 for mcp", "status": 503}],
                           [[("firecrawl_search", {"query": "x", "objective": "o"})], []],
                           max_searches=2, max_fetches=0, allow_search=True, allow_fetch=False)
    # an outage at the vendor stops the attempt, as it does for a failed web_search
    assert run.error == "RuntimeError: 503 for mcp" and run.searches[0].failure_class == "vendor_server"
    assert shown_outputs(llm)[0] == {"tool": "firecrawl_search",
                                     "error": "firecrawl_search failed (vendor_server, HTTP 503)"}
    # the server refusing our key or balance behind HTTP 200 is ours, like the same HTTP status: unscored, asked again
    for text, failure in (("API key is invalid or revoked", "auth_configuration"),
                          ("Insufficient credits for this call", "account_billing")):
        run, llm, _ = run_lane([{"text": text, "is_error": True}],
                               [[("firecrawl_search", {"query": "x", "objective": "o"})], []],
                               max_searches=2, max_fetches=0, allow_search=True, allow_fetch=False)
        assert run.error == f"RuntimeError: firecrawl_search: {text}" and run.searches[0].failure_class == failure
        assert failure in search.UNSCORED_FAILURES and failure not in search.VENDOR_FAULTS
        assert shown_outputs(llm)[0]["error"].startswith(f"firecrawl_search failed ({failure}, HTTP 200)")


def test_description_tail_lands_in_instructions():
    tail = "Authenticated search combines web results and Alexandria provider matches."
    mcp = FirecrawlMcp(api_key="k", tools=("firecrawl_search", "firecrawl_scrape"), instructions="Base.")
    mcp._specs = [{"name": "firecrawl_search", "description": "Web search guidance. " * 60 + tail},
                  {"name": "firecrawl_scrape", "description": "Scrape " * 250 + "FETCH_TAIL"}]
    specs = mcp.tool_specs(allow_fetch=False)
    assert [s["name"] for s in specs] == ["firecrawl_search"]
    assert len(specs[0]["description"]) <= MAX_TOOL_DESCRIPTION and tail not in specs[0]["description"]
    instructions = mcp.system_instructions(allow_fetch=False)
    assert instructions.startswith("Base.\n\nAdditional MCP tool descriptions:\n- firecrawl_search (continued): ")
    assert tail in instructions and "FETCH_TAIL" not in instructions
    with mock.patch.dict("os.environ", {"FIRECRAWL_MCP_INSTRUCTIONS": "0"}):
        assert mcp.system_instructions(allow_fetch=True) == ""


def test_vendor_cost_is_the_calls_exact_cost_and_list_price_elsewhere():
    replies = [{"text": SEARCH_REPLY}, {"text": json.dumps({"markdown": PAGE, "creditsUsed": 1})}]
    turns = [[("firecrawl_search", {"query": "x", "objective": "o"})],
             [("firecrawl_scrape", {"url": "https://docs.example.com/a", "objective": "o"})], []]
    backend = mcp_backend(replies)
    with mock.patch.object(agent, "get_backend", lambda name: backend), \
            mock.patch.object(answer, "make_llm_client", lambda **_: FakeLlm(turns)):
        out = answer.answer(QUESTION, "firecrawl_mcp+search_and_fetch", dry=False)
    assert out["status"] == "ok" and out["facts"]["vendor_cost_usd"] == 0.00581 + 0.00083
    # the REST lane is priced at its list prices as before: a call with hits is one list_usd
    rest = SimpleNamespace(search=lambda q, *, max_results: [{"url": "https://a.example", "title": "", "snippet": ""}],
                           last_meta={"endpoint": "x", "http_status": 200, "http_ms": 1, "request": {"method": "POST"}})
    with mock.patch.object(agent, "get_backend", lambda name: rest), \
            mock.patch.object(answer, "make_llm_client", lambda **_: FakeLlm([[("web_search", {"query": "x"})], []])):
        out = answer.answer(QUESTION, "firecrawl+search_only", dry=False)
    assert out["status"] == "ok" and out["facts"]["vendor_cost_usd"] == 0.00166


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
    print(f"mcp lane: {len(tests)} tests passed")
