"""Agent loop with web search and fetch tools."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .firecrawl_mcp import urls_in
from .search import (
    DEFAULT_MAX_FETCH_CHARS,
    QUERY_PARAMETER,
    SEARCH_PREVIEW_BUDGET_CHARS,
    UNSCORED_FAILURES,
    VENDOR_FAULTS,
    SearchBackend,
    classify_failure,
    fit_search_budget,
    get_backend,
)

WEB_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": (
        "Search the web. Required before you return an answer or file. "
        "Call it to find current docs. You may call it more than once "
        "with a new query. If you are unsure, search again rather than "
        "returning a wrong file."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": QUERY_PARAMETER},
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}

WEB_FETCH_TOOL = {
    "type": "function",
    "name": "web_fetch",
    "description": (
        "Fetch a specific URL through this vendor's native extract/scrape API. "
        "Use after search when snippets are not enough."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "https URL to fetch."},
            "objective": {
                "type": "string",
                "description": "What you need from the page. Empty string for the full page.",
            },
        },
        "required": ["url", "objective"],
        "additionalProperties": False,
    },
    "strict": True,
}


@dataclass
class SearchCall:
    query: str
    error: str | None
    latency_ms: int
    n_hits: int
    http_status: int | None
    hit_urls: list[str]
    # Queries the request carried: each one is one of the max_searches when the request returns a result.
    n_queries: int
    failure_class: str | None
    request_attempted: bool
    notices: list[dict[str, Any]]
    # The vendor showed results but did not charge for them.
    unbilled: bool = False
    # What the vendor's reply said the call cost (the MCP lane's credits); None is priced at the setup's list price.
    cost_usd: float | None = None


@dataclass
class FetchCall:
    url: str
    error: str | None
    latency_ms: int
    http_status: int | None
    failure_class: str | None
    request_attempted: bool
    cost_usd: float | None = None


@dataclass
class LlmTurn:
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    tool_names: list[str] = field(default_factory=list)


@dataclass
class AgentRun:
    answer: str = ""
    searches: list[SearchCall] = field(default_factory=list)
    fetches: list[FetchCall] = field(default_factory=list)
    llm_turns: list[LlmTurn] = field(default_factory=list)
    llm_ms: int = 0
    llm_prompt_tokens: int = 0
    llm_cached_prompt_tokens: int = 0
    llm_cache_write_30m_tokens: int = 0
    llm_cache_write_12h_tokens: int = 0
    llm_completion_tokens: int = 0
    error: str | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)


def run_agent(
    question: str,
    *,
    client: Any,
    backend_name: str,
    model: str,
    reasoning_effort: str,
    max_turns: int,
    max_searches: int,
    max_fetches: int,
    max_results: int,
    system: str,
    allow_search: bool,
    allow_fetch: bool,
    text_format: dict[str, Any],
    search_fn: Callable[[str], list[dict[str, str]]] | None = None,
    fetch_fn: Callable[[str, str], dict[str, str]] | None = None,
) -> AgentRun:
    backend = get_backend(backend_name) if allow_search and not search_fn else None
    run = AgentRun()
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    run.transcript = conversation
    tools = []
    # An MCP lane (a backend with `mcp_tools`) gives the model the vendor's own tools under their own names in place of
    # web_search and web_fetch; `tool_kind` says what each call is charged as (search, fetch or catalogue).
    mcp_tools = getattr(backend, "mcp_tools", None)
    if mcp_tools:
        tools += mcp_tools(allow_fetch)
        # The server's own instructions follow the lane's system prompt, as an MCP client adds them, then the lane's
        # budget rule for the server's tools.
        note = f"{backend.mcp_instructions(allow_fetch)}\n\n{_mcp_budget_note(backend, tools)}".strip()
        conversation.insert(1, {"role": "system", "content": note})
    else:
        if allow_search:
            tools.append(_search_tool(backend))
        if allow_fetch:
            tools.append(WEB_FETCH_TOOL)
    mcp_names = {tool["name"] for tool in tools} if mcp_tools else set()
    # Every lane: each search call takes a turn, including separate calls in one model response, so empty or failed
    # searches, which do not use one of the max_searches, are still capped by max_turns. When the turns run out with the
    # model still calling tools, it gets one more turn with tools off to give its answer.
    def ask(tools_off: bool) -> Any:
        llm_started = time.perf_counter()
        request = {
            "model": model, "reasoning": {"effort": reasoning_effort}, "include": ["reasoning.encrypted_content"],
            "tools": tools, "input": conversation, "max_output_tokens": 4000, "store": False,
            "text": {"format": text_format}, **({"tool_choice": "none"} if tools_off else {}),
        }
        try:
            response = client.responses.create(**request)
        except Exception as exc:  # noqa: BLE001
            llm_ms = int((time.perf_counter() - llm_started) * 1000)
            run.llm_ms += llm_ms
            run.error = f"{type(exc).__name__}: {exc}"
            run.llm_turns.append(LlmTurn(latency_ms=llm_ms, prompt_tokens=0, completion_tokens=0))
            return None
        llm_ms = int((time.perf_counter() - llm_started) * 1000)
        prompt_tokens, completion_tokens, cached_tokens, write_30m, write_12h = _usage(response)
        run.llm_ms += llm_ms
        run.llm_prompt_tokens += prompt_tokens
        run.llm_cached_prompt_tokens += cached_tokens
        run.llm_cache_write_30m_tokens += write_30m
        run.llm_cache_write_12h_tokens += write_12h
        run.llm_completion_tokens += completion_tokens
        run.llm_turns.append(
            LlmTurn(
                latency_ms=llm_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tool_names=[_call_name(call) for call in _function_calls(response)],
            )
        )
        if getattr(response, "status", None) == "incomplete":
            # A reply cut at max_output_tokens is our limit, not the vendor's miss: no score, and the answer is asked again.
            details = getattr(response, "incomplete_details", None)
            run.error = f"model reply incomplete: {getattr(details, 'reason', None) or details}"
            _append_model_output(conversation, response)
            return None
        return response

    extra_search_turns = 0
    for model_turn in range(max_turns):
        turn = model_turn + extra_search_turns
        if turn >= max_turns:
            break
        response = ask(tools_off=False)
        if response is None:
            return run
        calls = _function_calls(response)
        if not calls:
            _append_model_output(conversation, response)
            run.answer = (getattr(response, "output_text", None) or "").strip()
            return run
        _append_model_output(conversation, response)
        search_calls_this_response = 0
        for call in calls:
            name = _call_name(call)
            kind = backend.tool_kind(name) if name in mcp_names else None
            if name == "web_search" or kind == "search":
                if not allow_search:
                    conversation.append(_tool_output(call, {"error": "web_search is not available"}))
                    continue
                if search_calls_this_response:
                    if turn + 1 >= max_turns:
                        conversation.append(_tool_output(call, {"error": "turn budget exhausted; answer now"}))
                        continue
                    turn += 1
                    extra_search_turns += 1
                search_calls_this_response += 1
                if kind:
                    _run_mcp(call, run=run, conversation=conversation, backend=backend, kind=kind,
                             max_searches=max_searches, max_fetches=max_fetches)
                    continue
                _run_search(
                    call,
                    run=run,
                    conversation=conversation,
                    backend=backend,
                    max_searches=max_searches,
                    max_results=max_results,
                    search_fn=search_fn,
                    client_model=model,
                )
            elif kind in ("fetch", "catalogue"):
                _run_mcp(call, run=run, conversation=conversation, backend=backend, kind=kind,
                         max_searches=max_searches, max_fetches=max_fetches)
            elif name == "web_fetch":
                if not allow_fetch:
                    conversation.append(_tool_output(call, {"error": "web_fetch is not available; search again"}))
                    continue
                _run_fetch(
                    call,
                    run=run,
                    conversation=conversation,
                    backend=backend,
                    max_fetches=max_fetches,
                    fetch_fn=fetch_fn,
                )
            else:
                conversation.append(_tool_output(call, {"error": f"unknown tool {name}"}))
            if run.error:
                return run
    conversation.append({"role": "user", "content": TURNS_SPENT})
    response = ask(tools_off=True)
    if response is not None:
        _append_model_output(conversation, response)
        run.answer = (getattr(response, "output_text", None) or "").strip()
    return run


def _vendor_meta(backend: SearchBackend | None) -> dict[str, Any]:
    return dict(getattr(backend, "last_meta", None) or {})


def _failed_call_meta(backend: SearchBackend | None, before: Any) -> dict[str, Any]:
    """Meta of the vendor HTTP call made by the tool call that just failed.

    vendor_call replaces backend.last_meta on every HTTP call, so an unchanged
    object means the failure came before any request: record nothing rather than
    an earlier call's endpoint and status.
    """
    after = getattr(backend, "last_meta", None)
    return dict(after) if after is not None and after is not before else {}


MULTI_QUERY_NOTE = "Each query in the list counts as one of your searches."
TURNS_SPENT = "No turns are left for tools. Answer now with the request the ticket needs."


def _search_tool(backend: SearchBackend | None) -> dict[str, Any]:
    """web_search as every lane sees it; a lane with its vendor's documented parameters (`tool_parameters`) gets those
    parameters under the same name and description, and a lane whose call carries several queries (`queries_field`) is
    told that each query uses one search."""
    parameters = getattr(backend, "tool_parameters", None)
    if not parameters:
        return WEB_SEARCH_TOOL
    note = f" {MULTI_QUERY_NOTE}" if getattr(backend, "queries_field", None) else ""
    return {**WEB_SEARCH_TOOL, "description": WEB_SEARCH_TOOL["description"] + note, "parameters": parameters}


def _run_search(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: SearchBackend | None,
    max_searches: int,
    max_results: int,
    search_fn: Callable[[str], list[dict[str, str]]] | None,
    client_model: str = "",
) -> None:
    # One rule for every lane: each query is one search, so a request carrying N queries uses N of the max_searches
    # (the lane's tool text says so); a search with no results, or one that failed, does not use any; the turn it took
    # still counts. Billing is separate: one billed API request is one price, whatever it carries.
    args = _call_args(call)
    # A lane with its own tool parameters sends the model's fields; `query` records them as JSON.
    tool_lane = bool(getattr(backend, "tool_parameters", None)) and not search_fn
    request = backend.tool_request(args) if tool_lane else None
    if tool_lane:
        query = json.dumps(request, ensure_ascii=False) if request else ""
    else:
        query = str(args.get("query") or "").strip()
    if not query:
        fields = backend.tool_parameters["required"] if tool_lane else ["query"]
        conversation.append(_tool_output(call, {"error": f"{' and '.join(fields)} required"}))
        return
    queries_field = getattr(backend, "queries_field", None) if tool_lane else None
    left = max_searches - sum(done.n_queries for done in run.searches if done.n_hits > 0)
    if left <= 0:
        conversation.append(_tool_output(call, {"error": "search budget exhausted; answer now"}))
        return
    if queries_field and len(request[queries_field]) > left:
        request[queries_field] = request[queries_field][:left]
        query = json.dumps(request, ensure_ascii=False)
    n_queries = len(request[queries_field]) if queries_field else 1
    search_started = time.perf_counter()
    meta: dict[str, Any] = {}
    before = getattr(backend, "last_meta", None)
    try:
        if search_fn:
            hits = search_fn(query)
        elif tool_lane:
            hits = backend.search_tool(request, max_results=max_results, client_model=client_model)
        else:
            hits = backend.search(query, max_results=max_results)
        if not search_fn:
            meta = _vendor_meta(backend)
        error = None
    except Exception as exc:  # noqa: BLE001
        hits = []
        error = f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
    latency_ms = _latency_ms(meta, search_started)
    hits = fit_search_budget(hits)
    hop = SearchCall(
        query=query,
        error=error,
        latency_ms=latency_ms,
        n_hits=len(hits),
        http_status=meta.get("http_status"),
        hit_urls=[str(hit.get("url") or "") for hit in hits if hit.get("url")],
        n_queries=n_queries,
        failure_class=classify_failure(meta, error),
        request_attempted=bool(meta.get("request")),
        notices=meta.get("notices", []),
        unbilled=bool(meta.get("unbilled")),
    )
    run.searches.append(hop)
    # Exa's own tool output leads with the notices, then the results: exa_py/tools.py:32-37. No lane is shown how many
    # searches it has left, so no setup knows more about its remaining searches than another.
    tool_result: dict[str, Any] = {**(request if tool_lane else {"query": query}),
                                   **({"notices": hop.notices} if hop.notices else {}),
                                   "hits": hits}
    if error:
        # The vendor's own error text, the same for every vendor, so the model can act on it.
        vendor_text = str(meta.get("error_body") or "")[:500]
        tool_result["error"] = f"search failed ({hop.failure_class}, HTTP {hop.http_status})" + (
            f": {vendor_text}" if vendor_text else "")
        if hop.failure_class in UNSCORED_FAILURES:
            run.error = error
    conversation.append(_tool_output(call, tool_result))


def _latency_ms(meta: dict[str, Any], started: float) -> int:
    """Vendor latency is the HTTP call alone (`http_ms`), falling back to wall time when no HTTP call ran."""
    return int(meta["http_ms"] if meta.get("http_ms") is not None else (time.perf_counter() - started) * 1000)


def _run_fetch(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: SearchBackend | None,
    max_fetches: int,
    fetch_fn: Callable[[str, str], dict[str, str]] | None,
) -> None:
    if len(run.fetches) >= max_fetches:
        conversation.append(_tool_output(call, {"error": "fetch budget exhausted; answer now"}))
        return
    args = _call_args(call)
    url = str(args.get("url") or "").strip()
    objective = str(args.get("objective") or "").strip()
    if not url.startswith(("http://", "https://")):
        conversation.append(_tool_output(call, {"error": "url must be http(s)"}))
        return
    fetch_started = time.perf_counter()
    before = getattr(backend, "last_meta", None)
    try:
        page = fetch_fn(url, objective) if fetch_fn else backend.fetch(url, objective=objective)
        meta = {} if fetch_fn else _vendor_meta(backend)
        error = None
    except Exception as exc:  # noqa: BLE001
        page = {"url": url, "title": "", "content": ""}
        error = f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
    hop = FetchCall(
        url=str(page.get("url") or url),
        error=error,
        latency_ms=_latency_ms(meta, fetch_started),
        http_status=meta.get("http_status"),
        failure_class=classify_failure(meta, error),
        request_attempted=bool(meta.get("request")),
    )
    run.fetches.append(hop)
    fetch_result: dict[str, Any] = {
        "url": page.get("url") or url,
        "title": page.get("title") or "",
        "content": page.get("content") or "",
    }
    if error:
        fetch_result["error"] = f"fetch failed ({hop.failure_class}, HTTP {hop.http_status})"
        # One page the fetch API could not serve is like any other page it could not read: the model sees the error
        # and goes on. Only a search outage stops the attempt and, on the last one, counts as the vendor's miss.
        if hop.failure_class in UNSCORED_FAILURES - VENDOR_FAULTS:
            run.error = error
    conversation.append(_tool_output(call, fetch_result))


_MCP_RULES = {
    "catalogue": "Catalogue lookups ({}) are free, do not consume the search budget, and can run in the same turn "
                 "alongside paid calls",
    "search": "data calls ({}) each count as one search",
    "fetch": "a page ({}) counts as one fetch",
}
_MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")
# What a reply that reports no credits is priced at: a search is 2 credits, a scrape 1, anything else 0.
_MCP_FALLBACK_CREDITS = {"firecrawl_search": 2.0, "firecrawl_scrape": 1.0}


def _mcp_budget_note(backend: Any, tools: list[dict[str, Any]]) -> str:
    """The lane's budget rule over the server's tools, by what each is charged as."""
    names = {kind: [t["name"] for t in tools if backend.tool_kind(t["name"]) == kind] for kind in _MCP_RULES}
    return "; ".join(rule.format(", ".join(names[kind])) for kind, rule in _MCP_RULES.items() if names[kind]) + "."


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    for container in (parsed, parsed.get("data") if isinstance(parsed.get("data"), dict) else None):
        if not isinstance(container, dict):
            continue
        for key in _MCP_CREDIT_KEYS:
            val = container.get(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                return float(val)
    data = parsed.get("data")
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        total = 0.0
        found = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            for key in _MCP_CREDIT_KEYS:
                val = item.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                    total += float(val)
                    found = True
                    break
        if found:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = item.get("credits")
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                total += float(val)
                found = True
        if found:
            return total
    return None


def _mcp_credits(text: str, tool_name: str, raw: Any = None) -> float:
    """Read exact Firecrawl credits reported in an MCP tool reply, falling back to list defaults."""
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found
    return _MCP_FALLBACK_CREDITS.get(tool_name, 0.0)


def _run_mcp(
    call: Any,
    *,
    run: AgentRun,
    conversation: list[dict[str, Any]],
    backend: Any,
    kind: str,
    max_searches: int,
    max_fetches: int,
) -> None:
    """One call of an MCP lane's tool, charged by its kind under the lane's own rules: a data call (`search`) is one of
    the max_searches, a page (`fetch`) one of the max_fetches, and catalogue browsing (`catalogue`, free) nothing,
    capped at max_searches calls so a loop cannot run away. Each call is priced from the credits its reply reports at
    the lane's credit rate. The reply goes to the model cut to the search preview budget, or the fetched page cap for
    a scrape. A tool-level error (isError, HTTP 200) is the vendor's content error, shown to the model; an HTTP
    failure, or a key or balance the server refuses, follows the search and fetch failure rules."""
    name, args = _call_name(call), _call_args(call)
    left = max_searches - sum(done.n_queries for done in run.searches if done.n_hits > 0)
    # A catalogue call carries no query (n_queries 0), which is also how its cap counts them.
    exhausted = {"search": left <= 0, "fetch": len(run.fetches) >= max_fetches,
                 "catalogue": sum(1 for done in run.searches if done.n_queries == 0) >= max_searches}
    if exhausted[kind]:
        conversation.append(_tool_output(call, {"tool": name, "error": f"{kind} budget exhausted; answer now"}))
        return
    url = str(args.get("url") or "").strip()
    if kind == "fetch" and not url.startswith(("http://", "https://")):
        conversation.append(_tool_output(call, {"tool": name, "error": "url must be http(s)"}))
        return
    started = time.perf_counter()
    before = getattr(backend, "last_meta", None)
    try:
        reply = backend.call_tool(name, args)
        meta = _vendor_meta(backend)
        text, error = ("", reply.error) if reply.is_error else (reply.text, None)
    except Exception as exc:  # noqa: BLE001
        text, error = "", f"{type(exc).__name__}: {exc}"
        meta = _failed_call_meta(backend, before)
        reply = None
    failure_class = classify_failure(meta, error)
    credits = _mcp_credits(text, name, raw=reply.raw) if text and kind != "catalogue" else 0.0
    common = {"latency_ms": _latency_ms(meta, started), "http_status": meta.get("http_status"),
              "failure_class": failure_class, "request_attempted": bool(meta.get("request")),
              "cost_usd": round(credits * backend.usd_per_credit, 6)}
    if kind == "fetch":
        run.fetches.append(FetchCall(url=url, error=error, **common))
        if failure_class in UNSCORED_FAILURES - VENDOR_FAULTS:
            run.error = error
        result: dict[str, Any] = {"tool": name, "result": text[:DEFAULT_MAX_FETCH_CHARS]}
    else:
        urls, data = urls_in(text), kind == "search"
        hop = SearchCall(query=json.dumps(args, ensure_ascii=False), error=error, hit_urls=urls, n_queries=int(data),
                         n_hits=(len(urls) or 1) if text and data else 0, notices=[],
                         unbilled=bool(text) and data and credits == 0, **common)
        run.searches.append(hop)
        if failure_class in UNSCORED_FAILURES:
            run.error = error
        result = {"tool": name, "result": text[:SEARCH_PREVIEW_BUDGET_CHARS]}
    if error:
        vendor_text = str(meta.get("error_body") or "")[:500]
        shown = error if reply else f"{name} failed ({failure_class}, HTTP {common['http_status']})" + (
            f": {vendor_text}" if vendor_text else "")
        result = {"tool": name, "error": shown}
    conversation.append(_tool_output(call, result))


def _function_calls(response: Any) -> list[Any]:
    return [item for item in (getattr(response, "output", None) or []) if _item_type(item) == "function_call"]


def _item_type(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("type") or "")
    return str(getattr(item, "type", "") or "")


def _call_name(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("name") or "")
    return str(getattr(call, "name", "") or "")


def _call_id(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("call_id") or call.get("id") or "")
    return str(getattr(call, "call_id", None) or getattr(call, "id", "") or "")


def _call_args(call: Any) -> dict[str, Any]:
    raw = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", "")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _append_model_output(conversation: list[dict[str, Any]], response: Any) -> None:
    """Every output item goes back in order, the encrypted reasoning included, as a coding agent keeps its own turns
    (store is off, so the reasoning travels in the request)."""
    for item in getattr(response, "output", None) or []:
        conversation.append(_item_as_input(item))


# The fields the Responses API takes back as input, per item type; anything else a deployment adds stays out.
_INPUT_FIELDS = {
    "function_call": ("type", "id", "call_id", "name", "arguments", "status"),
    "reasoning": ("type", "id", "summary", "encrypted_content"),
    "message": ("type", "id", "role", "status", "content", "phase"),
    "summary_text": ("type", "text"),
    "output_text": ("type", "text", "annotations"),
}


def _item_as_input(item: Any) -> Any:
    if isinstance(item, list):
        return [_item_as_input(part) for part in item]
    kind = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
    names = _INPUT_FIELDS.get(str(kind))
    if names is None:
        return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item
    get = item.get if isinstance(item, dict) else lambda name: getattr(item, name, None)
    return {name: _item_as_input(get(name)) for name in names if get(name) is not None}


def _tool_output(call: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": _call_id(call), "output": json.dumps(payload, ensure_ascii=False)}


def _usage(response: Any) -> tuple[int, int, int, int, int]:
    def read(data: Any, name: str) -> Any:
        return data.get(name) if isinstance(data, dict) else getattr(data, name, None)

    usage = getattr(response, "usage", None)
    details = read(usage, "input_tokens_details")
    split = read(details, "cache_write_tokens_details")
    write_12h = int(read(split, "ttl_12h_tokens") or 0)
    write_30m = read(split, "ttl_30m_tokens")
    # With no lifetime split, writes use the default 30-minute rate.
    if write_30m is None:
        write_30m = max(0, int(read(details, "cache_write_tokens") or 0) - write_12h)
    return (int(read(usage, "input_tokens") or 0), int(read(usage, "output_tokens") or 0),
            int(read(details, "cached_tokens") or 0), int(write_30m), write_12h)
