"""Web-search backends: the HTTP call and hit shape for Parallel, Firecrawl, Exa, Linkup, Tavily, Brave (LLM Context),
SERP RapidAPI, You.com, TinyFish, Tako, Perplexity, Nimble and Keenable. `tools/*.yaml` names the setups and the
modes each runs in."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from http.cookiejar import DefaultCookiePolicy
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from .firecrawl_mcp import DEFAULT_TOOLS, PROTOCOL_VERSION, FirecrawlMcp, McpCall

_NIMBLE_SEARCH_URL = "https://sdk.nimbleway.com/v2/search"
_NIMBLE_EXTRACT_URL = "https://sdk.nimbleway.com/v2/extract"


def _nimble_search_hits(payload: Any, max_results: int) -> list[dict[str, str]]:
    rows = payload.get("results") if isinstance(payload, dict) else None
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str):
            continue
        url = row["url"].strip()
        if not url or url in seen:
            continue
        seen.add(url)
        hits.append({"url": url, "title": str(row.get("title") or ""),
                     "snippet": str(row.get("description") or "")})
        if len(hits) >= max_results:
            break
    return hits


def _nimble_extract_page(payload: Any, url: str, max_chars: int) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("status") not in (None, "success"):
        raise RuntimeError("Nimble Extract returned an unsuccessful response")
    status = payload.get("status_code")
    if status is not None and not 200 <= int(status) < 300:
        raise RuntimeError(f"Nimble Extract upstream HTTP {status}")
    data = payload.get("data") or {}
    text = data.get("markdown") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Nimble Extract returned no markdown content")
    return {"url": payload.get("url") or url, "title": "", "content": text[:max_chars]}


SEARCH_PREVIEW_BUDGET_CHARS = 32_000

PARALLEL_SEARCH_URL = "https://api.parallel.ai/v1/search"
PARALLEL_EXTRACT_URL = "https://api.parallel.ai/v1/extract"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
EXA_SEARCH_URL = "https://api.exa.ai/search"
EXA_CONTENTS_URL = "https://api.exa.ai/contents"
LINKUP_SEARCH_URL = "https://api.linkup.so/v1/search"
LINKUP_FETCH_URL = "https://api.linkup.so/v1/fetch"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
BRAVE_LLM_CONTEXT_URL = "https://api.search.brave.com/res/v1/llm/context"
SERP_SEARCH_URL = "https://google-search74.p.rapidapi.com/"
SERP_HOST = "google-search74.p.rapidapi.com"
YOU_SEARCH_URL = "https://ydc-index.io/v1/search"
YOU_CONTENTS_URL = "https://ydc-index.io/v1/contents"
TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
TINYFISH_FETCH_URL = "https://api.fetch.tinyfish.ai"
TINYFISH_FETCH_TIMEOUT_S = 150
TAKO_SEARCH_URL = "https://tako.com/api/v3/search"
PERPLEXITY_SEARCH_URL = "https://api.perplexity.ai/search"
KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
# Failures that stop the attempt without a score, so the answer is asked again (up to the scoring block's `attempts`):
# ours (a local error, our network, our key or account, a redirect, a 429 from our key's rate limit or our concurrency)
# and an outage at the vendor (VENDOR_FAULTS).
# `served_mode_mismatch`: the vendor served another mode than the lane sent, so the row would measure a different
# product; it is asked again, and on the last attempt it is the vendor's miss like an outage.
UNSCORED_FAILURES = frozenset({"local_error", "local_network", "auth_configuration", "redirect_not_followed",
                               "account_billing", "transport_error", "rate_limit", "vendor_server",
                               "served_mode_mismatch"})
# The vendor's own failure to serve the search: a 5xx or 408, a timeout or reset with no HTTP status, or another mode
# than the one sent. The runner scores such an answer as the vendor's miss on its last attempt; left unscored, it would
# drop from the vendor's score the questions it fails on. A 402 is our account's credit, not the vendor's fault: three
# in a row stop the setup (`halt_after`), and a board where a setup's unscored rows pass `not_measured_max` is marked
# not publishable.
VENDOR_FAULTS = frozenset({"vendor_server", "transport_error", "served_mode_mismatch"})
# Errors our own machine raises before any byte reaches the vendor: a name lookup, no route, no file handles.
LOCAL_NETWORK = ("NameResolutionError", "Failed to resolve", "nodename nor servname", "Name or service not known",
                 "No route to host", "Network is unreachable", "Too many open files")
# Exceptions a bug in our own reply parsing raises (as `f"{type(exc).__name__}: {exc}"`), never a vendor's reply.
OUR_PARSER_CRASHES = ("AttributeError:", "KeyError:", "TypeError:", "IndexError:")
DEFAULT_MAX_RESULTS = 8
DEFAULT_MAX_FETCH_CHARS = 16000
FETCH_TIMEOUT_S = 90
# One search timeout for every lane: the largest any release lane used (Firecrawl, Nimble, Parallel basic).
SEARCH_TIMEOUT_S = 60
QUERY_PARAMETER = {"type": "string", "description": "Focused search query for this hop."}


class SearchBackend(Protocol):
    name: str

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        ...

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        ...


# One rule for a model-written `site:`, the same for every vendor, set per lane by `site_lift` from its vendor's docs
# (cited at each class):
#   True   the lane sends the vendor's documented domain filter: every `site:` host moves into it and the path is
#          dropped; path segments never become query words.
#   False  the lane has no domain filter in its request and its vendor applies `site:` in the query: the agent's
#          `site:host/path` stays as written.
#   None   the query goes out exactly as the agent wrote it (comparison arms that measure the vendor without the rule).
# A query left with no terms besides operators (`site:host/path` alone) gets the product name of each host as its
# terms, since vendors reject or misread a query that is only an operator; under `None` it goes out as written.
_SITE_INCLUDE_RE = re.compile(r"(?<!\S)site:([^\s]+)", re.I)
_OPERATOR_RE = re.compile(r"(?<!\S)-?site:\S+|(?<!\S)(?:OR|AND)(?!\S)", re.I)
_CONJUNCTIONS = frozenset({"or", "and"})
_HOST_RE = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_SECOND_LEVEL_LABELS = frozenset({"co", "com", "org", "net", "gov", "edu", "ac"})
SiteLift = bool | None


def _site_host(value: str) -> str:
    """The host of a `site:` value, with scheme, `*.`, `www.`, port, path, query string and fragment removed."""
    raw = re.sub(r"^[a-z][a-z0-9+.-]*://", "", value.strip("\"'"), flags=re.I)
    host = re.split(r"[/?#]", raw, maxsplit=1)[0]
    return host.lower().removeprefix("*.").removeprefix("www.").split(":", 1)[0].strip(".")


def _product_name(host: str) -> str:
    """The host's product name: its label before the public suffix (`help.sap.com` is `sap`)."""
    labels = host.split(".")
    return labels[-3] if len(labels) >= 3 and labels[-2] in _SECOND_LEVEL_LABELS and len(labels[-1]) == 2 else labels[-2]


def rewrite_site(query: str, *, lift: bool) -> tuple[str, list[str]]:
    """(query, hosts moved into a domain filter). Under `lift` each valid `site:` value is removed from the query and
    its host goes to the filter, the path dropped; otherwise the query keeps its `site:` values as written and no
    filter is sent. A query with no terms left besides operators gets the product name of each host as its terms.
    A `site:` operator starts the query or follows whitespace; `-site:` and `site:` inside other text (website:,
    a URL path) stay as written; a `site:` value with no valid host stays as written."""
    hosts: list[str] = []

    def _take(match: re.Match[str]) -> str:
        host = _site_host(match.group(1))
        if not _HOST_RE.fullmatch(host):
            return match.group(0)
        if host not in hosts:
            hosts.append(host)
        return "" if lift else match.group(0)

    rewritten = _SITE_INCLUDE_RE.sub(_take, query)
    if not hosts:
        return query, []
    words = rewritten.split()
    words = [word for index, word in enumerate(words) if not (
        word.lower() in _CONJUNCTIONS and (index == 0 or index == len(words) - 1 or words[index - 1].lower() in _CONJUNCTIONS))]
    cleaned = " ".join(words)
    if not _OPERATOR_RE.sub("", cleaned).strip():
        cleaned = " ".join([cleaned, *dict.fromkeys(_product_name(host) for host in hosts)]).strip()
    return cleaned, hosts if lift else []


def site_request(backend: Any, query: str) -> tuple[str, list[str]]:
    """The query text and domain filter a backend sends, under its `site_lift`."""
    lift = getattr(backend, "site_lift", False)
    return (query, []) if lift is None else rewrite_site(query, lift=lift)


def site_request_all(backend: Any, queries: list[str]) -> tuple[list[str], list[str]]:
    """The queries and the one request-level domain filter for a request carrying several queries. The filter scopes
    every query in the request, so hosts are lifted only when every query names the same hosts; otherwise no filter is
    sent and each query keeps its `site:` as written."""
    lift = getattr(backend, "site_lift", False)
    if lift is None:
        return list(queries), []
    lifted = [rewrite_site(query, lift=True) for query in queries] if lift else []
    if lifted and lifted[0][1] and all(set(hosts) == set(lifted[0][1]) for _, hosts in lifted):
        return [sent for sent, _ in lifted], lifted[0][1]
    return [rewrite_site(query, lift=False)[0] for query in queries], []


class IntentTool:
    """The one tool-wording rule, the same for every vendor in tools/*.yaml: a lane uses the vendor's official
    MCP server or SDK tool text (the description and wording of each field the model writes, under the vendor's field
    names) where the vendor publishes one; otherwise QUERY_PARAMETER. Each class cites its source. All 8 vendors
    publish one: Exa (exa-py), Linkup (`linkup_search`), TinyFish (`SEARCH_TOOL`), Firecrawl (`firecrawl_search`), Brave
    (`brave_llm_context`), Tavily (`tavily_search`), You (`you-search`) and Parallel (`search_web`, ParallelFastTool and
    its mode subclasses; Parallel's non-tool arms are
    comparison arms that measure it without its tool). A vendor may instead give its own `query` text for this board;
    Firecrawl does (16 Dec 2026). The tool name and
    its description stay the shared `web_search` ones (agent.WEB_SEARCH_TOOL), so every lane sees one tool. Clauses about
    tools or request options this board does not have are left out, and each class names them. Fields the board fixes
    (mode, depth, result count, output type, content mode, domain filter) stay fixed and hidden; only `query` and the
    vendor's intent field are model-written.
    """

    query_description: str = ""
    intent_field: str | None = None
    intent_description: str = ""

    @property
    def tool_parameters(self) -> dict[str, Any]:
        properties: dict[str, Any] = {"query": {"type": "string", "description": self.query_description}}
        if self.intent_field:
            properties[self.intent_field] = {"type": "string", "description": self.intent_description}
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    def tool_request(self, args: dict[str, Any]) -> dict[str, Any] | None:
        """The model's fields as sent; None when `query` or the intent field is missing or empty."""
        request: dict[str, Any] = {}
        for name in ["query", *([self.intent_field] if self.intent_field else [])]:
            value = args.get(name)
            if not isinstance(value, str) or not value.strip():
                return None
            request[name] = value.strip()
        return request

    def search_tool(self, request: dict[str, Any], *, max_results: int, client_model: str) -> list[dict[str, str]]:
        del client_model
        fields = {name: value for name, value in request.items() if name != "query"}
        return self.search(request["query"], max_results=max_results, **fields)


class ParallelBasic:
    name = "parallel_basic"
    mode = "basic"
    # Parallel's guide says not to put `site:` operators in queries (parallel-best-practices.md:118); its
    # source_policy.include_domains takes the host (parallel-api-search.md:540).
    site_lift: SiteLift = True
    last_meta: dict[str, Any] | None = None

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        key = os.environ.get("PARALLEL_API_KEY")
        if not key:
            raise RuntimeError(f"PARALLEL_API_KEY is required for {self.name}")
        sent, include_domains = site_request(self, query)
        advanced: dict[str, Any] = {"max_results": max_results}
        if include_domains:
            advanced["source_policy"] = {"include_domains": include_domains}
        payload, _ = vendor_call(self,
            "POST",
            PARALLEL_SEARCH_URL,
            headers={"x-api-key": key, "Content-Type": "application/json"},
            # `objective` is Parallel's intent field; only the tool lanes, where the model writes it, send one.
            json_body={
                "search_queries": [sent],
                "mode": self.mode,
                "advanced_settings": advanced,
            },
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_parallel_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        key = os.environ.get("PARALLEL_API_KEY")
        if not key:
            raise RuntimeError(f"PARALLEL_API_KEY is required for {self.name}")
        body: dict[str, Any] = {
            "urls": [url],
            "max_chars_total": DEFAULT_MAX_FETCH_CHARS,
            "advanced_settings": {"full_content": True},
        }
        if objective.strip():
            body["objective"] = objective.strip()
        payload, _ = vendor_call(self,
            "POST",
            PARALLEL_EXTRACT_URL,
            headers={"x-api-key": key, "Content-Type": "application/json"},
            json_body=body,
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_parallel_extract(payload, url=url)


class ParallelFast(ParallelBasic):
    name = "parallel_fast"
    mode = "fast"


class ParallelFastRaw(ParallelFast):
    """Parallel fast with the model's query sent unchanged as the one `search_queries` entry, `site:` included, and no
    `objective` (settings comparison arm)."""

    name = "parallel_fast_raw"
    site_lift: SiteLift = None


class ParallelFastTool(ParallelFast):
    """Parallel fast with Parallel's documented search tool, the headline lane.

    The model sees `web_search` with Parallel's `search_web` parameters (`objective`, `search_queries`); each field
    description follows Parallel's own tool text (docs.parallel.ai/search/best-practices.md "Search Tool Definition", read
    9 Nov 2026). The model writes `objective` and 1-3 `search_queries` on every call (2-3 asked, 1-3 accepted). The harness adds `client_model` (the run's model) and one `session_id` per
    question (one backend object per attempt). `source_policy.include_domains` is request-level
    (`advanced_settings.source_policy`, parallel-api-search.md:540) and Parallel says to use it "only when absolutely
    necessary" (docs.parallel.ai/resources/source-policy.md), so `site:` hosts are lifted only when every query in the
    call names the same hosts (`site_request_all`); otherwise each query keeps its `site:` as written. Each query in the call is
    one of the searches in the budget (`queries_field`); the request is billed once, as its mode.
    """

    name = "parallel_fast_tool"
    queries_field = "search_queries"
    tool_parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "objective": {
                "type": "string",
                "description": ("Describe what you are trying to accomplish in one concise, standalone sentence: the "
                                "product or library, its version, and the error or goal."),
            },
            "search_queries": {
                "type": "array",
                "description": (
                    "Provide 2-3 short keyword variants of 3-6 words each. Include the key entity or topic in every "
                    "query. Vary names, synonyms, or angles. Do not use sentences, instructions, or site: operators."
                ),
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 3,
            },
        },
        "required": ["objective", "search_queries"],
        "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.session_id = f"session_{uuid.uuid4().hex}"

    def tool_request(self, args: dict[str, Any]) -> dict[str, Any] | None:
        """Validate the declared tool shape before spending a search request."""
        queries, objective = args.get("search_queries"), args.get("objective")
        if (not isinstance(objective, str) or not objective.strip()
                or not isinstance(queries, list) or not 1 <= len(queries) <= 3
                or any(not isinstance(query, str) or not query.strip() for query in queries)):
            return None
        return {"objective": objective.strip(), "search_queries": [query.strip() for query in queries]}

    def search_tool(self, request: dict[str, Any], *, max_results: int, client_model: str) -> list[dict[str, str]]:
        key = os.environ.get("PARALLEL_API_KEY")
        if not key:
            raise RuntimeError(f"PARALLEL_API_KEY is required for {self.name}")
        sent, include_domains = site_request_all(self, request["search_queries"])
        advanced: dict[str, Any] = {"max_results": max_results}
        if include_domains:
            advanced["source_policy"] = {"include_domains": include_domains}
        payload, _ = vendor_call(self,
            "POST",
            PARALLEL_SEARCH_URL,
            headers={"x-api-key": key, "Content-Type": "application/json"},
            json_body={
                "objective": request["objective"],
                "search_queries": sent,
                "mode": self.mode,
                "client_model": client_model,
                "session_id": self.session_id,
                "advanced_settings": advanced,
            },
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_parallel_hits(payload, max_results=max_results)


class ParallelAdvancedTool(ParallelFastTool):
    """Parallel's higher-accuracy search mode, run with and without its Extract fetch as in the 20 Nov validation run.
    Parallel's API defaults to `advanced` when `mode` is omitted (parallel-api-search.md:262-265). One 60 s search
    timeout, as every lane."""

    name = "parallel_advanced_tool"
    mode = "advanced"


class FirecrawlSearch(IntentTool):
    """Firecrawl search + scrape: plain `/v2/search`, `{query, limit}`, Firecrawl's general search endpoint. The model
    sees one field, `query`, with the query text Firecrawl gave for this board on 16 Dec 2026 (concise natural-language
    queries, no quoted phrases or `site:` at first, broader when a search returns nothing). Until then it saw
    `firecrawl_search`'s `query` text (firecrawl-mcp-server src/tool-helpers.ts:60, which lists quoted phrases and
    `site:host` among its operators). Left out: `categories` (documented, docs.firecrawl.dev/
    api-reference/endpoint/search.md:311-320, but Firecrawl's tool pushes `developer` for every programming question,
    which this board does not), `scrapeOptions` (fetches pages), `sources` and `domainTools` (Alexandria tools),
    `limit` (8 for every vendor), `includeDomains`/`excludeDomains` (the shared `site:` rule owns the filter)."""

    name = "firecrawl"
    # Firecrawl documents `site:` as a query operator ("Only returns results from a specified website",
    # docs.firecrawl.dev/api-reference/endpoint/search.md:19): `site:` stays in the query as written.
    site_lift: SiteLift = False
    query_description = ("Query for web search. Write a concise natural-language query. Start without quoted phrases "
                         "or `site:`. If a search returns no results, broaden the query.")
    last_meta: dict[str, Any] | None = None

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        key = os.environ.get("FIRECRAWL_API_KEY")
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is required for firecrawl")
        sent, include_domains = site_request(self, query)
        body: dict[str, Any] = {"query": sent, "limit": max_results}
        if include_domains:
            body["includeDomains"] = include_domains
        payload, _ = vendor_call(self,
            "POST",
            FIRECRAWL_SEARCH_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body=body,
            timeout=SEARCH_TIMEOUT_S,
        )
        hits = parse_firecrawl_hits(payload, max_results=max_results)
        # Firecrawl says what it charged: 2 credits for 8 web results, 0 when the only results are
        # `data.additionalResults` (12 Dec 2026).
        if hits and isinstance(payload, dict) and payload.get("creditsUsed") == 0:
            self.last_meta = {**(self.last_meta or {}), "unbilled": True}
        return hits

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del objective
        key = os.environ.get("FIRECRAWL_API_KEY")
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is required for firecrawl")
        payload, _ = vendor_call(self,
            "POST",
            FIRECRAWL_SCRAPE_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body={"url": url, "formats": ["markdown"]},
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_firecrawl_scrape(payload, url=url)


class ExaSearch(IntentTool):
    """Exa search. Fetch is POST /contents with text=true (get_contents)."""

    name = "exa_auto"
    search_type = "auto"
    # Exa honours `site:` in the query and relaxes it when nothing matches (RESTRICTIONS_RELAXED,
    # exa-best-practices.md:324); includeDomains never relaxes. So `site:` stays in the query as written. exa-spec.yaml:3237
    # prefers includeDomains; that filter is the settings-round option `exa_auto_domains`, not the headline.
    site_lift: SiteLift = False
    # Exa's own web-search tool, exa-py 2.28.0 exa_py/tools.py:64-68 `_WebSearchInput.query` (best practices
    # "Describe the pages you want, not a bag of keywords", exa-best-practices.md:76-83).
    query_description = ("Natural language search query. Should be a semantically rich description of the ideal page, "
                         "not just keywords.")
    # exa-spec.yaml:3419-3424 `objective`, with the description Exa gives for exposing it as an agent tool parameter
    # (exa_py/tools.py:24-27, required in the advertised schema: tools.py:59-61).
    intent_field = "objective"
    intent_description = ("Goal for this search turn; say which documents should rank first, which should be "
                          "excluded, and what specific facts or figures to pull from them.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = os.environ.get("EXA_API_KEY")
        if not key:
            raise RuntimeError(f"EXA_API_KEY is required for {self.name}")
        return key

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS, objective: str | None = None
               ) -> list[dict[str, str]]:
        sent, include_domains = site_request(self, query)
        payload, _ = vendor_call(self,
            "POST",
            EXA_SEARCH_URL,
            headers={"x-api-key": self._key(), "Content-Type": "application/json"},
            json_body={
                "query": sent,
                **({"objective": objective} if objective else {}),
                "type": self.search_type,
                "numResults": max_results,
                "contents": {"highlights": True},
                **({"includeDomains": include_domains} if include_domains else {}),
            },
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_exa_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del objective
        payload, _ = vendor_call(self,
            "POST",
            EXA_CONTENTS_URL,
            headers={"x-api-key": self._key(), "Content-Type": "application/json"},
            json_body={"urls": [url], "text": True},
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_exa_contents(payload, url=url)


class ExaAutoDomains(ExaSearch):
    """Settings arm: Exa `includeDomains`, "List of domains or domain paths to include in the search ... Use this
    parameter for domain or path filtering instead of adding a `site:` operator to the query" (exa-spec.yaml:3231-3237).
    Every `site:` host moves into it, and `includeDomains` never relaxes, as `site:` in the query does."""

    name = "exa_auto_domains"
    site_lift: SiteLift = True


class ExaFast(ExaSearch):
    """Legacy Exa mode: "`fast`: use `lite`" (exa-changelog.md:27-30; exa-spec.yaml:3347 "Legacy. Use `lite`
    instead"). A comparison arm, never Exa's headline."""

    name = "exa_fast"
    search_type = "fast"


class ExaInstant(ExaSearch):
    """Legacy Exa mode: "`instant`: use `lite`" (exa-changelog.md:27-29; exa-spec.yaml:3346). A comparison arm,
    never Exa's headline."""

    name = "exa_instant"
    search_type = "instant"


class ExaLite(ExaSearch):
    """Exa `type: "lite"`, Exa's recommended replacement for the legacy `instant` (changelog 19 Oct 2026); body and
    timeout as `exa_instant`."""

    name = "exa_lite"
    search_type = "lite"


class LinkupSearch(IntentTool):
    """Linkup search + fetch.

    Search: depth=fast or standard (subclass), outputType=searchResults ($0.005 each). The model sees `query` from
    Linkup's published tool definition (linkup-for-agents.md:79-95, `linkup_search`). Depth, outputType and the
    result count are fixed by the board; includeDomains comes from the shared `site:` rule.

    Fetch: mode=standard, renderJs=true. JS-rendered markdown extract.
    """

    name = "linkup_fast"
    depth = "fast"
    output_type = "searchResults"
    fetch_mode = "standard"
    render_js = True
    # Linkup's docs never mention `site:`, and includeDomains takes domains: "Restrict the search to up to 100
    # domains" (linkup-for-agents.md:114; OpenAPI "The domains you want to search on").
    site_lift: SiteLift = True
    # linkup-for-agents.md:95, without its last sentence, which is about search-then-scrape chains (deep depth and
    # page scraping, outside this search-only board).
    query_description = ("Natural-language question or instruction. Be specific. Include the key entity, date range, "
                         "or domain when known.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = os.environ.get("LINKUP_API_KEY")
        if not key:
            raise RuntimeError(f"LINKUP_API_KEY is required for {self.name}")
        return key

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json"}

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        q, include_domains = site_request(self, query)
        body: dict[str, Any] = {
            "q": q,
            "depth": self.depth,
            "outputType": self.output_type,
            "maxResults": max_results,
        }
        if include_domains:
            body["includeDomains"] = include_domains
        try:
            payload, _ = vendor_call(self,
                "POST",
                LINKUP_SEARCH_URL,
                headers=self._headers(),
                json_body=body,
                timeout=SEARCH_TIMEOUT_S,
            )
        except requests.HTTPError as exc:
            # Linkup answers "Search query yields no result" with HTTP 400 SEARCH_QUERY_NO_RESULT
            # (docs.linkup.so/pages/documentation/platform/errors): an empty result, not a rejected request.
            meta = dict(getattr(exc, "vendor_meta", None) or {})
            if meta.get("http_status") != 400 or "SEARCH_QUERY_NO_RESULT" not in str(meta.get("error_body") or ""):
                raise
            payload = {"results": []}
        return parse_linkup_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del objective
        payload, _ = vendor_call(self,
            "POST",
            LINKUP_FETCH_URL,
            headers=self._headers(),
            json_body={
                "url": url,
                "mode": self.fetch_mode,
                "renderJs": self.render_js,
            },
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_linkup_fetch(payload, url=url)


class LinkupStandard(LinkupSearch):
    name = "linkup_standard"
    depth = "standard"


class TavilySearch(IntentTool):
    """Tavily search + extract.

    `tavily_fast` (search_depth=fast) is not on either board: the boards run Tavily basic and advanced only. The
    `tavily` alias is the headline,
    `tavily_advanced`. include_answer and include_raw_content stay off: the agent writes the answer; fetch owns page
    bodies. Fetch: extract_depth=basic, format=markdown.

    Every call of one attempt carries one `X-Session-Id` (one backend object per attempt): "opaque identifier for a
    session of related requests ... all requests from one user task" (docs.tavily.com/documentation/api-headers.md,
    "Session Tracking"; used for attribution and analytics).
    """

    name = "tavily_fast"
    search_depth = "fast"
    extract_depth = "basic"
    chunks_per_source = 3
    # Tavily's include_domains takes hosts only (docs.tavily.com/changelog, Aug 2026, include_domains_mode).
    site_lift: SiteLift = True
    # Tavily's official MCP server, `tavily_search` `query` (github.com/tavily-ai/tavily-mcp src/index.ts:173-176 at
    # ff166aa8, 5 Nov 2026). Its other fields are request options the board fixes.
    query_description = ("Search query. Keep it short and specific, in the words the page itself would use; one idea "
                         "per query.")
    last_meta: dict[str, Any] | None = None

    def __init__(self) -> None:
        self.session_id = str(uuid.uuid4())

    def _key(self) -> str:
        key = os.environ.get("TAVILY_API_KEY")
        if not key:
            raise RuntimeError(f"TAVILY_API_KEY is required for {self.name}")
        return key

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json",
                "X-Session-Id": self.session_id}

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        sent, include_domains = site_request(self, query)
        body: dict[str, Any] = {
            "query": sent,
            "search_depth": self.search_depth,
            "max_results": max_results,
            "chunks_per_source": self.chunks_per_source,
            "include_answer": False,
            "include_raw_content": False,
            "topic": "general",
        }
        if include_domains:
            body["include_domains"] = include_domains
        payload, _ = vendor_call(self,
            "POST",
            TAVILY_SEARCH_URL,
            headers=self._headers(),
            json_body=body,
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_tavily_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        body: dict[str, Any] = {
            "urls": [url],
            "extract_depth": self.extract_depth,
            "format": "markdown",
            "timeout": 60,
        }
        if objective.strip():
            body["query"] = objective.strip()
        payload, _ = vendor_call(self,
            "POST",
            TAVILY_EXTRACT_URL,
            headers=self._headers(),
            json_body=body,
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_tavily_extract(payload, url=url)


class TavilyBasic(TavilySearch):
    name = "tavily_basic"
    search_depth = "basic"
    extract_depth = "basic"


class TavilyAdvanced(TavilySearch):
    name = "tavily_advanced"
    search_depth = "advanced"
    extract_depth = "advanced"


class NimbleLite(IntentTool):
    """Nimble Search + standalone Extract.

    The model writes `query` with the description in Nimble's documented function-calling schema `nimble_search`
    (nimble-openai-tools.md:199); the Nimble MCP schema is not public without an authenticated call
    (nimble-mcp-server.md:118-124). The body is the one Nimble's own OpenCode coding-agent plugin sends, `query`,
    `search_depth` and `max_results` (nimble-opencode-plugin-readme.md:71-75): `full_content` and `focus` stay at their
    API defaults, false and general (nimble-api-search.md:61, 110), and are not sent. Fetch: /v2/extract, markdown.
    """

    name = "nimble_lite"
    depth = "lite"
    focus: str | None = None
    # include_domains: "List of domains to include in search results. Maximum 50 domains."
    # (nimble-api-search.md:115-123); no saved Nimble page documents `site:` in the query.
    site_lift: SiteLift = True
    query_description = "The search query to execute"
    last_meta: dict[str, Any] | None = None

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        key = os.environ.get("NIMBLE_API_KEY")
        if not key:
            raise RuntimeError(f"NIMBLE_API_KEY is required for {self.name}")
        sent, include_domains = site_request(self, query)
        body: dict[str, Any] = {"query": sent, "search_depth": self.depth, "max_results": max_results}
        if self.focus:
            body["focus"] = self.focus
        if include_domains:
            body["include_domains"] = include_domains
        payload, _ = vendor_call(self, "POST", _NIMBLE_SEARCH_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body=body, timeout=SEARCH_TIMEOUT_S)
        return _nimble_search_hits(payload, max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        key = os.environ.get("NIMBLE_API_KEY")
        if not key:
            raise RuntimeError(f"NIMBLE_API_KEY is required for {self.name}")
        # driver "max": "run every driver in parallel and return the first successful response" (Nimble Extract API
        # reference); every Nimble read of the 17 Nov validation run sent it, and a run without it got HTTP 500 on 17
        # of 70 reads.
        payload, _ = vendor_call(self, "POST", _NIMBLE_EXTRACT_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body={"url": url, "formats": ["markdown"], "driver": "max"}, timeout=FETCH_TIMEOUT_S)
        return _nimble_extract_page(payload, url, DEFAULT_MAX_FETCH_CHARS)


class NimbleStandard(NimbleLite):
    """Nimble's headline: standard is "the default depth when a request omits search_depth"
    (nimble-search-best-practices.md:32), "Rich content (~2K chars) optimized for AI agents"
    (nimble-api-search.md:205)."""

    name = "nimble_standard"
    depth = "standard"


class NimbleLiteCoding(NimbleLite):
    """Settings arm: lite with `focus: "coding"` ("Code examples, debugging, API documentation", nimble-search.md:499;
    "Focus modes only work with search_depth: lite", :508). Billed as lite (nimble-pricing.md:47)."""

    name = "nimble_lite_coding"
    focus = "coding"


class BraveSearch(IntentTool):
    """Brave LLM Context search-only.

    POST /res/v1/llm/context — the agent/RAG endpoint, not Web Search
    (/res/v1/web/search). Returns pre-extracted snippets per URL so search-only
    runs have grounding text without a fetch hop. fetch() is not implemented.
    """

    name = "brave"
    maximum_number_of_tokens: int | None = None
    # Brave applies `site:` itself (`operators` default true, brave-llm-context.txt:28; `site:` "Returns web pages from
    # only a specific website or domain", api-dashboard.search.brave.com/documentation/resources/search-operators):
    # `site:` stays in the query as written.
    site_lift: SiteLift = False
    # Brave's official MCP server, `brave_llm_context` (github.com/brave/brave-search-mcp-server
    # src/tools/llm_context/index.ts:13 and schemas/input.ts:119-127 at e7da0f19, 9 Nov 2026), whose `query` is sent
    # as `q`. Its limits are stricter than the API's 600 characters and 75 words (brave-llm-context.txt:28).
    query_description = ("The user's search query term. Query can not be empty. Maximum of 400 characters and 50 words "
                         "in the query.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = os.environ.get("BRAVE_SEARCH_API_KEY")
        if not key:
            raise RuntimeError("BRAVE_SEARCH_API_KEY is required for brave")
        return key

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        n = max(1, min(int(max_results), 50))
        sent, _ = site_request(self, query)
        payload, _ = vendor_call(
            self,
            "POST",
            BRAVE_LLM_CONTEXT_URL,
            headers={
                "X-Subscription-Token": self._key(),
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            # `count` omitted: "leave count ... unset" (brave-llm-context.txt:28). `enable_local`
            # omitted: "For most use cases, you can omit enable_local entirely" (brave-llm-context.txt:28, Local Recall).
            json_body={
                "q": sent,
                "maximum_number_of_urls": n,
                "maximum_number_of_tokens": self.maximum_number_of_tokens or min(8192, max(2048, n * 1024)),
            },
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_brave_hits(payload, max_results=n)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del url, objective
        raise RuntimeError("brave is LLM Context search-only; web_fetch is not wired")


class BraveTokens(BraveSearch):
    """Settings arm: Brave `maximum_number_of_tokens` (1024-32768), the one size control Brave documents: "To fit your
    LLM's context window, set only `maximum_number_of_tokens`" (brave-llm-context.txt:28) and "Use the smallest
    `maximum_number_of_tokens` that meets your needs" (:97). 6,100 is the largest multiple of 100 under which no saved
    Brave search would have passed the 32,000-character preview; at the default 8,192 some did."""

    name = "brave_tokens_6100"
    maximum_number_of_tokens = 6100


def _rapidapi_upstream_refusal(meta: dict[str, Any]) -> int | None:
    """401 or 403 when the RapidAPI gateway's `x-service-info` header lists one: google-search74 can reply HTTP 200
    with `{"c":[401]}` and no results when the key is refused."""
    headers = (meta.get("response") or {}).get("headers") or {}
    raw = next((value for key, value in headers.items() if key.lower() == "x-service-info"), "")
    try:
        info = json.loads(raw) if raw else {}
    except ValueError:
        return None
    codes = info.get("c") if isinstance(info, dict) else None
    return next((code for code in codes if code in (401, 403)), None) if isinstance(codes, list) else None


class SerpSearch:
    """RapidAPI Google Search (google-search74) search-only.

    GET / with `query` (Google operators, `site:` included, serp-rapidapi-google-search74.md §4) and `limit`.
    `related_keywords` stays off ("Enable related_keywords only when you need it", §10). No vendor agent tool is
    published, so the model sees QUERY_PARAMETER. An HTTP 200 whose `x-service-info` lists an upstream 401 or 403 is
    the key refused, not an empty search: `upstream_status` makes it `auth_configuration`. fetch() is not implemented.
    """

    name = "serp"
    # Google operators, `site:` included (serp-rapidapi-google-search74.md §4); no domain filter: `site:` stays as written.
    site_lift: SiteLift = False
    locale: dict[str, str] = {}
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = os.environ.get("RAPIDAPI_KEY")
        if not key:
            raise RuntimeError("RAPIDAPI_KEY is required for serp")
        return key

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        n = max(1, min(int(max_results), 10))
        sent, _ = site_request(self, query)
        payload, meta = vendor_call(
            self,
            "GET",
            SERP_SEARCH_URL,
            headers={
                "x-rapidapi-key": self._key(),
                "x-rapidapi-host": SERP_HOST,
                "Accept": "application/json",
            },
            params={"query": sent, "limit": n, **self.locale},
            timeout=SEARCH_TIMEOUT_S,
        )
        refused = _rapidapi_upstream_refusal(meta)
        if refused:
            self.last_meta = {**meta, "upstream_status": refused}
            raise RuntimeError(f"RapidAPI x-service-info reports upstream HTTP {refused} behind HTTP 200")
        return parse_serp_hits(payload, max_results=n)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del url, objective
        raise RuntimeError("serp is RapidAPI search-only; web_fetch is not wired")


class SerpEnUs(SerpSearch):
    """Settings arm: `hl=en`, `gl=us`, listed in the playground Params tab ("Language code", "Country code";
    serp-rapidapi-google-search74.md:27); its locale "appears to be decided server-side and is not stable. Test
    explicitly" (§11)."""

    name = "serp_en_us"
    locale = {"hl": "en", "gl": "us"}


def _first_env(*names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


class YouSearch(IntentTool):
    """You.com Web Search + Contents.

    Search: POST /v1/search with snippets only (no extraction). Fetch: Contents
    API for known URLs — not extraction-on-search, so the two boards differ.
    Dual-split, same pattern as Firecrawl.
    """

    name = "you"
    # You honours `site:` in the query ("Searches for webpages from a particular domain",
    # you.com/docs/guides/search/search-operators.md:21): `site:` stays in the query as written.
    site_lift: SiteLift = False
    # You's official MCP server, `you-search` `query` (you.com/docs/agents/mcp-server.md:329, 462-469; schema text from
    # the hosted server's tools/list as listed at glama.ai/mcp/servers/youdotcom-oss/mcp/tools/you-search, v4.0.6, read
    # 11 Nov 2026), with `lang:` and `loc:` left out: they map to You's language and country parameters, which this
    # board does not send, and You's API operator list has `site:` and `filetype:` (search-operators.md:21-22).
    query_description = ("Short natural-language phrase describing one thing to find, e.g. \"tariff exemptions for "
                         "semiconductor imports 2026\". Inline `site:` filters are mapped automatically. Max 50 words "
                         "/ 400 characters after operator mapping.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = _first_env("YDC_API_KEY", "YOU_API_KEY", "YOU_KEY")
        if not key:
            raise RuntimeError("YDC_API_KEY is required for you")
        return key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self._key(), "Content-Type": "application/json"}

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        n = max(1, min(int(max_results), 100))
        sent, _ = site_request(self, query)
        payload, _ = vendor_call(
            self,
            "POST",
            YOU_SEARCH_URL,
            headers=self._headers(),
            json_body={"query": sent, "count": n},
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_you_hits(payload, max_results=n)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del objective
        payload, _ = vendor_call(
            self,
            "POST",
            YOU_CONTENTS_URL,
            headers=self._headers(),
            json_body={"urls": [url], "formats": ["markdown"], "crawl_timeout": 20},
            timeout=FETCH_TIMEOUT_S,
        )
        return parse_you_contents(payload, url=url)


class YouHighlights(YouSearch):
    """You.com Highlights with separate Contents API fetch.

    POST /v1/search with extraction.extraction_mode=highlights. Query-aware
    passages land in contents.highlights; default snippets are omitted. Fetch
    uses the separate Contents API on search + fetch boards.
    """

    name = "you_highlights"
    knowledge: str | None = None
    # Approximate highlight tokens for the whole response (You docs: 1024-8192, default 8192 when omitted).
    total_max_tokens: int | None = None

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        n = max(1, min(int(max_results), 100))
        sent, include_domains = site_request(self, query)
        highlights = {"total_max_tokens": self.total_max_tokens} if self.total_max_tokens else {}
        payload, _ = vendor_call(
            self,
            "POST",
            YOU_SEARCH_URL,
            headers=self._headers(),
            json_body={
                "query": sent,
                "count": n,
                "extraction": {"extraction_mode": "highlights", **({"highlights": highlights} if highlights else {})},
                **({"knowledge": self.knowledge} if self.knowledge else {}),
                **({"include_domains": include_domains} if include_domains else {}),
            },
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_you_hits(payload, max_results=n)

class YouHighlightsCore(YouHighlights):
    name = "you_highlights_core"
    knowledge = "core"


class YouHighlightsCoreDocumented(YouHighlightsCore):
    """Settings arm, not a headline lane. You's documented `include_domains`, a strict
    domain allowlist (you.com/docs/api-reference/search/v1-search.md:42), and `extraction.highlights.total_max_tokens` (line 136). 7,000 tokens is about 28,000
    characters, so You's own budget, not the shared 32,000-character one, decides what text arrives."""

    name = "you_highlights_core_documented"
    site_lift: SiteLift = True
    total_max_tokens = 7000


class FirecrawlDomains(FirecrawlSearch):
    """Settings arm, not a headline lane. Firecrawl's documented `includeDomains`
    ("hostnames only, without protocol or path", docs.firecrawl.dev/api-reference/endpoint/search.md:73) on its
    default web search."""

    name = "firecrawl_domains"
    site_lift: SiteLift = True


@dataclass
class _McpClient(FirecrawlMcp):
    """FirecrawlMcp over vendor_call: each JSON-RPC request leaves its meta on the backend, as every other vendor's
    HTTP call does, so the agent's records and the offline probe see it. An HTTP failure raises like any vendor
    call; the client only sees the server's replies, sent as SSE `data:` lines (vendor_request parses them)."""

    backend: Any = None

    def _post(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            **({"Mcp-Session-Id": self.session_id} if self.session_id else {}),
        }
        payload, meta = vendor_call(self.backend, "POST", self.url, headers=headers, json_body=body,
                                    timeout=self.timeout)
        replied = {name.lower(): value for name, value in meta["response"]["headers"].items()}
        self.session_id = replied.get("mcp-session-id", self.session_id)
        return meta["http_status"], payload if isinstance(payload, list) else [payload]


# Firecrawl's MCP server answers a refused key or an empty balance with HTTP 200 and a tool error whose text says so.
_MCP_KEY_REFUSED = ("api key is invalid", "invalid api key", "revoked", "unauthorized")
_MCP_OUT_OF_CREDIT = ("insufficient credits", "payment required")


class FirecrawlMcpBackend:
    """Firecrawl MCP (Scout + Alexandria): Firecrawl's hosted MCP server as the agent's tool set. The model gets the
    server's own tools, names, descriptions and schemas (`tools` in tools/firecrawl.yaml: web search, page scrape,
    Alexandria library search and read) and picks which to call; agent.run_agent charges each data call as one
    search, each scrape as one fetch, and catalogue browsing as nothing, and prices each call from the credits its
    reply reports at `usd_per_credit`. `search` and `fetch` are the same two tools for warm_up and the offline probe."""

    name = "firecrawl_mcp"
    last_meta: dict[str, Any] | None = None

    def __init__(self) -> None:
        config = yaml.safe_load((Path(__file__).resolve().parent.parent / "tools" / "firecrawl.yaml").read_text())
        self.tools = tuple(config["setups"][self.name].get("tools") or DEFAULT_TOOLS)
        self.usd_per_credit = float(config["usd_per_credit"])
        self._client: _McpClient | None = None

    @property
    def client(self) -> _McpClient:
        if self._client is None:
            # from_env reads FIRECRAWL_API_KEY (the probe fakes it by FirecrawlSearch's literal) and FIRECRAWL_MCP_URL.
            self._client = _McpClient.from_env(tools=self.tools, backend=self)
        return self._client

    def mcp_tools(self, allow_fetch: bool) -> list[dict[str, Any]]:
        return self.client.tool_specs(allow_fetch=allow_fetch)

    def mcp_instructions(self, allow_fetch: bool) -> str:
        return self.client.system_instructions(allow_fetch=allow_fetch)

    def tool_kind(self, name: str) -> str:
        """What a call of this tool is charged as: a `fetch`, free `catalogue` browsing, or a `search`."""
        return "fetch" if self.client.is_fetch(name) else "catalogue" if self.client.is_free(name) else "search"

    def call_tool(self, name: str, arguments: dict[str, Any]) -> McpCall:
        reply = self.client.call(name, arguments)
        text = (reply.error or "").lower() if reply.is_error else ""
        refused = (401 if any(p in text for p in _MCP_KEY_REFUSED)
                   else 402 if any(p in text for p in _MCP_OUT_OF_CREDIT) else None)
        if refused:
            # Our key or balance, not the tool's content error: `upstream_status` makes it auth_configuration or
            # account_billing, which stop the attempt like the same HTTP status would.
            self.last_meta = {**(self.last_meta or {}), "upstream_status": refused}
            raise RuntimeError(f"{name}: {reply.error}")
        return reply

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        reply = self.call_tool("firecrawl_search", {"query": query, "limit": max_results, "objective": query})
        if reply.is_error:
            raise RuntimeError(reply.error)
        return parse_firecrawl_hits(json.loads(reply.text), max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        reply = self.call_tool("firecrawl_scrape", {"url": url, "objective": objective or url})
        if reply.is_error:
            raise RuntimeError(reply.error)
        return parse_firecrawl_scrape(json.loads(reply.text), url=url)


class TinyfishSearch(IntentTool):
    """TinyFish Search + Fetch.

    Search: GET api.search.tinyfish.ai (no count param; slice to max_results). The model sees TinyFish's own search
    tool fields (docs.tinyfish.ai/integrations/fireworks.md, `SEARCH_TOOL`, read 11 Nov 2026): `query` "Search query"
    and `purpose`, required because the tool says "Always provide purpose". `domain_type` stays at its "web" default.
    Fetch: POST api.fetch.tinyfish.ai format=markdown. Dual-split.
    """

    name = "tinyfish"
    # TinyFish calls `site:` in the query "Deprecated for domain filtering" and says to prefer include_domains, a list
    # of domains (tinyfish-search-reference.md:29-33, 51-53).
    site_lift: SiteLift = True
    query_description = "Search query"
    # fireworks.md `purpose` parameter text; the OpenAPI `purpose` description is the same.
    intent_field = "purpose"
    intent_description = ("Why this search is being run — the underlying goal or task the results will be used for. "
                          "Used to better rank results against your intent.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = _first_env("TINYFISH_API_KEY", "TINYFISH_KEY")
        if not key:
            raise RuntimeError("TINYFISH_API_KEY is required for tinyfish")
        return key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self._key(), "Accept": "application/json"}

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS, purpose: str | None = None
               ) -> list[dict[str, str]]:
        sent, include_domains = site_request(self, query)
        params: dict[str, Any] = {"query": sent, **({"purpose": purpose[:2000]} if purpose else {})}
        if include_domains:
            params["include_domains"] = ",".join(include_domains)
        payload, _ = vendor_call(
            self,
            "GET",
            TINYFISH_SEARCH_URL,
            headers=self._headers(),
            params=params,
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_tinyfish_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        body: dict[str, Any] = {"urls": [url], "format": "markdown"}
        if objective.strip():
            body["purpose"] = objective.strip()[:2000]
        payload, _ = vendor_call(
            self,
            "POST",
            TINYFISH_FETCH_URL,
            headers={**self._headers(), "Content-Type": "application/json"},
            json_body=body,
            timeout=TINYFISH_FETCH_TIMEOUT_S,
        )
        return parse_tinyfish_fetch(payload, url=url)


class TinyfishNoPurpose(TinyfishSearch):
    """Settings arm: TinyFish's documented API default, `purpose` omitted: "An optional short statement of why you are
    searching ... When omitted, search behaves exactly as before" (tinyfish-search-reference.md:35-40). The headline
    sends the agent-written `purpose`, as TinyFish's own tool tells the agent to ("Always provide purpose")."""

    name = "tinyfish_no_purpose"
    intent_field = None
    intent_description = ""


class TakoSearch(IntentTool):
    """Tako Search, web source only, search-only.

    The body is the one Tako's own `tako_search` tool builds (tako-mcp-tako-search-ts.md:154-194): `sources.web` with
    `highlights` true, and `effort` omitted, which is fast, the documented default (tako-search-for-coding-agent.md:76).
    Left out under content_mode: the data source (Tako datasets and variable-cost cards,
    tako-search-v3-reference.md:913-916), `include_contents` (full page text, :975-977) and the Answer endpoint.
    No fetch.
    """

    name = "tako"
    highlights = True
    snippet_max_chars: int | None = None
    # include_domains: "Send a bare host" (tako-search-v3-reference.md:993-996); Tako's docs never mention `site:`.
    site_lift: SiteLift = True
    # tako-mcp-tako-search-ts.md:92-93 QUERY_DESCRIBE; TRAFFIC_QUERY_SENTENCE (:94-95) is about traffic data cards this
    # lane does not request.
    query_description = ("Natural-language search query (e.g. \"US GDP growth\", \"Intel vs Nvidia revenue\"). "
                         "Double-quote a multi-word name to keep it one entity (\"tesla motors\" club revenue); an "
                         "unpaired quote disables quoting.")
    last_meta: dict[str, Any] | None = None

    def _key(self) -> str:
        key = _first_env("TAKO_API_KEY")
        if not key:
            raise RuntimeError(f"TAKO_API_KEY is required for {self.name}")
        return key

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        n = max(1, min(int(max_results), 20))
        sent, include_domains = site_request(self, query)
        web: dict[str, Any] = {"count": n}
        if self.highlights:
            web["highlights"] = True
        if self.snippet_max_chars:
            web["snippet_max_chars"] = self.snippet_max_chars
        if include_domains:
            web["include_domains"] = include_domains
        payload, _ = vendor_call(
            self,
            "POST",
            TAKO_SEARCH_URL,
            headers={"X-API-Key": self._key(), "Content-Type": "application/json"},
            json_body={"query": sent, "sources": {"web": web}},
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_tako_hits(payload, max_results=n)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del url, objective
        raise RuntimeError(f"{self.name} is Tako search-only; web_fetch is not wired")


class TakoPlain(TakoSearch):
    """Settings arm: the API default snippet, the page's opening text (`highlights` default false,
    tako-search-v3-reference.md:1020-1030)."""

    name = "tako_plain"
    highlights = False


class TakoSnippet3400(TakoSearch):
    """Settings arm: `snippet_max_chars` 3400, which Tako "uses exactly" (tako-search-v3-reference.md:1014-1017): 8 hits
    fit the 32,000-character preview after the largest v1 url + title total."""

    name = "tako_snippet_3400"
    snippet_max_chars = 3400


class PerplexitySearch:
    """Perplexity Search API `POST /search`, search-only: Perplexity has no page-open API.

    No `search_context_size`: it is not a Search API field (perplexity-api-search-post.md:107-169). `search_type`
    omitted is web, the default (:124-135). One request is billed once whatever the number of queries in it
    (perplexity-search-quickstart.md:281) and is one search in the budget.
    """

    search_type: str | None = None
    budget: dict[str, int] = {}
    # search_domain_filter takes root domains, max 20 (perplexity-domain-filter.md:13, 80-110); the docs document no
    # `site:` operator.
    site_lift: SiteLift = True
    last_meta: dict[str, Any] | None = None

    def _post(self, query: str | list[str], include_domains: list[str], max_results: int) -> list[dict[str, str]]:
        key = _first_env("PERPLEXITY_API_KEY", "PERPLEXITY_API")
        if not key:
            raise RuntimeError(f"PERPLEXITY_API_KEY is required for {self.name}")
        body: dict[str, Any] = {"query": query, "max_results": max_results, **self.budget}
        if self.search_type:
            body["search_type"] = self.search_type
        if include_domains:
            body["search_domain_filter"] = include_domains
        payload, _ = vendor_call(
            self,
            "POST",
            PERPLEXITY_SEARCH_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body=body,
            timeout=SEARCH_TIMEOUT_S,
        )
        return parse_perplexity_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del url, objective
        raise RuntimeError(f"{self.name} is Perplexity search-only; web_fetch is not wired")


class PerplexityWebTool(PerplexitySearch):
    """Perplexity's headline: the Search API as a function tool for an agent on another provider
    (perplexity-search-overview.md:224-231). The model writes `queries`, an array of strings, under Perplexity's own
    parameter wording (perplexity-agent-sdk-openai.md:58-62); entries after the third are dropped, as Perplexity's
    handler does (`queries[:3]`, :146-147), and the array is sent as `query`. `search_domain_filter` is request-wide, so
    `site:` hosts are lifted only when every query names the same hosts (`site_request_all`). Each query in the array is
    one of the searches in the budget (`queries_field`); the request is billed once."""

    name = "perplexity_web_tool"
    queries_field = "queries"
    tool_parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "description": ("An array of keyword-based search queries. Each query should be short, as longer "
                                "queries may reduce performance. Do not provide more than three queries to maintain "
                                "efficiency."),
                "items": {"type": "string"},
            },
        },
        "required": ["queries"],
        "additionalProperties": False,
    }

    def tool_request(self, args: dict[str, Any]) -> dict[str, Any] | None:
        queries = args.get("queries")
        if (not isinstance(queries, list) or not queries
                or any(not isinstance(query, str) or not query.strip() for query in queries)):
            return None
        return {"queries": [query.strip() for query in queries[:3]]}

    def search_tool(self, request: dict[str, Any], *, max_results: int, client_model: str) -> list[dict[str, str]]:
        del client_model
        sent, include_domains = site_request_all(self, request["queries"])
        return self._post(sent, include_domains, max_results)

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        return self.search_tool({"queries": [query]}, max_results=max_results, client_model="")


class PerplexityFastTool(PerplexityWebTool):
    """Settings arm: `search_type: "fast"`, for "Day-to-day agentic work: tool calls inside agent loops"
    (perplexity-fast-search.md:21-24)."""

    name = "perplexity_fast_tool"
    search_type = "fast"


class PerplexityWebToolBudget(PerplexityWebTool):
    """Settings arm: "Cap the text you hand the model with max_tokens_per_page ... and max_tokens"
    (perplexity-search-overview.md:124); 1024 per page is the MCP server's default
    (perplexity-mcp-search-tool.md:31)."""

    name = "perplexity_web_tool_budget"
    budget = {"max_tokens": 8000, "max_tokens_per_page": 1024}


class PerplexityWebToolSiteq(PerplexityWebTool):
    """Comparison arm: every query goes out with its `site:` unchanged and no domain filter."""

    name = "perplexity_web_tool_siteq"
    site_lift: SiteLift = None


class PerplexityWebMcp(IntentTool, PerplexitySearch):
    """Settings arm: Perplexity's MCP `perplexity_search` tool, one `query` "Search query string"
    (perplexity-mcp-search-tool.md:9) and the handler's `max_tokens_per_page` default 1024 (:31); its other fields are
    filters and options the board fixes."""

    name = "perplexity_web_mcp"
    budget = {"max_tokens_per_page": 1024}
    query_description = "Search query string"

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        sent, include_domains = site_request(self, query)
        return self._post(sent, include_domains, max_results)


class KeenableSearch(IntentTool):
    """Keenable Search, keyed `POST /v1/search`, search-only.

    The model writes `query` in the wording of Keenable's SDK SEARCH_TOOL (keenable 0.1.3, keenable-sdk-tools.md:44);
    the tool's optional `site` and `published_after` (:215-219) are filters the board fixes, so they are left out.
    `mode` is sent, since an organization can have another default (keenable-credits.md:41), and the reply's `mode`,
    "The mode that served the request" (keenable-api-reference-search.md:221-223), must equal it; otherwise the call is
    `served_mode_mismatch`. Cards, results Keenable writes itself, are off (`disable_cards`, :205-207). Every call of
    one attempt carries one `X-Keenable-Session-Id` (:209-211; one backend object per attempt).
    """

    name = "keenable_pro"
    mode = "pro"
    snippet_max_length: int | None = None
    # `site:` in the query keeps pages on that site (keenable-api-reference-search.md:514-522); Keenable has no domain
    # filter, so `site:` stays in the query as written.
    site_lift: SiteLift = False
    query_description = "What to look for, described in natural language rather than keywords."
    last_meta: dict[str, Any] | None = None

    def __init__(self) -> None:
        self.session_id = str(uuid.uuid4())

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
        key = os.environ.get("KEENABLE_API_KEY")
        if not key:
            raise RuntimeError(f"KEENABLE_API_KEY is required for {self.name}")
        sent, _ = site_request(self, query)
        body: dict[str, Any] = {"query": sent, "mode": self.mode, "max_results": max_results, "disable_cards": True}
        if self.snippet_max_length:
            body["snippet_max_length"] = self.snippet_max_length
        payload, meta = vendor_call(
            self,
            "POST",
            KEENABLE_SEARCH_URL,
            headers={"X-API-Key": key, "Content-Type": "application/json", "X-Keenable-Title": "OpenBenchmarks",
                     "X-Keenable-Session-Id": self.session_id},
            json_body=body,
            timeout=SEARCH_TIMEOUT_S,
        )
        data = payload if isinstance(payload, dict) else {}
        if data.get("mode") != self.mode:
            self.last_meta = {**meta, "served_mode_mismatch": True}
            raise RuntimeError(f"{self.name} sent mode {self.mode!r}; Keenable served {data.get('mode')!r}")
        return parse_keenable_hits(payload, max_results=max_results)

    def fetch(self, url: str, *, objective: str = "") -> dict[str, str]:
        del url, objective
        raise RuntimeError(f"{self.name} is Keenable search-only; web_fetch is not wired")


class KeenableRealtime(KeenableSearch):
    """Settings arm: the other documented mode, "The fastest response" (keenable-best-practices.md:164), billed as
    `search.realtime` (keenable-api-reference-search.md:157)."""

    name = "keenable_realtime"
    mode = "realtime"


class KeenableProSnippet4000(KeenableSearch):
    """Settings arm: `snippet_max_length` 4000 (range 180-10000, keenable-api-reference-search.md:201-203): 8 x 4,000
    is the 32,000-character preview."""

    name = "keenable_pro_snippet4000"
    snippet_max_length = 4000


def parse_parallel_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        excerpts = item.get("excerpts") or []
        snippet = "\n".join(part for part in excerpts if isinstance(part, str))
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": snippet,
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_firecrawl_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """`data.web`, then `data.additionalResults`: the supplemental records (`url`, `title`, `summary`) Firecrawl's
    search returns by default on standard plans, as ours is, and its own search tool shows (docs.firecrawl.dev/
    api-reference/endpoint/search.md, Search Enrichment; firecrawl-mcp-server src/server.ts searchResult), up to
    max_results like every vendor. A record whose url a web result already has is shown once, as the web result."""
    data = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(data, dict):
        rows = [*(data.get("web") or data.get("results") or []), *(data.get("additionalResults") or [])]
    elif isinstance(data, list):
        rows = data
    else:
        rows = []
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link")
        if not url:
            continue
        url = str(url)
        if url in seen:
            continue
        seen.add(url)
        snippet = item.get("description") or item.get("snippet") or item.get("markdown") or item.get("summary") or ""
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(snippet),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_parallel_extract(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    errors = (payload or {}).get("errors") or []
    results = (payload or {}).get("results") or []
    if errors and not results:
        first = errors[0] if isinstance(errors[0], dict) else {}
        detail = first.get("content") or first.get("error_type") or "extract failed"
        raise RuntimeError(f"{url}: {detail}")
    item = results[0] if results and isinstance(results[0], dict) else {}
    excerpts = item.get("excerpts") or []
    excerpt_text = "\n\n".join(part for part in excerpts if isinstance(part, str))
    raw = str(item.get("full_content") or excerpt_text or "")
    return {
        "url": str(item.get("url") or url),
        "title": str(item.get("title") or ""),
        "content": raw[:max_chars],
    }


def parse_firecrawl_scrape(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    if isinstance(payload, dict) and payload.get("success") is False:
        raise RuntimeError(str(payload.get("error") or "scrape failed"))
    data = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(data, dict):
        data = payload if isinstance(payload, dict) else {}
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    content = str(data.get("markdown") or data.get("content") or "")
    if not content:
        raise RuntimeError(f"{url}: scrape returned no markdown")
    return {
        "url": str(meta.get("sourceURL") or meta.get("url") or data.get("url") or url),
        "title": str(meta.get("title") or data.get("title") or ""),
        "content": content[:max_chars],
    }


def join_preview(parts: list[str]) -> str:
    """Every text field a result returned, in API order; empty and repeated text dropped."""
    kept: list[str] = []
    for part in parts:
        text = part.strip()
        if text and not any(text in prev for prev in kept):
            kept.append(text)
    return "\n".join(kept)


def fit_search_budget(hits: list[dict[str, str]]) -> list[dict[str, str]]:
    """Hits as the agent sees them under SEARCH_PREVIEW_BUDGET_CHARS, the same for every vendor.

    Every hit's url + title is reserved first, so no returned result disappears; the rest of the budget fills
    previews in API order, and the hit that overflows keeps its preview cut there. Hits whose url + title alone
    exceed what is left are dropped from the end.
    """
    kept_hits: list[dict[str, str]] = []
    left = SEARCH_PREVIEW_BUDGET_CHARS
    for hit in hits:
        size = len(str(hit.get("url") or "")) + len(str(hit.get("title") or ""))
        if size > left:
            break
        left -= size
        kept_hits.append(hit)
    shown: list[dict[str, str]] = []
    for hit in kept_hits:
        snippet = str(hit.get("snippet") or "")[:left]
        left -= len(snippet)
        shown.append({**hit, "snippet": snippet})
    return shown


def parse_exa_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        highlights = item.get("highlights") or []
        if isinstance(highlights, list) and highlights:
            snippet = "\n".join(part for part in highlights if isinstance(part, str))
        else:
            snippet = str(item.get("summary") or item.get("text") or "")
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": snippet,
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_exa_contents(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    results = (payload or {}).get("results") or []
    item = results[0] if results and isinstance(results[0], dict) else {}
    raw = item.get("text") or item.get("excerpt") or ""
    if isinstance(raw, dict):
        raw = raw.get("text") or ""
    content = str(raw)
    if not content:
        raise RuntimeError(f"{url}: contents returned no text")
    return {
        "url": str(item.get("url") or url),
        "title": str(item.get("title") or ""),
        "content": content[:max_chars],
    }


def parse_linkup_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict) or item.get("type") == "image" or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("name") or item.get("title") or ""),
            "snippet": str(item.get("content") or item.get("snippet") or ""),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_linkup_fetch(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    data = payload if isinstance(payload, dict) else {}
    content = str(data.get("markdown") or data.get("content") or "")
    if not content:
        raise RuntimeError(f"{url}: fetch returned no markdown")
    return {
        "url": url,
        "title": str(data.get("title") or ""),
        "content": content[:max_chars],
    }


def parse_tavily_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in (payload or {}).get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(item.get("content") or ""),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_brave_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """Map LLM Context grounding.generic[] snippets plus sources[url].snippet to url/title/snippet."""
    grounding = payload.get("grounding") if isinstance(payload, dict) else None
    rows = grounding.get("generic") if isinstance(grounding, dict) else None
    if not isinstance(rows, list):
        rows = []
    sources = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(sources, dict):
        sources = {}
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        chunks = item.get("snippets") or []
        parts = [str(part) for part in chunks if part] if isinstance(chunks, list) else [str(chunks)]
        source = sources.get(url)
        if isinstance(source, dict):
            parts.append(str(source.get("snippet") or ""))
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": join_preview(parts),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_serp_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """Map google-search74 organic results to url/title/snippet."""
    rows = (payload or {}).get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        rows = []
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("link")
        if not url:
            continue
        url = str(url)
        if url in seen:
            continue
        seen.add(url)
        snippet = item.get("description") or item.get("snippet") or item.get("content") or ""
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(snippet),
        })
        if len(hits) >= max_results:
            break
    return hits


def _you_hit_text(item: dict[str, Any]) -> str:
    contents = item.get("contents") if isinstance(item.get("contents"), dict) else {}
    highlights = (contents or {}).get("highlights")
    if not isinstance(highlights, list):
        highlights = item.get("highlights")
    parts: list[str] = []
    if isinstance(highlights, list):
        for part in highlights:
            if isinstance(part, str) and part.strip():
                parts.append(part.strip())
            elif isinstance(part, dict):
                text = part.get("text") or part.get("snippet") or part.get("content") or ""
                if str(text).strip():
                    parts.append(str(text).strip())
    chunks = item.get("snippets") or []
    if isinstance(chunks, list):
        parts.extend(str(part) for part in chunks if part)
    parts.append(str(item.get("description") or item.get("snippet") or ""))
    return join_preview(parts)


def parse_you_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    data = payload.get("results") if isinstance(payload, dict) else payload
    rows: list[Any] = []
    if isinstance(data, dict):
        rows.extend(data.get("web") or [])
        rows.extend(data.get("news") or [])
    elif isinstance(data, list):
        rows = data
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not url:
            continue
        url = str(url)
        if url in seen:
            continue
        seen.add(url)
        snippet = _you_hit_text(item)
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": snippet,
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_you_contents(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    rows = payload if isinstance(payload, list) else None
    if rows is None and isinstance(payload, dict):
        rows = payload.get("results") or payload.get("data") or []
        if isinstance(rows, dict):
            rows = [rows]
    if not isinstance(rows, list):
        rows = []
    item = {}
    for row in rows:
        if isinstance(row, dict):
            item = row
            if str(row.get("url") or "") == url:
                break
    content = str(item.get("markdown") or item.get("html") or item.get("content") or "")
    if not content:
        raise RuntimeError(f"{url}: contents returned no markdown")
    return {
        "url": str(item.get("url") or url),
        "title": str(item.get("title") or ""),
        "content": content[:max_chars],
    }


def parse_tinyfish_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    rows = (payload or {}).get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        rows = []
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(item.get("snippet") or item.get("description") or ""),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_tinyfish_fetch(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    data = payload if isinstance(payload, dict) else {}
    errors = data.get("errors") or []
    results = data.get("results") or []
    if errors and not results:
        first = errors[0] if isinstance(errors[0], dict) else {}
        detail = first.get("error") or first.get("message") or "fetch failed"
        raise RuntimeError(f"{url}: {detail}")
    item = results[0] if results and isinstance(results[0], dict) else {}
    text = item.get("text")
    if isinstance(text, dict):
        content = json.dumps(text)
    else:
        content = str(text or item.get("content") or item.get("markdown") or "")
    if not content:
        raise RuntimeError(f"{url}: fetch returned no text")
    return {
        "url": str(item.get("final_url") or item.get("url") or url),
        "title": str(item.get("title") or ""),
        "content": content[:max_chars],
    }


def parse_tako_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    data = payload if isinstance(payload, dict) else {}
    rows = data.get("web_results") or data.get("results") or []
    if not isinstance(rows, list):
        rows = []
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("webpage_url")
        if not url:
            continue
        url = str(url)
        if url in seen:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(item.get("snippet") or item.get("summary") or ""),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_perplexity_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """The hits shown from one Perplexity /search reply, one or several queries.

    Merge rule, not yet checked against a live call: the docs say neither whether `max_results` counts per query or
    per request nor how a multi-query reply orders its pages (the schema lists `results` as pages,
    perplexity-api-search-post.md; Perplexity's own handler reads them as one list, perplexity-agent-sdk-openai.md).
    A flat `results` is kept in API order. A `results` of per-query lists is interleaved by rank: every query's first
    page, then every query's second, and so on. Either way repeated URLs are dropped and the first `max_results` shown.
    """
    rows = (payload or {}).get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        rows = []
    groups = rows if rows and all(isinstance(row, list) for row in rows) else [rows]
    ordered = [group[rank] for rank in range(max(len(group) for group in groups)) for group in groups
               if rank < len(group)]
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in ordered:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        hits.append({
            "url": url,
            "title": str(item.get("title") or ""),
            "snippet": str(item.get("snippet") or item.get("content") or ""),
        })
        if len(hits) >= max_results:
            break
    return hits


def parse_keenable_hits(payload: Any, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[dict[str, str]]:
    """results[].url / title / snippet; `description` is "Always an empty string"
    (keenable-api-reference-search.md:251-253)."""
    rows = (payload or {}).get("results") if isinstance(payload, dict) else None
    hits: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in rows if isinstance(rows, list) else []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = str(item["url"])
        if url in seen:
            continue
        seen.add(url)
        hits.append({"url": url, "title": str(item.get("title") or ""), "snippet": str(item.get("snippet") or "")})
        if len(hits) >= max_results:
            break
    return hits


def parse_tavily_extract(
    payload: Any,
    *,
    url: str,
    max_chars: int = DEFAULT_MAX_FETCH_CHARS,
) -> dict[str, str]:
    failed = (payload or {}).get("failed_results") or []
    results = (payload or {}).get("results") or []
    if failed and not results:
        first = failed[0] if isinstance(failed[0], dict) else {}
        detail = first.get("error") or "extract failed"
        raise RuntimeError(f"{url}: {detail}")
    item = results[0] if results and isinstance(results[0], dict) else {}
    content = str(item.get("raw_content") or item.get("content") or "")
    if not content:
        raise RuntimeError(f"{url}: extract returned no content")
    return {
        "url": str(item.get("url") or url),
        "title": str(item.get("title") or ""),
        "content": content[:max_chars],
    }


_SESSIONS: dict[str, requests.Session] = {}
_SESSIONS_LOCK = threading.Lock()
_CONNECT = threading.local()


def connect_ms() -> float:
    """Milliseconds this thread has spent opening connections (DNS, TCP and TLS) so far. A timer subtracts the
    change over the call it times, so no latency includes our connection setup, whichever call opens one."""
    return getattr(_CONNECT, "ms", 0.0)


def _timed(connection_cls: type) -> type:
    class TimedConnection(connection_cls):
        def connect(self) -> None:
            started = time.perf_counter()
            try:
                super().connect()
            finally:
                _CONNECT.ms = connect_ms() + (time.perf_counter() - started) * 1000

    return TimedConnection


class _HTTPPool(HTTPConnectionPool):
    ConnectionCls = _timed(HTTPConnection)


class _HTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _timed(HTTPSConnection)


class _TimedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _HTTPPool, "https": _HTTPSPool}


def session_for(url: str) -> requests.Session:
    """The kept-open session for the URL's host, so calls reuse its connections. It keeps no cookies, so no call
    carries what an earlier reply set (a load balancer's stickiness cookie would pin later calls to one server)."""
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(origin)
        if session is None:
            session = requests.Session()
            session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
            adapter = _TimedAdapter()
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _SESSIONS[origin] = session
    return session


def vendor_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    request = {"method": method, "url": url}
    session = session_for(url)
    connect_before = connect_ms()
    started = time.perf_counter()
    try:
        response = session.request(
            method,
            url,
            headers=headers,
            json=json_body,
            params=params,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        reused = connect_ms() == connect_before
        meta = {
            "endpoint": url,
            "http_status": None,
            "http_ms": int((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before)),
            "request": request,
            # No connection was opened during the call, so it went out on a kept-open one; a connection error there
            # (not a timeout) is that connection dropping under us, which a new connection per call never meets.
            "reused_connection": reused,
            "connection_dropped": reused and isinstance(exc, requests.ConnectionError)
            and not isinstance(exc, requests.Timeout),
        }
        error = RuntimeError(f"{type(exc).__name__}: {exc}")
        setattr(error, "vendor_meta", meta)
        raise error from exc
    opened_ms = connect_ms() - connect_before
    http_ms = int((time.perf_counter() - started) * 1000 - opened_ms)
    decode_error = False
    try:
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            # MCP streamable HTTP (Firecrawl's MCP server): each JSON-RPC message is one `data:` line.
            payload: Any = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        else:
            payload = response.json() if response.content else {}
    except ValueError:
        decode_error = True
        payload = {"raw": response.text or ""}
    meta: dict[str, Any] = {
        "endpoint": url,
        "http_status": response.status_code,
        "http_ms": http_ms,
        "connect_ms": round(opened_ms),
        "request": request,
        "response": {"headers": dict(response.headers)},
    }
    if decode_error and response.ok:
        error = ValueError("vendor returned a non-JSON response")
        setattr(error, "vendor_meta", meta)
        raise error
    if url == EXA_SEARCH_URL and isinstance(payload, dict) and isinstance(payload.get("notices"), list):
        meta["notices"] = payload["notices"]
    if not response.ok:
        meta["error_body"] = str(payload)[:800]
        error = requests.HTTPError(f"{response.status_code} for {url}", response=response)
        setattr(error, "vendor_meta", meta)
        raise error
    return payload, meta


def classify_failure(meta: dict[str, Any], error: str | None) -> str | None:
    """Classify the observed boundary. A failure with no HTTP status is our network when our machine never reached
    the vendor (LOCAL_NETWORK) or when the vendor closed a kept-open connection as we reused it, else the vendor's
    transport: a timeout or a reset."""
    if not error:
        return None
    if not meta.get("request"):
        return "local_error"
    status = meta.get("http_status")
    if status is None:
        if any(mark in error for mark in LOCAL_NETWORK):
            return "local_network"
        if meta.get("connection_dropped"):
            return "local_network"
        return "transport_error"
    if meta.get("served_mode_mismatch"):
        return "served_mode_mismatch"
    if meta.get("upstream_status") in (401, 403):
        return "auth_configuration"
    if meta.get("upstream_status") == 402:
        return "account_billing"
    if 300 <= status < 400:
        return "redirect_not_followed"
    # 402 Payment Required: our account ran out (TinyFish: wallet at zero after the free daily allowance).
    if status == 402:
        return "account_billing"
    if status in (432, 433) and meta.get("endpoint") == TAVILY_SEARCH_URL:
        return "account_billing"
    # TinyFish documents 403 as an upstream Search denial, not a bad API key, and 404 as "Search API is not
    # available" (tinyfish-search-reference.md, Error Codes).
    if status == 403 and meta.get("endpoint", "").rstrip("/") == TINYFISH_SEARCH_URL:
        return "provider_http"
    if status == 404 and meta.get("endpoint", "").rstrip("/") == TINYFISH_SEARCH_URL:
        return "vendor_server"
    # Keenable says to "Branch on `type`": a target_error is the page a URL query names failing (403 target_blocked,
    # 404 page_not_found, 422 target_http_error), an api_error is Keenable's own failure (422 search_failed_upstream)
    # (keenable-errors.md, Error types). The type, not the status, says whose failure it is.
    if meta.get("endpoint") == KEENABLE_SEARCH_URL:
        kind = re.search(r"""['"]type['"]:\s*['"](target_error|api_error)['"]""", str(meta.get("error_body") or ""))
        if kind:
            return "provider_http" if kind.group(1) == "target_error" else "vendor_server"
    # Exa answers a query its content policy refuses with a 403 tagged PROHIBITED_CONTENT or CONTENT_FILTER_ERROR
    # (exa.ai/docs/admin/error-codes, Common error tags): Exa's refusal of the query, not our key.
    if (status == 403 and meta.get("endpoint") == EXA_SEARCH_URL
            and re.search(r"PROHIBITED_CONTENT|CONTENT_FILTER_ERROR", str(meta.get("error_body") or ""))):
        return "provider_http"
    # Firecrawl refuses some sites with a 403 whose body says so ("we do not support this site"); the key that got it
    # serves every other call, so the refusal is Firecrawl's, not our key's.
    if (status == 403 and meta.get("endpoint") == FIRECRAWL_SCRAPE_URL
            and "do not support this site" in str(meta.get("error_body") or "")):
        return "provider_http"
    if status in (401, 403):
        return "auth_configuration"
    if status == 429:
        # Linkup documents 429 for "Rate limit exceeded or insufficient credits": out of credit is our account.
        if meta.get("endpoint") == LINKUP_SEARCH_URL and "credit" in str(meta.get("error_body") or "").lower():
            return "account_billing"
        # Tako: "With error_type BUDGET_EXCEEDED, the API key or its owner has used a spend budget: do not retry
        # automatically" (tako-search-v3-reference.md:93-99).
        if meta.get("endpoint") == TAKO_SEARCH_URL and "BUDGET_EXCEEDED" in str(meta.get("error_body") or ""):
            return "account_billing"
        return "rate_limit"
    # A vendor's own failure to answer, the same rule as the model service's `model_server`: HTTP 5xx, or 408 (Tako:
    # "The request timed out. Retry", tako-search-for-coding-agent.md:248; TinyFish 503: "retry with backoff",
    # tinyfish-search-reference.md Error Codes).
    if status >= 500 or status == 408:
        return "vendor_server"
    if status >= 400:
        return "request_rejected"
    # A 2xx reply our own parser crashed on is ours, asked again like any failure of ours; a reply the parser read
    # and found empty or unusable raises RuntimeError or ValueError on purpose and stays the vendor's.
    if error.startswith(OUR_PARSER_CRASHES):
        return "local_error"
    return "response_processing"


def vendor_call(backend: Any, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
    """vendor_request that leaves this call's meta on backend.last_meta, also when it fails."""
    try:
        payload, meta = vendor_request(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        backend.last_meta = dict(getattr(exc, "vendor_meta", None) or {})
        raise
    backend.last_meta = meta
    return payload, meta


BACKENDS: dict[str, Callable[[], SearchBackend]] = {
    "nimble_lite": NimbleLite,
    "nimble_standard": NimbleStandard,
    "nimble_lite_coding": NimbleLiteCoding,
    "parallel_fast": ParallelFast,
    "parallel_fast_raw": ParallelFastRaw,
    "parallel_fast_tool": ParallelFastTool,
    "parallel_advanced_tool": ParallelAdvancedTool,
    "firecrawl": FirecrawlSearch,
    "firecrawl_domains": FirecrawlDomains,
    "firecrawl_mcp": FirecrawlMcpBackend,
    "exa_auto": ExaSearch,
    "exa_auto_domains": ExaAutoDomains,
    "exa_fast": ExaFast,
    "exa_instant": ExaInstant,
    "exa_lite": ExaLite,
    "linkup_fast": LinkupSearch,
    "linkup_standard": LinkupStandard,
    "tavily_basic": TavilyBasic,
    "tavily_advanced": TavilyAdvanced,
    "brave": BraveSearch,
    "brave_tokens_6100": BraveTokens,
    "serp": SerpSearch,
    "serp_en_us": SerpEnUs,
    "you_highlights": YouHighlights,
    "you_highlights_core": YouHighlightsCore,
    "you_highlights_core_documented": YouHighlightsCoreDocumented,
    "tinyfish": TinyfishSearch,
    "tinyfish_no_purpose": TinyfishNoPurpose,
    "tako": TakoSearch,
    "tako_plain": TakoPlain,
    "tako_snippet_3400": TakoSnippet3400,
    "perplexity_web_tool": PerplexityWebTool,
    "perplexity_fast_tool": PerplexityFastTool,
    "perplexity_web_tool_budget": PerplexityWebToolBudget,
    "perplexity_web_mcp": PerplexityWebMcp,
    "perplexity_web_tool_siteq": PerplexityWebToolSiteq,
    "keenable_pro": KeenableSearch,
    "keenable_realtime": KeenableRealtime,
    "keenable_pro_snippet4000": KeenableProSnippet4000,
}


def get_backend(name: str) -> SearchBackend:
    factory = BACKENDS.get(name)
    if factory is None:
        raise KeyError(f"unknown search backend {name!r}; wired now: {', '.join(sorted(BACKENDS))}")
    return factory()
