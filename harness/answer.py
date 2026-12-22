"""Answer one question with one setup, what each setup sends, each setup's digest, and the offline selftest
(`python -B -m harness.answer data/questions.jsonl`)."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import sys
from pathlib import Path
from unittest import mock

import yaml
from judge import checks as facts
from judge.grade import grade as grade_question

from . import agent
from . import search as vendors

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())
CANNED_PASS_PERCENT = {"no_search": 30, "exa_fast": 75, "parallel_fast": 60}
CANNED_FACTS = {
    "llm_cost_usd": 0.0,
    "vendor_cost_usd": 0.0,
    "llm_ms": 0,
    "search_ms": 0,
    "fetch_ms": 0,
    "input_tokens": 0,
    "cached_input_tokens": 0,
    "cache_write_tokens": 0,
    "output_tokens": 0,
}
PROBE_QUERY = "probe: Workday Get_Workers SOAP operation"
PROBE_URL = "https://example.com/probe"


class _Sent(Exception):
    """Raised where a request would leave this machine."""


def _arms() -> dict[str, tuple[str, str]]:
    """Each arm a run answers with, as (search backend, mode): a setup with a list of modes is one arm per mode."""
    out = {"no_search": ("no_search", "no_search")}
    for path in sorted((HERE.parent / "tools").glob("*.yaml")):
        for name, cfg in (yaml.safe_load(path.read_text()).get("setups") or {}).items():
            modes = cfg["mode"] if isinstance(cfg["mode"], list) else [cfg["mode"]]
            if "search_and_fetch" in modes and "fetch_usd" not in (cfg.get("pricing") or {}):
                raise ValueError(f"tools/{path.name} setups.{name}: a fetch setup needs pricing.fetch_usd")
            out |= {name if len(modes) == 1 else f"{name}+{mode}": (name, mode) for mode in modes}
    return out


ARMS = _arms()


def _mode(arm: str) -> tuple[bool, bool, str]:
    mode = ARMS[arm][1]
    search, fetch = mode != "no_search", mode == "search_and_fetch"
    return search, fetch, facts.SYSTEM if fetch else facts.SYSTEM_SEARCH_ONLY if search else facts.SYSTEM_NO_SEARCH


def _run(text: str, setup: str | None, search: bool, fetch: bool, system: str, client, **fns) -> agent.AgentRun:
    limits = CONFIG["limits"]
    return agent.run_agent(
        text,
        client=client,
        backend_name=setup or "no_search",
        model=CONFIG["model"],
        reasoning_effort=CONFIG["effort"],
        max_turns=limits["max_turns"],
        max_searches=limits["max_searches"],
        max_fetches=limits["max_fetches"] if fetch else 0,
        max_results=limits["results_per_search"],
        system=system,
        allow_search=search,
        allow_fetch=fetch,
        text_format=facts.ANSWER_SCHEMA,
        **fns,
    )


def probe(setup: str) -> dict:
    """The request this arm sends for a fixed query (and a fixed fetch), recorded offline, plus its tool schema, a
    digest of the answer-path code and the versions of the packages that code imports."""
    files = sorted(_imported(HERE / "answer.py"))
    answer_path = {"code": _code_digest(files), "packages": _packages(files)}
    if ARMS[setup][1] == "no_search":
        return {"setup": setup, **answer_path}
    sent: list = []

    def record(method, url, **kwargs):
        sent.append({"method": method, "url": url, "headers": sorted(kwargs.pop("headers", None) or {}), **kwargs})
        raise _Sent

    source = (HERE / "search.py").read_text()
    names = set(re.findall(r'os\.environ\.get\("([A-Z0-9_]+)"', source))
    for args in re.findall(r"_first_env\(([^)]*)\)", source):
        names |= set(re.findall(r'"([A-Z0-9_]+)"', args))
    backend = vendors.get_backend(ARMS[setup][0])
    with (
        mock.patch.object(vendors, "vendor_request", record),
        mock.patch.dict(os.environ, dict.fromkeys(names, "probe")),
    ):
        for call in (
            lambda: backend.search(PROBE_QUERY, max_results=CONFIG["limits"]["results_per_search"]),
            lambda: backend.fetch(PROBE_URL, objective="") if _mode(setup)[1] else None,
        ):
            try:
                call()
            except _Sent:
                pass
            except Exception as exc:  # noqa: BLE001
                sent.append({"raises": f"{type(exc).__name__}: {exc}"})
    return {"tool": agent._search_tool(backend), "sent": json.loads(json.dumps(sent, default=str)), **answer_path}


def warm_up(arm: str) -> str | None:
    """One untimed search with the arm's backend, so its first timed answer goes out on a kept-open connection; what
    went wrong, or None. Sent before a times-only run asks the arm anything."""
    if ARMS[arm][1] == "no_search":
        return None
    load_environment()
    try:
        vendors.get_backend(ARMS[arm][0]).search(PROBE_QUERY, max_results=1)
    except Exception as exc:  # noqa: BLE001 - a failed warm-up only leaves the first call to open the connection
        return f"{type(exc).__name__}: {exc}"
    return None


def digest(arm: str) -> str:
    """What an answer of this arm depends on, as one sha256, as obkit's setup digest was: the request it sends and the
    answer-path code (probe), its mode, the model settings, and what the model is shown (system prompts, answer
    schema and the code that writes the question). Prices and the grader are left out: a price fix or a grader fix
    never makes an answer be asked again (a grader fix regrades with `--grade-only`)."""
    shown = {"prompts": [facts.SYSTEM, facts.SYSTEM_SEARCH_ONLY, facts.SYSTEM_NO_SEARCH], "schema": facts.ANSWER_SCHEMA,
             "question": [inspect.getsource(f) for f in (facts.question, facts.ticket_text, facts.recorded)],
             "vendors": [facts.VENDORS, facts.UKG_HCM_DOCS]}
    parts = {"probe": probe(arm), "mode": ARMS[arm][1],
             "model": {k: CONFIG[k] for k in ("model", "effort", "limits")}, "shown": shown}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _code_digest(files: list[Path]) -> str:
    """sha256 of `files`, each as normalized source (docstrings dropped, `ast.unparse`), so comments, docstrings and
    layout do not count, and every Python version gives the same digest. `search.py` holds every backend, so a change
    there moves every arm."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(HERE).as_posix()}\n{_source(path)}\n".encode())
    return digest.hexdigest()


def _imported(start: Path) -> set[Path]:
    """`start` and the harness modules it imports, directly or through other harness modules."""
    seen: set[Path] = set()
    todo = [start]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        package = path.relative_to(HERE).parent.parts
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = [*package[:len(package) - node.level + 1], *(node.module.split(".") if node.module else [])]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "harness":
                base = node.module.split(".")[1:]
            elif isinstance(node, ast.Import):
                todo += _module_files([[*n.name.split(".")[1:]] for n in node.names if n.name.split(".")[0] == "harness"])
                continue
            else:
                continue
            todo += _module_files([base, *[[*base, alias.name] for alias in node.names]])
    return seen


def _module_files(names: list[list[str]]) -> list[Path]:
    files = []
    for parts in names:
        for path in (HERE.joinpath(*parts, "__init__.py"), HERE.joinpath(*parts[:-1], f"{parts[-1]}.py") if parts else None):
            if path is not None and path.is_file():
                files.append(path.resolve())
    return files


def _source(path: Path) -> str:
    tree = ast.parse(path.read_bytes())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def _packages(files: list[Path]) -> dict[str, str]:
    """The installed version of every third-party package `files` import, so a different version of one is a
    different setup version. Raises when the venv differs from a pin in requirements.txt or an import has no installed
    package, so a stale venv is refused instead of re-versioning arms. The repo's own packages (`judge`) are skipped."""
    _check_pins()
    names = {
        name.split(".")[0]
        for path in files for node in ast.walk(ast.parse(path.read_bytes()))
        for name in ([n.name for n in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
    } - set(sys.stdlib_module_names) - {"harness"}
    names = {n for n in names if not (HERE.parent / n).is_dir() and not (HERE.parent / f"{n}.py").is_file()}
    owners = importlib.metadata.packages_distributions()
    if missing := sorted(n for n in names if not owners.get(n)):
        raise RuntimeError(f"no installed package provides {', '.join(missing)}: run uv pip install -r requirements.txt")
    return {dist: importlib.metadata.version(dist) for name in sorted(names) for dist in owners[name]}


def _check_pins() -> None:
    """Pins with an environment marker (`; sys_platform == ...`) are skipped: they may not apply to this machine."""
    installed = {_canon(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
    pins = re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)\s*$", (HERE.parent / "requirements.txt").read_text(), re.M)
    if wrong := [f"{name} {installed[_canon(name)]} (pinned {pin})" for name, pin in pins
                 if _canon(name) in installed and installed[_canon(name)] != pin]:
        raise RuntimeError(f"installed versions differ from requirements.txt: {', '.join(wrong)}: "
                           "run uv pip install -r requirements.txt")


def _canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _canned(question: dict, setup: str) -> dict:
    """Selftest replies: the accepted call for some questions, a near miss for the rest. No network."""
    roll = int(hashlib.sha256(f"{setup} {question['task_id']}".encode()).hexdigest()[:8], 16) % 100
    if roll >= 97:
        return {
            "answer": "",
            "status": "infra_error",
            "error": "canned model timeout",
            "cost_usd": 0.0,
            "facts": CANNED_FACTS,
        }
    right = question["retrieval_key"]["accepted"][0]
    call = {"method": right["method"], "path": right["address"], "operation": right.get("soap") or "",
            "fields": list(right.get("fields") or [])}
    if roll >= CANNED_PASS_PERCENT.get(setup, 70):
        call["path"] = right["address"].split("?")[0].rstrip("/") + "/settings"
        call["operation"] = "Get_Settings" if call["operation"] else ""
    status = "vendor_empty" if setup != "no_search" and roll % 23 == 0 else "ok"
    return {"answer": json.dumps(call), "status": status, "error": None, "cost_usd": 0.0, "facts": CANNED_FACTS}


def price(setup: str) -> dict:
    for path in (HERE.parent / "tools").glob("*.yaml"):
        setups = yaml.safe_load(path.read_text()).get("setups") or {}
        if setup in setups:
            return setups[setup].get("pricing") or {}
    return {}


def load_environment() -> None:
    path = HERE.parent / ".env"
    if path.is_file():
        from dotenv import load_dotenv

        load_dotenv(path)


def make_llm_client(*, timeout: float, max_retries: int):
    """OpenAI's API, as the 17 and 20 Nov validation runs used; the Azure deployment has no gpt-6-sol."""
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY") or ""
    if not key:
        raise SystemExit("set OPENAI_API_KEY")
    return OpenAI(api_key=key, timeout=timeout, max_retries=max_retries)


def answer(question: dict, setup: str, *, dry: bool) -> dict:
    if dry:
        return _canned(question, setup)
    load_environment()
    search, fetch, system = _mode(setup)
    run = _run(
        facts.question(question),
        ARMS[setup][0],
        search,
        fetch,
        system,
        make_llm_client(timeout=180, max_retries=1),
    )
    sent = [call for call in run.searches if call.request_attempted]
    pricing = price(ARMS[setup][0])
    billed = [call for call in sent
              if not call.error and not call.unbilled and (call.n_hits or pricing.get("bills_empty"))]
    fetched = [call for call in run.fetches if call.request_attempted and not call.error]
    per_mtok = CONFIG["usd_per_mtok"]
    vendor_cost = _vendor_cost(billed, pricing.get("list_usd")) + _vendor_cost(fetched, pricing.get("fetch_usd"))
    cached = run.llm_cached_prompt_tokens
    write_30m, write_12h = run.llm_cache_write_30m_tokens, run.llm_cache_write_12h_tokens
    plain = run.llm_prompt_tokens - cached - write_30m - write_12h
    llm_cost = (plain * per_mtok["input"] + cached * per_mtok["cached_input"]
                + write_30m * per_mtok["cache_write_30m"] + write_12h * per_mtok["cache_write_12h"]
                + run.llm_completion_tokens * per_mtok["output"]) / 1e6
    cost_facts = {
        "llm_cost_usd": round(llm_cost, 6),
        "vendor_cost_usd": round(vendor_cost, 6),
        "llm_ms": run.llm_ms,
        "search_ms": sum(call.latency_ms for call in run.searches),
        "fetch_ms": sum(call.latency_ms for call in run.fetches),
        "input_tokens": run.llm_prompt_tokens,
        "cached_input_tokens": cached,
        "cache_write_tokens": write_30m + write_12h,
        "output_tokens": run.llm_completion_tokens,
    }
    # run.error is set by a model failure or cut-off reply, or by a search failure the harness leaves unscored (search.py
    # UNSCORED_FAILURES: ours, or an outage at the vendor); the runner asks such an answer again. The agent stops at the
    # call that set it, and when that call failed for the vendor's own outage (VENDOR_FAULTS), the runner scores the
    # answer's last attempt as the vendor's miss.
    fault = bool(run.error) and any(
        call.error == run.error and call.failure_class in vendors.VENDOR_FAULTS for call in [*run.searches, *run.fetches])
    error = run.error
    if run.error:
        status = "infra_error"
    elif sent and all(call.failure_class == "request_rejected" for call in sent):
        # A rejected request may be ours; exhausting retries does not make it a vendor outage.
        status, error = "infra_error", sent[-1].error
    elif sent and all(call.error for call in sent):
        status = "vendor_error"
    elif sent and all(not call.error and call.n_hits == 0 for call in sent):
        status = "vendor_empty"
    else:
        status = "ok"
    return {
        "answer": run.answer,
        "status": status,
        "error": error,
        "cost_usd": round(llm_cost + vendor_cost, 6),
        "facts": cost_facts,
        # each call and model turn on its own, so a times-only run can report time per search call and per turn, not
        # only per question; a call whose request never went out has no vendor time
        "calls": {
            "search": [{"ms": c.latency_ms, "ok": not c.error, "queries": c.n_queries, "query": c.query}
                       for c in run.searches if c.request_attempted],
            "fetch": [{"ms": c.latency_ms, "ok": not c.error} for c in run.fetches if c.request_attempted],
            "turn_ms": [t.latency_ms for t in run.llm_turns],
        },
        **({"vendor_fault": True} if fault else {}),
        # every message, tool call and tool result the model was sent and returned, in order; the encrypted reasoning
        # only the model's API can read is left out
        "trace": json.loads(json.dumps([{k: v for k, v in item.items() if k != "encrypted_content"}
                                        if isinstance(item, dict) else item for item in run.transcript], default=str)),
    }


def _vendor_cost(calls: list, list_usd) -> float:
    """Each call at what its reply said it cost (`cost_usd`, the MCP lane's credits), else at the setup's list price."""
    return sum(float(list_usd or 0) if call.cost_usd is None else call.cost_usd for call in calls)


def _sent_call(request: dict) -> dict:
    """A request the stand-in recorded, written as an agent's answer."""
    query = "&".join(f"{name}={value}" for name, value in (request.get("query") or {}).items())
    return {"method": request["method"].upper(), "path": request["path"] + (f"?{query}" if query else ""),
            "operation": request.get("soap") or "",
            "fields": (request.get("body_keys") or []) + (request.get("body_values") or [])}


def selftest(path: Path) -> int:
    """Offline: every question's reference fix sends a request the answer grader accepts, its starter one the grader
    refuses (unless the row names a known issue), every planted answer of judge/cases.jsonl on these questions gets its
    expected verdict, and every setup's backend builds."""
    rows = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    failed = 0
    for row in rows:
        accepted = row["retrieval_key"]["accepted"]
        for which, passes in (("gold", True), ("starter", row.get("known_issue") is not None)):
            sent = facts.recorded(row, which)["requests"]
            if not sent or facts.grade(accepted, _sent_call(sent[0])) != passes:
                failed += 1
                print(f"FAIL {row['task_id']} {which}: {'accepted' if not passes else 'refused'} or sent nothing")
    by_id = {row["task_id"]: row for row in rows}
    cases = [json.loads(line) for line in (HERE.parent / "judge" / "cases.jsonl").read_text().split("\n") if line.strip()]
    cases = [c for c in cases if c["question"] in by_id]
    wrong = [c for c in cases if grade_question(by_id[c["question"]], c["answer"]) != c["expected"]]
    for case in wrong:
        print(f"FAIL judge case {case['question']}: expected {case['expected']}: {case['answer']}")
    backends = sorted({backend for backend, _ in ARMS.values() if backend != "no_search"})
    for backend in backends:
        vendors.get_backend(backend)
    print(f"questions {len(rows)}: reference fixes and starters graded as expected, {failed} failed")
    print(f"judge cases {len(cases)}: {len(wrong)} graded against their expected verdict")
    print(f"setups {len(ARMS)}: {len(backends)} search backends build")
    return 1 if failed or wrong else 0


if __name__ == "__main__":
    raise SystemExit(selftest(Path(sys.argv[1])))
