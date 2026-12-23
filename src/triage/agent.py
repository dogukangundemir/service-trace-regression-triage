"""Tool session, evidence check, fixed rules and the language model agent."""

import json
import re
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from triage.server import McpClient

CALL_BUDGET = 4
REQUESTED = "requested by the system"
NOT_STARTED = "not attempted, time budget used up"
SELECT_PREFIX = '{"tool": "'
ANSWER_PREFIX = '{"verdict": "'
PROMPTS = {name: "\n".join(lines) for name, lines in json.loads(
    Path(__file__).with_name("prompts.json").read_text("utf-8")).items()}


class Answer(BaseModel):
    """The output format shared by the rules and the agent."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["regression", "no_regression", "review"]
    cause: Literal["slow_build", "driver_change", "affected_configuration", "service_timeout",
                   "missing_log_events", "none"]
    cited_log_ids: list[str] = Field(max_length=10)
    confidence: float = Field(ge=0, le=1)
    next_check: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _verdict_matches_cause(self) -> "Answer":
        if self.verdict != "review" and (self.verdict == "regression") == (self.cause == "none"):
            raise ValueError("a regression needs a cause; no_regression needs the cause none")
        return self


class ReviewNeeded(Exception):
    """Raised when a system cannot give a valid answer."""


class ChatModel(Protocol):
    """Continues a conversation; the returned text starts with the given prefix."""

    def generate(self, messages: list[dict], prefix: str, max_new_tokens: int) -> str: ...


class ToolSession:
    """Tool access for one case: fixed case id, fixed call budget and a trace of every call."""

    def __init__(self, client: McpClient, case_id: str) -> None:
        self.case_id = case_id
        self.tools = client.tools
        self._client = client
        self.traces: list[dict] = []
        self.returned_log_ids: set[str] = set()
        self._seen: set[str] = set()

    def call(self, tool: str, arguments: dict | None = None) -> dict:
        """Call one tool; the host sets the case id, whatever the caller asked for."""
        if len(self.traces) >= CALL_BUDGET:
            raise RuntimeError("the call budget is used up")
        started = time.perf_counter()
        arguments = {k: v for k, v in (arguments or {}).items() if k != "case_id"}
        if "case_id" in self.tools.get(tool, {}).get("inputSchema", {}).get("properties", {}):
            arguments["case_id"] = self.case_id
        key = json.dumps([tool, arguments], sort_keys=True)
        if tool not in self.tools:
            result = {"error": f"unknown tool: {tool}"}
        elif key in self._seen:
            result = {"error": "this call was already made; use another tool or finish"}
        else:
            result = self._client.call_tool(tool, arguments)
        self._seen.add(key)
        rows = result.get("rows", [])
        self.returned_log_ids.update(row["log_id"] for row in rows if "log_id" in row)
        self.traces.append({
            "case_id": self.case_id, "tool": tool, "arguments": arguments,
            "seconds": time.perf_counter() - started, "rows": len(rows),
            "bytes": len(json.dumps(result)), "error": result.get("error")})
        return result


def check_evidence(
    answer: Answer, case_id: str, returned: set[str], owners: Mapping[str, str]
) -> str | None:
    """Return why the cited evidence is not acceptable, or None when it is."""
    if answer.verdict == "regression" and not answer.cited_log_ids:
        return "no evidence cited"
    for log_id in answer.cited_log_ids:
        if log_id not in owners:
            return "cited id does not exist"
        if owners[log_id] != case_id:
            return "cited id belongs to another case"
        if log_id not in returned:
            return "cited id was not returned by a tool"
    return None


def decide_case(
    session: ToolSession, decide: Callable[[ToolSession], Answer],
    find_owners: Callable[[Iterable[str]], Mapping[str, str]],
) -> dict:
    """Run one system on one case and send unsupported answers to review."""
    started = time.perf_counter()
    answer = None
    try:
        answer = decide(session)
        reason = REQUESTED if answer.verdict == "review" else check_evidence(
            answer, session.case_id, session.returned_log_ids, find_owners(answer.cited_log_ids))
    except ReviewNeeded as error:
        reason = str(error)
    return {"case_id": session.case_id, "status": "review" if reason else "answered",
            "reason": reason, "answer": answer.model_dump() if answer else None,
            "tool_calls": len(session.traces), "seconds": time.perf_counter() - started}


# These patterns use the wording of the development templates only.
RULE_PATTERNS = {
    "slow_build": r"shader cache|pipeline rebuilt|asset bundle",
    "driver_change": r"\bdriver\b|command queue",
    "affected_configuration": r"thermal|clock reduced|memory budget",
    "service_timeout": r"timeout(?!.*succeeded)",
    "missing_log_events": r"log queue|log writer|events (dropped|lost)",
}


def _cause_from_pattern(session: ToolSession, slow: list[dict]) -> str:
    """Derive the cause from which runs are slow and, for a slow tail, from lost events."""
    if slow[0]["slowdown"] == "typical":
        if len({row["hardware"] for row in slow}) == 1:
            return "affected_configuration"
        only_driver = all(row["changed"] == "build+driver" for row in slow)
        return "driver_change" if only_driver else "slow_build"
    slow_ids = {row["run_id"] for row in slow}
    runs = session.call("list_runs")["rows"]
    after = [run["log_events"] for run in runs if run["run_id"] in slow_ids]
    before = [run["log_events"] for run in runs if run["role"] == "baseline"]
    lost = sum(after) / len(after) < 0.85 * sum(before) / len(before)
    return "missing_log_events" if lost else "service_timeout"


def decide_with_rules(session: ToolSession) -> Answer:
    """Combine the pattern of slow runs with a required matching log line."""
    rows = session.call("compare_runs")["rows"]
    slow = ([row for row in rows if row["slowdown"] == "typical"]
            or [row for row in rows if row["slowdown"] == "tail"])
    if not slow:
        return Answer(verdict="no_regression", cause="none", cited_log_ids=[], confidence=0.9,
                      next_check="No action is needed.")
    cause = _cause_from_pattern(session, slow)
    slow_ids = {row["run_id"] for row in slow}
    lines = session.call("query_logs")["rows"]
    matches = {name: [line for line in lines if line["run_id"] in slow_ids
                      and re.search(pattern, line["message"])]
               for name, pattern in RULE_PATTERNS.items()}
    evidence = matches.pop(cause)
    if not evidence or any(matches.values()):
        return Answer(verdict="review", cause=cause, cited_log_ids=[], confidence=0.3,
                      next_check="Read the logs of the slow runs; the evidence is not clear.")
    similar = session.call("search_incidents", {"query": evidence[0]["message"], "limit": 1})
    return Answer(verdict="regression", cause=cause, confidence=0.8,
                  cited_log_ids=[line["log_id"] for line in evidence[:5]],
                  next_check=similar["rows"][0]["next_check"])


def _render(result: dict) -> str:
    """Return tool rows as short lines without timestamps and intervals."""
    if "error" in result:
        return f"error: {result['error']}"
    return "\n".join(
        " ".join(f"{k}={v}" for k, v in row.items() if k != "ts" and not k.endswith("_ci"))
        for row in result["rows"]) or "no rows"


def first_json_object(text: str) -> dict | None:
    """Return the first JSON object in a text, or None when it is missing or incomplete."""
    try:
        return json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    except (ValueError, RecursionError):
        return None


def decide_with_agent(
    session: ToolSession, model: ChatModel, deadline: float = float("inf")
) -> Answer:
    """Let the language model choose tools, then ask for an answer with one retry."""
    if time.monotonic() > deadline:
        raise ReviewNeeded(NOT_STARTED)
    tools = "\n".join(
        f"- {name}({', '.join(f for f in tool['inputSchema']['properties'] if f != 'case_id')}):"
        f" {tool['description']}" for name, tool in session.tools.items())
    messages = [{"role": "system", "content": PROMPTS["system"].replace("<tools>", tools)},
                {"role": "user", "content": "A new case is ready. Which tool do you call first?"}]

    def ask(prefix: str, max_new_tokens: int) -> dict | None:
        if time.monotonic() > deadline:
            raise ReviewNeeded("time budget used up")
        reply = model.generate(messages, prefix, max_new_tokens)
        messages.append({"role": "assistant", "content": reply})
        return first_json_object(reply)

    for left in reversed(range(CALL_BUDGET)):
        choice = ask(SELECT_PREFIX, 60) or {}
        tool = str(choice.get("tool", ""))
        if tool == "finish":
            break
        arguments = choice.get("arguments")
        text = _render(session.call(tool, arguments if isinstance(arguments, dict) else {}))
        messages.append({"role": "user", "content": f"Result of {tool or 'invalid call'}:\n{text}\n"
                                                    f"Calls left: {left}. Next call?"})
    messages.append({"role": "user", "content": PROMPTS["answer"]})
    for _ in range(2):
        try:
            return Answer.model_validate(ask(ANSWER_PREFIX, 160))
        except ValidationError as error:
            problem = error.errors()[0]
            text = f"Invalid answer, {problem['loc']}: {problem['msg']}.\n{PROMPTS['answer']}"
            messages.append({"role": "user", "content": text})
    raise ReviewNeeded("invalid answer after one retry")


class LocalModel:
    """Greedy decoding on the CPU that reuses the attention cache of the shared prompt start."""

    def __init__(self, folder: Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

        self._torch = torch
        self._new_cache = DynamicCache
        self._tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True)
        self._model = model.to(torch.float32).eval()
        self._cache = DynamicCache()
        self._cached_ids: list[int] = []

    def generate(self, messages: list[dict], prefix: str, max_new_tokens: int) -> str:
        """Continue the conversation until one JSON object is complete."""
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        ids = self._tokenizer(prompt + prefix, add_special_tokens=False)["input_ids"]
        shared = 0
        limit = min(len(ids) - 1, len(self._cached_ids))
        while shared < limit and ids[shared] == self._cached_ids[shared]:
            shared += 1
        text = prefix
        produced: list[int] = []
        with self._torch.inference_mode():
            if shared:
                self._cache.crop(shared - self._cache.get_seq_length())
            else:
                self._cache = self._new_cache()
            self._cached_ids = ids[:shared]
            pending = ids[shared:]
            while len(produced) < max_new_tokens and first_json_object(text) is None:
                logits = self._model(
                    input_ids=self._torch.tensor([pending]), cache=self._cache,
                    use_cache=True, logits_to_keep=1).logits
                self._cached_ids = self._cached_ids + pending
                pending = [int(logits[0, -1].argmax())]
                if pending[0] == self._tokenizer.eos_token_id:
                    break
                produced += pending
                text = prefix + self._tokenizer.decode(produced)
        return text
