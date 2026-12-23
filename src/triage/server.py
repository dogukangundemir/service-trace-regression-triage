"""Read-only MCP server over stdio and a matching client.

Implements the tools part of the Model Context Protocol, revision 2025-06-18: JSON-RPC 2.0,
one message per line, with initialize, ping, tools/list and tools/call.
"""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, TextIO

from jsonschema import Draft202012Validator

from triage import __version__, store
from triage.retrieval import IncidentIndex, load_embedder
from triage.stats import classify_shift, compare_samples

PROTOCOL_VERSION = "2025-06-18"
TOOLS = json.loads(Path(__file__).with_name("tools.json").read_text("utf-8"))


class McpError(Exception):
    """A JSON-RPC error: code and message."""


def compare_case(connection: sqlite3.Connection, case_id: str) -> list[dict]:
    """Compare every candidate run of a case with the baseline run on the same hardware."""
    runs, rows = store.list_runs(connection, case_id), []
    baselines = {run["hardware"]: run for run in runs if run["role"] == "baseline"}
    for run in (run for run in runs if run["role"] == "candidate"):
        base = baselines[run["hardware"]]
        changes = compare_samples(store.frame_times(connection, base["run_id"]),
                                  store.frame_times(connection, run["run_id"]))
        row = {"run_id": run["run_id"], "hardware": run["hardware"],
               "changed": "build" if run["driver"] == base["driver"] else "build+driver",
               "slowdown": classify_shift(changes)}
        for level, change in changes.items():
            row[f"p{level}_change_pct"] = round(100 * change.estimate, 1)
            row[f"p{level}_ci"] = [round(100 * change.low, 1), round(100 * change.high, 1)]
        rows.append(row)
    return rows


class TriageServer:
    """Answers protocol messages from a read-only database and the incident index."""

    def __init__(self, connection: sqlite3.Connection, index: IncidentIndex) -> None:
        self._schemas = {tool["name"]: Draft202012Validator(tool["inputSchema"]) for tool in TOOLS}
        self._functions = {
            "list_runs": lambda **a: store.list_runs(connection, **a),
            "compare_runs": lambda **a: compare_case(connection, **a),
            "query_logs": lambda **a: store.query_logs(connection, **a),
            "search_incidents": index.search}

    def handle(self, message: Any) -> dict | None:
        """Return the response to one message, or None for a notification."""
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            return _error(None, -32600, "invalid request")
        if "id" not in message:
            return None
        try:
            result = self._dispatch(message["method"], message.get("params") or {})
        except McpError as error:
            return _error(message["id"], *error.args)
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    def _dispatch(self, method: str, params: dict) -> dict:
        if method == "ping":
            return {}
        if method == "initialize":
            info = {"name": "service-trace-regression-triage", "version": __version__}
            return {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                    "serverInfo": info}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method != "tools/call":
            raise McpError(-32601, f"unknown method: {method}")
        if not isinstance(params, dict) or params.get("name") not in list(self._functions):
            raise McpError(-32602, "unknown tool")
        name, arguments = params["name"], params.get("arguments") or {}
        problems = [error.message for error in self._schemas[name].iter_errors(arguments)]
        if problems:
            text = f"invalid arguments: {'; '.join(problems)}"
            return {"content": [{"type": "text", "text": text}], "isError": True}
        content = {"rows": self._functions[name](**arguments)}
        return {"content": [{"type": "text", "text": json.dumps(content)}],
                "structuredContent": content, "isError": False}


def _error(message_id: Any, code: int, text: str) -> dict:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": text}}


def serve(server: TriageServer, source: TextIO, sink: TextIO) -> None:
    """Answer messages line by line until the input is closed."""
    for line in filter(str.strip, source):
        try:
            response = server.handle(json.loads(line))
        except json.JSONDecodeError:
            response = _error(None, -32700, "the message is not valid JSON")
        except Exception as error:
            response = _error(json.loads(line).get("id"), -32603, f"internal error: {error!r}")
        if response is not None:
            print(json.dumps(response), file=sink, flush=True)


def server_command(database: Path, embedder: str) -> list[str]:
    """Return the command that starts the server as a separate process."""
    return [sys.executable, "-m", "triage.server", str(database), embedder]


class McpClient:
    """Starts a server process, performs the handshake and calls tools."""

    def __init__(self, command: list[str]) -> None:
        paths = [str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         text=True, encoding="utf-8", env=environment)
        self._last_id = 0
        client = {"name": "triage-study", "version": __version__}
        reply = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": client})
        if reply["protocolVersion"] != PROTOCOL_VERSION:
            raise McpError(-32602, "the server uses an unsupported protocol version")
        self._send({"method": "notifications/initialized"})
        self.tools = {tool["name"]: tool for tool in self.request("tools/list", {})["tools"]}

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *_: object) -> None:
        self._process.communicate(timeout=20)

    def _send(self, message: dict) -> None:
        print(json.dumps({"jsonrpc": "2.0", **message}), file=self._process.stdin, flush=True)

    def request(self, method: str, params: dict) -> dict:
        """Send one request and return its result."""
        self._last_id += 1
        self._send({"id": self._last_id, "method": method, "params": params})
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("the MCP server stopped; see its messages above")
        response = json.loads(line)
        if "error" in response:
            raise McpError(response["error"]["code"], response["error"]["message"])
        return response["result"]

    def call_tool(self, name: str, arguments: dict) -> dict:
        """Return the rows of a tool, or the error text of a rejected call."""
        try:
            result = self.request("tools/call", {"name": name, "arguments": arguments})
        except McpError as error:
            return {"error": str(error.args[1])}
        text = result["content"][0]["text"]
        return {"error": text} if result["isError"] else result["structuredContent"]


def main() -> None:
    """Serve the database of the first argument with the embedder of the second argument."""
    database, embedder = sys.argv[1:]
    protocol_output, sys.stdout = sys.stdout, sys.stderr
    connection = store.connect_read_only(Path(database))
    index = IncidentIndex(store.incidents(connection), load_embedder(embedder))
    serve(TriageServer(connection, index), sys.stdin, protocol_output)


if __name__ == "__main__":
    main()
