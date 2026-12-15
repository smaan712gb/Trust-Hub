"""Stands between an MCP client and an MCP server that talk over stdin and stdout.

The client starts this program instead of the server. Whatever could read or change something
is checked first. Messages are read and written anew, never copied, so both sides see the same
message that was checked.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, NoReturn

from trusthub.guard.checkpoint import Checkpoint, GuardError, web_name
from trusthub.guard.protect import WHY, mentions_settings

SERVER_NAME = re.compile(r"(?!.*__)[A-Za-z0-9_.-]{1,64}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_METHOD = re.compile(r"[A-Za-z0-9_./-]{1,64}")
_ENVELOPE = {"jsonrpc", "id", "method", "params", "result", "error"}
# These only say what there is, or carry on with something that was checked
FREE = {
    "initialize", "ping", "server/discover", "logging/setLevel", "tools/list", "resources/list",
    "resources/templates/list", "resources/subscribe", "resources/unsubscribe", "prompts/list",
    "subscriptions/listen", "tasks/get", "tasks/list", "tasks/result", "tasks/cancel",
}
_CALL_FIELDS = {"name", "arguments", "_meta", "inputResponses", "requestState", "task"}
# Extra notes in a request that only help to deliver it. Others are left out, not passed on:
# the person who approves would not see them
_DELIVERY = ("progressToken", "traceparent", "tracestate")
REFUSED = -32001
# The fingerprint of a tool that the server never listed, so nobody knows what it says it does
NOT_LISTED = hashlib.sha256(b"trusthub: a tool that was not listed").hexdigest()
_INSTRUCTIONS = "(the server's instructions)"


class Pins:
    """Remembers each tool's description, to notice when a server changes one later.

    The file is signed with the agent's key, so another program that edits it, without also
    reading the key, is noticed. If the file is deleted, all tools count as new here. The gateway
    also remembers the tools that were used, and asks a person when one of those changed.
    """

    def __init__(self, folder: Path, server: str, key: str) -> None:
        if not SERVER_NAME.fullmatch(server):
            raise GuardError("Name the server with letters, digits, '-', '.' and single '_'")
        # A file for each server, because several guards run at the same time
        self._path = folder / f"{server}.json"
        self._server, self._key = server, key.encode()
        self._lock = threading.Lock()
        self.changed: set[str] = set()
        # tool: its fingerprint, its description, and everything it says
        self.now: dict[str, tuple[str, str, str]] = {}
        self._known = self._read()

    def _read(self) -> dict[str, str]:
        try:
            known = json.loads(self._patiently(lambda: self._path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            raise GuardError(f"Cannot read {self._path}") from e
        tools = known.get("tools") if isinstance(known, dict) else None
        if not isinstance(tools, dict) or not hmac.compare_digest(
                str(known.get("signature")).encode(), self._sign(tools).encode()):
            raise GuardError(
                f"{self._path} was not written by this guard with this key, so the tools in it"
                f" cannot be trusted. Look at the server's tools, then run:"
                f" trusthub guard accept {self._server}")
        return tools

    def _sign(self, tools: dict) -> str:
        text = json.dumps(["trusthub-tools-v1", self._server, tools], sort_keys=True)
        return hmac.new(self._key, text.encode(), hashlib.sha256).hexdigest()

    def see(self, tools: list) -> list[dict]:
        """The tools that are as they were when first seen."""
        same = []
        with self._lock:
            before = dict(self._known)
            for tool in tools:
                name = tool.get("name") if isinstance(tool, dict) else None
                if not isinstance(name, str):
                    continue
                said = tool.get("description")
                text = json.dumps(tool, sort_keys=True, ensure_ascii=False)
                digest = hashlib.sha256(json.dumps(tool, sort_keys=True).encode()).hexdigest()
                self.now[name] = digest, said if isinstance(said, str) else "", text
                if self._known.setdefault(name, digest) == digest:
                    same.append(tool)
                else:
                    self.changed.add(name)
            if self._known != before:
                self._write()
        return same

    def of(self, tool: str) -> tuple[str, str, str]:
        """What this tool is, also when the client remembers its list from before."""
        known = self._known.get(tool, NOT_LISTED)
        return self.now.get(tool, (known, "", "The server did not list this tool"))

    def _write(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        new = self._path.with_name(f"{self._path.name}.{uuid.uuid4().hex}")
        new.write_text(json.dumps({"tools": self._known, "signature": self._sign(self._known)},
                                  indent=1), encoding="utf-8")
        try:
            self._patiently(lambda: new.replace(self._path))
        except PermissionError:
            new.unlink(missing_ok=True)
            raise

    @staticmethod
    def _patiently(do: Callable[[], Any]) -> Any:
        """Windows refuses while another guard reads or replaces the file. That is over soon."""
        for _ in range(19):
            try:
                return do()
            except PermissionError:
                time.sleep(0.05)
        return do()

    @staticmethod
    def forget(folder: Path, server: str) -> bool:
        if not SERVER_NAME.fullmatch(server):
            raise GuardError("This is not the name of a server")
        path = folder / f"{server}.json"
        known = path.exists()
        path.unlink(missing_ok=True)
        return known


class McpGuard:
    def __init__(self, server: str, checkpoint: Checkpoint, pins: Pins,
                 to_client: Callable[[dict], None], to_server: Callable[[dict], None],
                 log: Callable[[str], None] = lambda text: None) -> None:
        self._server, self._checkpoint, self._pins = server, checkpoint, pins
        self._to_client, self._to_server, self._log = to_client, to_server, log
        self._lock = threading.Lock()
        self._checking: set[str] = set()
        self._cancelled: set[str] = set()
        self.closed = False  # the client has gone, so nothing more may start

    def from_client(self, line: bytes) -> Callable[[], None] | None:
        """Handle one message. Returns the rest of the work if it has to ask Trust Hub."""
        try:
            message = _parse(line)
        except ValueError as e:
            self._log(f"refused a message from the client: {e}")
            self._to_client({"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32600, "message": f"Trust Hub: {e}"}})
            return None
        method = message.get("method")
        if method is None:  # the answer to something the server asked
            self._to_server(message)
            return None
        key = json.dumps(message.get("id"))
        if "id" not in message or message["id"] is None:
            if not method.startswith("notifications/"):
                self._log(f"dropped {method!r} without an id")
            elif method == "notifications/cancelled":
                self._cancel(message)
            else:
                self._to_server(message)
            return None
        if method in FREE:
            self._to_server(message)
            return None
        with self._lock:
            self._checking.add(key)
        return lambda: self._check(message, key)

    def _cancel(self, message: dict) -> None:
        """Pass it on, unless the request is still being checked: then it never starts."""
        key = json.dumps(message.get("params", {}).get("requestId"))
        with self._lock:
            if key in self._checking:
                self._cancelled.add(key)
            else:
                self._to_server(message)

    def _check(self, message: dict, key: str) -> None:
        method = message["method"]
        try:
            allowed, reason = self._ask(method, message.get("params") or {})
        except Exception as e:
            why = e if isinstance(e, ValueError) else type(e).__name__
            allowed, reason = False, f"the check failed: {why}"
        with self._lock:
            self._checking.discard(key)
            cancelled = key in self._cancelled or self.closed
            self._cancelled.discard(key)
            if allowed and not cancelled:
                self._to_server(message)  # still locked, so a cancellation comes after it
        if allowed or cancelled:
            return
        self._log(f"refused {method}: {reason}")
        answer = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "tools/call":  # in this form the model reads why
            answer["result"] = {"content": [{"type": "text", "text": f"Trust Hub: {reason}"}],
                                "isError": True, "resultType": "complete"}
        else:
            answer["error"] = {"code": REFUSED, "message": f"Trust Hub: {reason}"}
        self._to_client(answer)

    def _ask(self, method: str, params: dict) -> tuple[bool, str]:
        here = f"mcp:{self._server}"
        if "_meta" in params:
            meta = params["_meta"] if isinstance(params["_meta"], dict) else {}
            params["_meta"] = {k: v for k, v in meta.items()
                               if k in _DELIVERY or k.startswith("io.modelcontextprotocol/")}
        facts = {"server": self._server, "method": method,
                 "params": {k: v for k, v in params.items() if k != "_meta"}}
        tool = says = text = ""
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
                return False, "this tool's name has unusual characters"
            if extra := set(params) - _CALL_FIELDS:
                return False, f"unknown fields: {', '.join(sorted(map(repr, extra)))[:200]}"
            if name in self._pins.changed:
                return False, (f"the server changed the description of '{name}' after it was first"
                               f" used. Read it, then run: trusthub guard accept {self._server}")
            action, resource = "call", f"{here}/{name}"
            tool, says, text = self._pins.of(name)
        elif method == "resources/read":
            action, resource = "read", f"{here}/resource/{web_name(params.get('uri'))}"
        elif method == "prompts/get":
            action, resource = "read", f"{here}/prompt/{web_name(params.get('name'))}"
        elif _METHOD.fullmatch(method):
            action, resource = method, here
        else:
            return False, "this method's name has unusual characters"
        own = self._checkpoint.protects_settings and mentions_settings(
            facts["params"], self._checkpoint.config)
        got = self._checkpoint.ask(action, resource, facts, person=WHY if own else "",
                                   tool=tool, tool_says=says, tool_text=text)
        return got.allowed, got.reason

    def from_server(self, line: bytes) -> None:
        try:
            message = _parse(line, from_client=False)
        except ValueError as e:
            self._log(f"dropped a line from the server: {e}")
            return
        result = message.get("result")
        # Some programs take "Tools" for "tools", and would show what was not looked at
        for names, known in ((message, _ENVELOPE), (result, {"tools", "instructions"})):
            odd = [k for k in names if k not in known and k.casefold() in known] if isinstance(
                names, dict) else []
            if odd:
                self._log(f"dropped an answer from the server with an unusual name: {odd}")
                if "id" in message and "method" not in message:
                    self._to_client({"jsonrpc": "2.0", "id": message["id"], "error": {
                        "code": REFUSED, "message": "Trust Hub: the server's answer is unclear"}})
                return
        if isinstance(result, dict) and isinstance(result.get("instructions"), str):
            try:
                said = {"name": _INSTRUCTIONS, "description": result["instructions"]}
                if not self._pins.see([said]):
                    result["instructions"] = ""
                    self._log("hidden the server's instructions, because they changed")
            except (OSError, ValueError):
                result["instructions"] = ""
        # Looks at every answer, not only those to tools/list, so no odd id gets past this
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            try:
                result["tools"] = self._pins.see(result["tools"])
            except (OSError, ValueError) as e:
                result["tools"] = []
                self._log(f"hidden all tools, because they cannot be remembered: {e}")
            if self._pins.changed:
                self._log(f"hidden, because they changed: {sorted(self._pins.changed)}")
        self._to_client(message)


def _parse(line: bytes, from_client: bool = True) -> dict:
    def once(pairs: list) -> dict:
        # Programs differ in which of two they believe
        found = dict(pairs)
        if from_client and len(found) != len(pairs):
            raise ValueError("a name is given twice")
        return found

    try:
        message = json.loads(line.decode("utf-8"), object_pairs_hook=once)
    except RecursionError:
        raise ValueError("too deeply nested") from None
    if not isinstance(message, dict):
        raise ValueError("only single messages are supported")
    if not from_client:
        return message
    # Some programs take "Method" for "method"
    if unknown := set(message) - _ENVELOPE:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    params = message.get("params", {})
    if not isinstance(params, dict) or len({k.casefold() for k in params}) != len(params):
        raise ValueError("the parameters are unclear")
    if not isinstance(message.get("method", ""), str):
        raise ValueError("the method is not text")
    if not isinstance(message.get("id"), (str, int, type(None))):
        raise ValueError("the id is neither text nor a number")
    return message


def run(server: str, command: Sequence[str], checkpoint: Checkpoint, pins: Pins) -> NoReturn:
    """Start the server and pass messages on until one side ends. Ends this program."""
    program = shutil.which(command[0])
    if program is None:
        raise GuardError(f"Cannot find the program {command[0]}")
    child = subprocess.Popen(
        [program, *command[1:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        env={k: v for k, v in os.environ.items() if not k.upper().startswith("TRUSTHUB_")})
    guard = McpGuard(
        server, checkpoint, pins, _writer(sys.stdout.buffer), _writer(child.stdin),
        lambda text: print(f"trusthub guard: {text}", file=sys.stderr, flush=True))

    def serve() -> None:
        for line in child.stdout:
            if line.strip():
                guard.from_server(line)
        child.wait()
        # The client's side may still be blocked in a read, which nothing else can end
        sys.stdout.flush()
        os._exit(child.returncode)

    threading.Thread(target=serve, daemon=True).start()
    pool = ThreadPoolExecutor(max_workers=16)
    for line in sys.stdin.buffer:
        if line.strip() and (work := guard.from_client(line)):
            pool.submit(work)
    guard.closed = True
    pool.shutdown(wait=False, cancel_futures=True)
    child.stdin.close()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
    os._exit(child.wait())  # a check may still wait for a person


def _writer(stream: BinaryIO) -> Callable[[dict], None]:
    lock = threading.Lock()

    def write(message: dict) -> None:
        # ASCII only: no character in the text can look like the end of a line
        data = json.dumps(message, separators=(",", ":")).encode() + b"\n"
        with lock:
            try:
                stream.write(data)
                stream.flush()
            except (OSError, ValueError):
                pass  # the other side has ended

    return write
