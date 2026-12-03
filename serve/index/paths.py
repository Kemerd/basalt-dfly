"""The paths in play: the files and folders of a project that a request's messages name.

They come from the last user text (or the draft being typed) and the arguments of the tool calls of the last few
assistant turns, newest first, in any of the three APIs' message shapes. A word names a path when it is a path the
index knows (or one that exists under the project root), a folder of such paths, or a file name that only one indexed
file has; a common name such as README.md in several folders names nothing.
"""
from __future__ import annotations

import json
import os
import re

from serve.index.store import norm_key

WORD = re.compile(r"[\w.\-/\\:~]+")
LINE_SUFFIX = re.compile(r"(:\d+)+$")      # file.cpp:12 or file.cpp:12:3
MAX_PATHS = 8                              # paths in play a request carries
TOOL_TURNS = 3                             # assistant turns whose tool calls count
MAX_WORDS = 4000                           # words read from all the texts of a request
MAX_DISK_LOOKS = 64                        # words the index does not hold that are looked up on disk


def strings(value, out: list[str]) -> None:
    """Every string inside a JSON value (a string that is itself JSON is read too: tool call arguments)."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "{[":
            try:
                strings(json.loads(text), out)
                return
            except ValueError:
                pass
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            strings(v, out)
    elif isinstance(value, list):
        for v in value:
            strings(v, out)


def _user_text(message) -> str | None:
    """A user message's own text (not the tool results an Anthropic user turn carries)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text") for b in content
                 if isinstance(b, dict) and b.get("type") in ("text", "input_text") and isinstance(b.get("text"), str)]
        return "\n".join(parts) if parts else None
    return None


def _calls(message) -> list:
    """The arguments of the tool calls in one assistant message or Responses item."""
    out = []
    if message.get("type") in ("function_call", "custom_tool_call"):
        out.append(message.get("arguments", message.get("input")))
    for call in message.get("tool_calls") or []:
        if isinstance(call, dict):
            out.append((call.get("function") or {}).get("arguments"))
    content = message.get("content")
    if isinstance(content, list):
        out += [b.get("input") for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
    return out


def last_user_text(req) -> str | None:
    """The text of a chat request's last user message that has one (in a draft's body, the message being written);
    None when there is none."""
    if not isinstance(req, dict):
        return None
    items = req.get("messages")
    if items is None:
        items = req.get("input")
    if isinstance(items, str):
        return items or None
    if not isinstance(items, list):
        return None
    for m in reversed(items):
        if isinstance(m, dict) and m.get("role") == "user":
            text = _user_text(m)
            if text:
                return text
    return None


def texts_in_play(req: dict) -> list[str]:
    """The texts of a chat request (chat completions, messages or responses body) that may name paths, newest
    first: the last user text, then the tool calls of the last TOOL_TURNS assistant turns."""
    if not isinstance(req, dict):
        return []
    items = req.get("messages")
    if items is None:
        items = req.get("input")
    if isinstance(items, str):
        return [items]
    if not isinstance(items, list):
        return []
    out: list[str] = []
    user_seen, turns, in_turn = False, 0, False
    for m in reversed(items):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user" and not user_seen:
            text = _user_text(m)
            if text:
                out.append(text)
                user_seen = True
        # an assistant message, or a run of Responses tool call items (no role) beside it, is one turn
        if role == "assistant" or m.get("type") in ("function_call", "custom_tool_call"):
            if not in_turn:
                turns += 1
                if turns > TOOL_TURNS:
                    break
            in_turn = True
            strings(_calls(m), out)
        else:
            in_turn = False
    return out


def _relative(word: str, root_key: str) -> str | None:
    """A word as a path relative to the root (forward slashes), or None when it is absolute outside the root or, once
    its trailing punctuation and line numbers are gone, a plain word: no slash and no dot in its last part."""
    w = LINE_SUFFIX.sub("", word.rstrip(".:,;")).rstrip(".:,;").replace("\\", "/")
    if not w or ("/" not in w and "." not in w):
        return None
    if w.startswith("/") or re.match(r"^[A-Za-z]:/", w):
        key = norm_key(w)
        if not key.startswith(root_key + "/"):
            return None
        w = w[len(root_key) + 1:]
    while w.startswith("./"):
        w = w[2:]
    return w.rstrip("/") or None


def paths_in_play(texts: list[str], names: dict, root: str, limit: int = MAX_PATHS) -> list[tuple[str, str]]:
    """The project paths `texts` name, newest first, at most `limit`: ("file" | "dir", path relative to the root).
    `names` is ProjectIndex.names(); a path the index does not hold counts when it exists under `root`."""
    root_key = norm_key(os.path.abspath(root)).rstrip("/")
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    words = looks = 0
    for text in texts:
        for m in WORD.finditer(text):
            words += 1
            if words > MAX_WORDS or len(out) >= limit:
                break
            rel = _relative(m.group(0), root_key)
            if rel is None:
                continue
            key = norm_key(rel)
            if key in seen:
                continue
            found = None
            if key in names["files"]:
                found = ("file", names["files"][key])
            elif key in names["dirs"]:
                found = ("dir", names["dirs"][key])
            elif "/" not in key and len(names["base"].get(key, ())) == 1:
                found = ("file", names["base"][key][0])
            elif ".." not in key.split("/") and looks < MAX_DISK_LOOKS:
                looks += 1
                full = os.path.join(root, rel)
                if os.path.isfile(full):
                    found = ("file", rel)
                elif "/" in key and os.path.isdir(full):
                    found = ("dir", rel)
            if found is not None and norm_key(found[1]) not in seen:
                seen.add(norm_key(found[1]))
                out.append(found)
            seen.add(key)
        if len(out) >= limit or words > MAX_WORDS:
            break
    return out
