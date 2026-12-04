"""POST /v1/ahead/prefill: a chat still being typed is read into the conversation ahead of its request.

The draft's render must be a start of the real request's render; the server sends it as GENT 0 draft=1 and leaves
the unfinished word to the engine; one draft per session, the latest winning; a real request stops a draft at once,
unless it extends the one its session is reading on a solo engine: then that read ends first.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.prompt import PromptText
from serve.frontend import literal_tags
from serve.service import DRAFT_END, Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]


class TagTokenizer(ByteTokenizer):
    """The byte tokenizer with the thinking and call markers as control tokens, as Qwen's tokenizer has them."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class ManyControlsTokenizer(TagTokenizer):
    """A tokenizer with many reserved control tokens, each with a literal mark of its own."""
    SPECIALS = TagTokenizer.SPECIALS + [f"<|unused_{i}|>" for i in range(60)]


def chat(content: str, system: bool = True) -> list[dict]:
    head = [{"role": "system", "content": "be brief"}] if system else []
    return head + [{"role": "user", "content": "list the files"},
                   {"role": "assistant", "content": "done", "reasoning_content": "plan"},
                   {"role": "user", "content": content}]


class DraftRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TagTokenizer()
        cls.svc = Service(MockEngine(cls.tok, "ok", max_context=4096), cls.tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))

    def check_prefix(self, typed: str, rest: str, tools=None, system=True, **kw):
        req = {"messages": chat(typed, system), **kw}
        if tools:
            req["tools"] = tools
        messages, tools_t, kwargs = openai_to_messages(req)
        draft = self.svc.render_draft(messages, tools_t, kwargs)
        full, _, _ = openai_to_messages({**req, "messages": chat(typed + rest, system)})
        text, plain = self.svc.render_text(full, tools_t, self.svc.thinking_kwargs(kwargs))
        real = PromptText(self.tok, text, plain)
        self.assertTrue(real.text.startswith(draft.text), (draft.text, real.text))
        self.assertTrue(draft.text.endswith(typed))
        self.assertEqual(draft.ids(), real.ids()[:len(draft.ids())])     # same tokens: literal text stays text
        return draft

    def test_a_draft_renders_as_the_start_of_its_request(self):
        self.check_prefix("how do I cou", "nt the lines?")

    def test_tools_system_and_effort_keep_the_prefix(self):
        self.check_prefix("run it ag", "ain please", tools=TOOLS, reasoning_effort="low")
        self.check_prefix("no system here ", "and more", system=False, reasoning_effort="high")

    def test_literal_control_text_in_the_draft_stays_text(self):
        draft = self.check_prefix("quote <tool_call> and </think> lit", "erally", tools=TOOLS)
        self.assertTrue(draft.plain)                     # the literal tags are plain spans, cut at the draft's end
        self.assertTrue(all(b <= len(draft.text) for _, b in draft.plain))
        open_id = self.tok.encode("<tool_call>", parse_special=True)[0]
        tail = draft.ids()[-40:]
        self.assertNotIn(open_id, tail)

    def test_the_end_mark_survives_many_control_marks(self):
        self.assertNotIn(DRAFT_END, literal_tags([f"<|unused_{i}|>" for i in range(5000)]).values())
        tok = ManyControlsTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        messages, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "what does </think> do"},
                                                               {"role": "assistant", "content": "it closes"},
                                                               {"role": "user", "content": "hello wor"}]})
        self.assertTrue(svc.render_draft(messages, tools, kw).text.endswith("hello wor"))

    def test_images_and_a_last_message_that_is_not_a_user_text_are_refused(self):
        img = [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        with self.assertRaises(ValueError):
            self.svc.render_draft(*openai_to_messages({"messages": [{"role": "user", "content": img}]}))
        with self.assertRaises(ValueError):
            self.svc.render_draft(*openai_to_messages({"messages": [{"role": "user", "content": "a"},
                                                                    {"role": "assistant", "content": "b"}]}))


class AheadPrefillServer(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the answer", max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def draft(self, content, session="s1"):
        return self.post("/v1/ahead/prefill", {"model": "basalt", "messages": [{"role": "user", "content": content}]},
                         {"x-session-id": session} if session else None)

    def in_background(self, content, session="s1"):
        out = {}
        t = threading.Thread(target=lambda: out.update(zip(("status", "body"), self.draft(content, session))))
        t.start()
        return t, out

    def real(self, content, session="s1"):
        return self.post("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": content}]},
                         {"x-session-id": session} if session else None)

    def real_in_background(self, content, session="s1"):
        out = {}
        t = threading.Thread(target=lambda: out.update(zip(("status", "body"), self.real(content, session))))
        t.start()
        return t, out

    def draft_on_socket(self, content, session=None):
        """A draft whose client can hang up: the open connection it was sent on."""
        body = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": content}]}).encode()
        header = b"x-session-id: " + session.encode() + b"\r\n" if session else b""
        conn = socket.create_connection(self.httpd.server_address[:2])
        conn.sendall(b"POST /v1/ahead/prefill HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                     + header + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        return conn

    def taken_over(self, session="s1"):
        """The bound of the session's reading draft once a request has taken its read over, else None."""
        run = (self.svc.drafts.get(session) or {}).get("run")
        return run["due"] if run is not None and run["due"].at is not None else None

    def wait_taken_over(self, session="s1"):
        end = time.monotonic() + 5
        while self.taken_over(session) is None:
            self.assertTrue(self.engine.reading.is_set(), "the read ended before a request took it over")
            self.assertLess(time.monotonic(), end, "no request took the read over")
            time.sleep(0.005)
        return self.taken_over(session)

    def wait_reads(self, n):
        end = time.monotonic() + 5
        while len(self.engine.reads) < n or not self.engine.reading.is_set():
            self.assertLess(time.monotonic(), end, "the draft never started reading")
            time.sleep(0.005)

    def test_the_server_sends_the_draft_as_typed_and_reports_the_read(self):
        status, body = self.draft("how do I cou")
        self.assertEqual(status, 200)
        messages, _, kw = openai_to_messages({"messages": [{"role": "user", "content": "how do I cou"}]})
        sent = self.svc.render_draft(messages, None, kw).text
        self.assertEqual(self.engine.reads, [sent])
        self.assertTrue(sent.endswith("how do I cou"))   # the unfinished word goes as typed: the engine holds it
        n = len(self.tok.encode(sent, parse_special=True))
        self.assertEqual(body, {"object": "ahead.prefill", "status": "done", "prompt_tokens": n, "reused_tokens": 0,
                                "read_tokens": n - 1, "ms": 1.0})
        self.assertEqual(self.engine.requests, [])        # nothing was generated

    def test_metrics_count_the_drafts_and_the_forks(self):
        self.assertNotIn("typing", self.svc.metrics())   # nothing typing-time has happened, and no index runs
        _, read = self.draft("how do I cou")
        self.engine.read_ahead = None
        self.draft("how do I count")                     # answered skipped: counted, not listed
        self.post("/v1/chat/completions", {"model": "basalt", "fork": True,
                                           "messages": [{"role": "user", "content": "how do I count"}]})
        self.real("how do I count")                      # a request of its own is no fork
        typing = self.svc.metrics()["typing"]
        written = self.svc.history[0]["output_tokens"]
        self.assertEqual({k: v for k, v in typing.items() if k not in ("recent", "index")},
                         {"drafts": 2, "drafts_read": 1, "drafts_cancelled": 0, "draft_tokens": read["read_tokens"],
                          "draft_ms": read["ms"], "forks": 1, "forks_cut": 0, "fork_tokens": written})
        self.assertIsNone(typing["index"])
        self.assertEqual([(r["kind"], r["status"], r["tokens"]) for r in typing["recent"]],
                         [("fork", "done", written), ("draft", "done", read["read_tokens"])])

    def test_a_messages_body_is_read_as_its_request_renders(self):
        body = {"model": "basalt", "max_tokens": 64, "system": "Be brief.",
                "messages": [{"role": "user", "content": "hi"},
                             {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
                             {"role": "user", "content": "how do I cou"}]}
        status, out = self.post("/v1/ahead/messages", body, {"x-claude-code-session-id": "s1"})
        self.assertEqual((status, out["status"]), (200, "done"))
        messages, tools, kw = anthropic_to_messages(body, self.svc.anthropic_think_unasked)
        sent = self.svc.render_draft(messages, tools, kw).text
        self.assertEqual(self.engine.reads, [sent])
        self.assertTrue(sent.endswith("how do I cou") and "Be brief." in sent)
        # a last message in blocks is no draft: the text being typed goes as a string
        body["messages"][-1] = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}
        self.assertEqual(self.post("/v1/ahead/messages", body)[0], 400)

    def test_images_and_bad_bodies_are_a_400(self):
        img = [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        status, body = self.post("/v1/ahead/prefill", {"model": "basalt", "messages": [{"role": "user", "content": img}]})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        status, _ = self.post("/v1/ahead/prefill", {"model": "basalt", "messages": [{"role": "user", "content": "a"}],
                                                    "temperature": -3})
        self.assertEqual(status, 400)                      # the chat route's own checks
        self.assertEqual(self.engine.reads, [])

    def test_unknown_routes_are_unchanged(self):
        status, body = self.post("/v1/ahead/other", {"model": "basalt", "messages": []})
        self.assertEqual((status, body), (404, {"error": {"type": "invalid_request_error", "param": None,
                                                          "code": "unknown_url",
                                                          "message": "Invalid URL (POST /v1/ahead/other)"}}))

    def test_an_engine_without_reads_answers_skipped(self):
        self.engine.read_ahead = None
        status, body = self.draft("hello")
        self.assertEqual((status, body["status"], body["read_tokens"]), (200, "skipped", 0))

    def test_a_read_that_read_nothing_answers_skipped(self):
        self.engine.read_ahead = lambda prompt, cancel, session=None: {
            "generated": 0, "prompt_tokens": 9, "prompt_ms": 0.5, "decode_ms": 0.0, "finish": "stop", "reused": 8,
            "prompt_read": 0}
        status, body = self.draft("hello")
        self.assertEqual((status, body["status"], body["reused_tokens"], body["read_tokens"]), (200, "skipped", 8, 0))

    def test_a_queued_request_or_media_goes_before_a_draft(self):
        self.svc.fifo.acquire()                           # a request runs; another is queued behind it
        with self.svc.status_lock:
            self.svc.status["queued"] += 1
        t, out = self.in_background("hello")
        time.sleep(0.2)
        self.svc.fifo.release()
        t.join(5)
        with self.svc.status_lock:
            self.svc.status["queued"] -= 1
        self.assertEqual(out["body"]["status"], "skipped")
        with self.svc.status_lock:                        # an image waiting for its encode
            self.svc.encodes_waiting += 1
        status, body = self.draft("hello")
        with self.svc.status_lock:
            self.svc.encodes_waiting -= 1
        self.assertEqual(body["status"], "skipped")
        self.assertEqual(self.engine.reads, [])

    def test_an_encode_stops_a_draft_and_takes_the_turn(self):
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th")
        self.wait_reads(1)
        start = time.monotonic()
        with self.svc._media_turn():
            self.assertLess(time.monotonic() - start, 5)
        t.join(5)
        self.assertEqual(out["body"]["status"], "cancelled")
        self.assertEqual(self.svc.encodes_waiting, 0)

    def test_the_latest_draft_wins(self):
        self.engine.read_s = 0.4
        a, ra = self.in_background("Hello there")
        self.wait_reads(1)
        b, rb = self.in_background("Hello there my")       # extends the running one: waits
        time.sleep(0.1)
        c, rc = self.in_background("Hello there my fr")    # replaces the waiting one
        for t in (a, b, c):
            t.join(10)
        self.assertEqual((ra["body"]["status"], rb["body"]["status"], rc["body"]["status"]),
                         ("done", "cancelled", "done"))
        self.assertEqual(len(self.engine.reads), 2)
        self.assertTrue(self.engine.reads[1].endswith("Hello there my fr"))
        d, rd = self.in_background("Goodbye")             # does not extend the one reading: stops it
        self.wait_reads(3)
        e, re_ = self.in_background("Something else")
        d.join(10)
        e.join(10)
        self.assertEqual((rd["body"]["status"], re_["body"]["status"]), ("cancelled", "done"))
        self.assertEqual(self.engine.draft_stops, 1)

    def test_a_real_request_stops_a_draft_at_once_and_runs(self):
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th")
        self.wait_reads(1)
        start = time.monotonic()
        status, body = self.real("Goodbye")                # does not extend the draft
        t.join(10)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(status, 200)
        self.assertIn("the answer", body["choices"][0]["message"]["content"])
        self.assertEqual(out["body"]["status"], "cancelled")
        self.assertEqual(self.engine.draft_stops, 1)
        self.assertTrue(self.engine.requests)             # the request ran, its own passes uncancelled

    def test_a_request_that_extends_its_sessions_reading_draft_lets_it_end_first(self):
        """On a solo engine the read goes on and the request follows it; with --parallel it stops as any other."""
        self.engine.takes_text = True                      # the prompt goes as text, as to an engine that reads drafts
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th")
        self.wait_reads(1)
        r, real = self.real_in_background("Hello there")
        if not self.engine.batch:
            self.wait_taken_over()                         # the request came while the read went on
            time.sleep(0.1)
            self.assertEqual(self.engine.requests, [], "the request ran while the draft it extends was reading")
            self.engine.read_s = 0.0                       # the read ends
        r.join(10)
        t.join(10)
        self.assertEqual(real["status"], 200)
        self.assertTrue(self.engine.requests)
        if self.engine.batch:
            self.assertEqual((out["body"]["status"], self.engine.draft_stops), ("cancelled", 1))
        else:
            self.assertEqual((out["body"]["status"], self.engine.draft_stops), ("done", 0))

    def test_messages_and_responses_requests_follow_the_draft_they_extend_too(self):
        if self.engine.batch:
            self.skipTest("--parallel takes no read over")
        self.engine.takes_text = True
        bodies = {"/v1/messages": {"model": "basalt", "max_tokens": 8,
                                   "messages": [{"role": "user", "content": "Hello there"}]},
                  "/v1/responses": {"model": "basalt", "max_output_tokens": 8, "input": "Hello there"}}
        for i, (path, body) in enumerate(bodies.items()):
            with self.subTest(path=path):
                self.engine.read_s = 10.0
                t, out = self.in_background("Hello th")
                self.wait_reads(i + 1)
                real = {}
                r = threading.Thread(target=lambda: real.update(status=self.post(path, body, {"x-session-id": "s1"})[0]))
                r.start()
                self.wait_taken_over()
                self.engine.read_s = 0.0
                r.join(10)
                t.join(10)
                self.assertEqual((out["body"]["status"], real["status"], self.engine.draft_stops), ("done", 200, 0))

    def test_a_read_a_request_waits_for_is_stopped_past_the_bound(self):
        """The read goes on until the bound, then ends through it, not through stop_draft()."""
        if self.engine.batch:
            self.skipTest("--parallel takes no read over")
        self.engine.takes_text = True
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th")
        self.wait_reads(1)
        start = time.monotonic()
        with mock.patch("serve.service.ADOPT_WAIT_S", 0.3):
            status, _ = self.real("Hello there")
        t.join(10)
        took = time.monotonic() - start
        self.assertGreaterEqual(took, 0.3)
        self.assertLess(took, 5)
        self.assertEqual((status, out["body"]["status"], self.engine.draft_stops), (200, "cancelled", 0))

    def test_a_draft_still_waiting_to_read_is_dropped_not_adopted(self):
        self.engine.takes_text = True
        held = self.svc.draft_turn if self.engine.batch else self.svc.fifo
        held.acquire()                                     # the draft's turn is taken: it waits
        try:
            t, out = self.in_background("Hello th")
            end = time.monotonic() + 5
            while (self.svc.drafts.get("s1") or {}).get("next") is None:
                self.assertLess(time.monotonic(), end, "the draft never waited")
                time.sleep(0.005)
            r, real = self.real_in_background("Hello there")
            t.join(5)
        finally:
            held.release()
        r.join(10)
        self.assertEqual((out["body"]["status"], real["status"]), ("cancelled", 200))
        self.assertEqual(self.engine.reads, [])

    def test_a_request_stops_another_sessions_draft_even_one_it_extends(self):
        self.engine.takes_text = True
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th", session="s2")
        self.wait_reads(1)
        start = time.monotonic()
        status, _ = self.real("Hello there", session="s1")
        t.join(10)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual((status, out["body"]["status"], self.engine.draft_stops), (200, "cancelled", 1))

    def test_raw_completions_stop_a_draft_too(self):
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th", session=None)
        self.wait_reads(1)
        status, _ = self.post("/v1/completions", {"model": "basalt", "prompt": "hi", "max_tokens": 2})
        t.join(10)
        self.assertEqual(status, 200)
        self.assertEqual(out["body"]["status"], "cancelled")

    def test_a_read_a_request_took_over_reads_on_when_its_drafts_client_leaves(self):
        if self.engine.batch:
            self.skipTest("--parallel takes no read over")
        self.engine.takes_text = True
        self.engine.read_s = 10.0
        conn = self.draft_on_socket("Hello th", session="s1")
        self.wait_reads(1)
        r, real = self.real_in_background("Hello there")
        due = self.wait_taken_over()
        conn.close()                                       # as a client that aborts its draft's call on send
        end = time.monotonic() + 5
        while not due.cancel.is_set():
            self.assertTrue(self.engine.reading.is_set(), "the read stopped when its draft's client left")
            self.assertLess(time.monotonic(), end, "the server never saw the draft's client leave")
            time.sleep(0.01)
        time.sleep(0.1)
        self.assertTrue(self.engine.reading.is_set(), "the read stopped when its draft's client left")
        self.engine.read_s = 0.0
        r.join(10)
        self.assertEqual((real["status"], self.engine.draft_stops), (200, 0))
        self.assertTrue(self.engine.requests)

    def test_a_read_a_request_took_over_is_stopped_by_no_other_draft_or_request(self):
        if self.engine.batch:
            self.skipTest("--parallel takes no read over")
        self.engine.takes_text = True
        self.engine.read_s = 10.0
        t, out = self.in_background("Hello th")
        self.wait_reads(1)
        r, real = self.real_in_background("Hello there")
        self.wait_taken_over()
        n, newer = self.in_background("Goodbye")           # a newer draft that does not extend the read
        o, other = self.real_in_background("Goodbye", session="s2")
        end = time.monotonic() + 5
        while (self.svc.drafts.get("s1") or {}).get("next") is None or self.svc.status["queued"] < 2:
            self.assertTrue(self.engine.reading.is_set(), "the read stopped before its end")
            self.assertLess(time.monotonic(), end, "the newer draft or the other request never came")
            time.sleep(0.005)
        time.sleep(0.1)
        self.assertTrue(self.engine.reading.is_set(), "the read stopped before its end")
        self.engine.read_s = 0.0
        for x in (t, r, n, o):
            x.join(10)
        self.assertEqual((out["body"]["status"], real["status"], other["status"], newer["status"]),
                         ("done", 200, 200, 200))
        self.assertEqual(self.engine.draft_stops, 0)

    def test_a_client_that_leaves_stops_its_draft(self):
        self.engine.read_s = 10.0
        conn = self.draft_on_socket("Hello th")
        self.wait_reads(1)
        start = time.monotonic()
        conn.close()                                       # the client leaves while its draft reads
        while self.engine.reading.is_set():
            self.assertLess(time.monotonic() - start, 5, "the draft read on after its client left")
            time.sleep(0.01)


class BatchDrafts(AheadPrefillServer):
    """The same server over an engine running parallel requests (--parallel 2)."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "the answer", max_context=4096, batch=2)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.answer_room = 0
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def test_a_running_batch_request_makes_a_draft_skip(self):
        with self.engine.cv:
            self.engine.busy = 1
        status, body = self.draft("hello")
        with self.engine.cv:
            self.engine.busy = 0
        self.assertEqual((status, body["status"]), (200, "skipped"))
        self.assertEqual(self.engine.reads, [])


class RouterTurns(unittest.TestCase):
    def test_a_draft_never_queues_and_a_queued_swap_stops_the_loaded_models_draft(self):
        from serve.router import Router
        tok = ByteTokenizer()
        a, b = (Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                        model_name=n) for n in ("A", "B"))
        router = Router([a, b])
        self.assertIsNone(router.join_now(a))              # nothing loaded: a draft loads nothing
        router.current = a
        turn = router.join_now(a)
        self.assertIsNotNone(turn)
        a.engine.read_s = 10.0
        out = {}
        messages, _, kw = openai_to_messages({"messages": [{"role": "user", "content": "Hello th"}]})
        t = threading.Thread(target=lambda: out.update(a.ahead_prefill(a.render_draft(messages, None, kw),
                                                                       threading.Event(), None)))
        t.start()
        end = time.monotonic() + 5
        while not a.engine.reading.is_set():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)
        with mock.patch.object(router, "_start_worker"):    # B waits for the swap; the swap itself is not run here
            waiting = router.join(b)
        t.join(5)
        self.assertEqual(out["status"], "cancelled")
        self.assertIsNone(router.join_now(a))              # a turn is queued: a draft does not go ahead of it
        router.leave(waiting)
        router.leave(turn)

    def test_gpu_control_and_an_unload_stop_a_draft_instead_of_answering_busy(self):
        from serve.router import Router
        tok = ByteTokenizer()
        a, b = (Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                        model_name=n) for n in ("A", "B"))
        router = Router([a, b])
        router.current = a
        messages, _, kw = openai_to_messages({"messages": [{"role": "user", "content": "Hello th"}]})
        a.engine.read_s = 10.0

        def draft():
            turn, out = router.join_now(a), {}

            def go():
                try:
                    out.update(a.ahead_prefill(a.render_draft(messages, None, kw), threading.Event(), None))
                finally:
                    router.leave(turn)
            t = threading.Thread(target=go)
            t.start()
            end = time.monotonic() + 5
            while not a.engine.reading.is_set():
                self.assertLess(time.monotonic(), end)
                time.sleep(0.005)
            return t, out

        t, out = draft()
        with mock.patch.object(a, "sleep", return_value="asleep"):
            self.assertEqual(router.sleep_control(), "asleep")
        t.join(5)
        self.assertEqual(out["status"], "cancelled")
        self.assertIsNone(router.join_now(a))              # GPU control is held: no draft
        router.external_sleep = None
        router.current = a
        t, out = draft()
        a.engine.unload = lambda: None                     # an engine that can unload
        with mock.patch.object(a, "unload", return_value="unloaded"):
            self.assertEqual(router.unload(a), "unloaded")
        t.join(5)
        self.assertEqual(out["status"], "cancelled")
        self.assertEqual((router.running, router.drafting), (0, 0))


FAKE = r'''
import sys
def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
mode = sys.argv[2]
say("INFO engine=fake text_prompt=1" + (" batch_slots=2 solo_any_slot=1" if mode.startswith("batch") else ""))
say("READY 4096 stop")
rd = sys.stdin.buffer
log = open(sys.argv[1], "ab", buffering=0)
while True:
    head = rd.readline()
    if not head or head.startswith(b"QUIT"):
        break
    log.write(head)
    f = head.decode().split()
    if f[0] in ("GENT", "SGENT"):
        body = rd.read(int([w for w in f[1:] if "=" not in w][-1]))
        log.write(body + b"|")
        n = len(body)
        if mode.endswith("hold"):
            say("RESUME 5")
            log.write(rd.readline())          # reads until a STOP
            say("DONE 0 %d 2.0 0.0 cancel 0 0 5 0 0 0 0 0.0 7 0 0" % n)
        elif mode == "stop":
            log.write(rd.readline())          # a STOP that came before the request began: lost
            say("RESUME 5")
            log.write(rd.readline())          # the one sent again at RESUME
            say("DONE 0 %d 2.0 0.0 cancel 0 0 5 0 0 0 0 0.0 3 0 0" % n)
        else:
            say("PT %d 0" % n)
            say("RESUME 5")
            say("PP %d %d 1.0 100" % (n - 1, n))
            say("DONE 0 %d 4.5 0.0 stop 0 0 5 0 0 0 0 0.0 %d 0 0" % (n, n - 6))
'''


class ProcessDraft(unittest.TestCase):
    def engine(self, d: str, mode: str, index: bool = False) -> tuple[ProcessEngine, Path]:
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        seen = Path(d) / "seen.bin"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(script), str(seen), mode], **kw)):
            # `index`: the server's side of --expert-index (the fake takes no flags)
            engine = ProcessEngine("basalt", ["--expert-index", str(Path(d) / "idx")] if index else [])
        self.addCleanup(engine.close)
        return engine, seen

    def test_a_draft_goes_as_GENT_0_draft_1_and_its_DONE_is_its_own(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhi <think> the", [(20, 27)])
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "read")
            last = engine.last
            out = engine.read_ahead(prompt, threading.Event(), "s")
            engine.stop_draft()                            # nothing reading: nothing sent
            self.assertIs(engine.last, last)               # a request's figures are not a draft's
            engine.close()
            raw = seen.read_bytes()
        nbytes = len(prompt.text.encode())
        sent = raw[raw.index(b"GENT"):]                    # after the engine's own start lines
        self.assertEqual(sent, f"GENT 0 draft=1 {nbytes} plain=20:27\n".encode() + prompt.text.encode() + b"|")
        self.assertEqual({k: out[k] for k in ("finish", "prompt_tokens", "reused", "prompt_read", "prompt_ms")},
                         {"finish": "stop", "prompt_tokens": nbytes, "reused": 5, "prompt_read": nbytes - 6,
                          "prompt_ms": 4.5})

    def test_a_stop_before_the_read_began_is_sent_again_at_RESUME(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "stop")
            cancel = threading.Event()
            out = {}
            t = threading.Thread(target=lambda: out.update(engine.read_ahead(prompt, cancel, None)))
            t.start()
            end = time.monotonic() + 5
            while not seen.exists() or b"|" not in seen.read_bytes():
                self.assertLess(time.monotonic(), end)
                time.sleep(0.01)
            engine.stop_draft()                            # a real request arrives: STOP at once
            t.join(10)
            engine.close()
            raw = seen.read_bytes()
        self.assertTrue(raw.endswith(b"|STOP\nSTOP\n"), raw)
        self.assertEqual((out["finish"], out["reused"], out["prompt_read"]), ("cancel", 5, 3))

    def test_a_client_that_leaves_stops_the_read(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "hold")
            cancel = threading.Event()
            out = {}
            t = threading.Thread(target=lambda: out.update(engine.read_ahead(prompt, cancel, None)))
            t.start()
            self.wait_sent(seen)
            cancel.set()
            t.join(10)
            engine.close()
            raw = seen.read_bytes()
        self.assertIn(b"|STOP\n", raw)
        self.assertEqual(out["finish"], "cancel")

    def wait_sent(self, seen: Path, n: int = 1) -> None:
        end = time.monotonic() + 5
        while not seen.exists() or seen.read_bytes().count(b"|") < n:
            self.assertLess(time.monotonic(), end, "the draft was never sent")
            time.sleep(0.01)

    def test_batch_a_draft_reads_in_its_sessions_slot_and_records_what_it_holds(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch")
            self.assertEqual(engine.batch, 2)
            with engine.slot_cv:
                engine.slot_owner.update({0: "other", 1: "mine"})
            out = engine.read_ahead(prompt, threading.Event(), "mine")
            self.assertEqual(engine.slot_held[1], out["reused"] + out["prompt_read"])
            self.assertFalse(any(engine.slot_busy))
            engine.close()
            raw = seen.read_bytes()
        n = len(prompt.text.encode())
        self.assertIn(f"SGENT 1 0 draft=1 {n}\n".encode(), raw)

    def test_batch_a_draft_takes_an_unowned_slot_and_never_another_sessions(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch")
            with engine.slot_cv:
                engine.slot_owner.update({0: "a"})
            self.assertIsNotNone(engine.read_ahead(prompt, threading.Event(), "c"))
            self.assertEqual(engine.slot_owner, {0: "a", 1: "c"})
            with engine.slot_cv:
                engine.slot_owner.update({1: "b"})
            held = list(engine.slot_held)
            self.assertIsNone(engine.read_ahead(prompt, threading.Event(), "c"))
            self.assertIsNone(engine.read_ahead(prompt, threading.Event(), None))
            self.assertEqual((engine.slot_owner, engine.slot_held), ({0: "a", 1: "b"}, held))
            engine.close()
            raw = seen.read_bytes()
        self.assertEqual(raw.count(b"SGENT"), 1)

    def test_batch_a_draft_skips_while_a_slot_runs_a_request_waits_or_the_lines_are_held(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch")
            with engine.slot_cv:
                engine.slot_busy[0] = True
            self.assertIsNone(engine.read_ahead(prompt, threading.Event(), "s"))
            with engine.slot_cv:
                engine.slot_busy[0] = False
                engine.waiting = 1
            self.assertIsNone(engine.read_ahead(prompt, threading.Event(), "s"))
            self.assertIsNone(engine._read_ahead(prompt, threading.Event(), 0))   # past the check: still not sent
            with engine.slot_cv:
                engine.waiting = 0
            with engine.ctl:
                self.assertIsNone(engine.read_ahead(prompt, threading.Event(), "s"))
            engine.close()
            raw = seen.read_bytes()
        self.assertNotIn(b"SGENT", raw)

    def test_batch_a_request_that_waits_for_the_lines_stops_the_draft(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch_hold")
            out = {}
            t = threading.Thread(target=lambda: out.update(engine.read_ahead(prompt, threading.Event(), "s")))
            t.start()
            self.wait_sent(seen)
            gave_up, took = threading.Event(), []

            def wait_turn():
                try:
                    for _ in engine._take_control(gave_up, 10):
                        pass
                except StopIteration:
                    pass
                took.append(not gave_up.is_set())
            w = threading.Thread(target=wait_turn)
            w.start()
            w.join(5)
            stopped = not w.is_alive()
            if not stopped:                                # (let the waiter and the draft end)
                gave_up.set()
                engine.stop_draft()
                w.join(5)
            self.assertTrue(stopped, "the request waited for the whole draft")
            self.assertEqual(took, [True])
            engine.ctl.release()
            t.join(5)
            engine.close()
            raw = seen.read_bytes()
        self.assertIn(b"|STOP\n", raw)
        self.assertEqual(out["finish"], "cancel")

    def test_batch_a_draft_reports_its_routing_alone_in_its_slot(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch", index=True)
            self.assertIsNotNone(engine.read_ahead(prompt, threading.Event(), "s", route="d1"))
            engine.close()
            raw = seen.read_bytes()
        self.assertIn(f"SGENT 0 0 draft=1 route=d1 {len(prompt.text.encode())}\n".encode(), raw)

    def test_batch_an_index_read_takes_a_slot_no_session_owns_only_while_idle(self):
        prompt = PromptText(ByteTokenizer(), "<|im_start|>user\nhello")
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, "batch", index=True)
            with engine.slot_cv:
                engine.slot_owner.update({0: "a"})
                engine.slot_held[1] = 7
            self.assertEqual(engine.index_read(prompt, threading.Event(), "x1")["finish"], "stop")
            # keep=0 leaves the slot holding nothing, and no session takes it
            self.assertEqual((engine.slot_owner, engine.slot_held[1], any(engine.slot_busy)), ({0: "a"}, 0, False))
            with engine.slot_cv:
                engine.slot_owner[1] = "b"
            self.assertIsNone(engine.index_read(prompt, threading.Event(), "x2"))    # never a session's slot
            with engine.slot_cv:
                del engine.slot_owner[1]
                engine.slot_busy[0] = True
            self.assertIsNone(engine.index_read(prompt, threading.Event(), "x3"))    # a slot runs a request
            with engine.slot_cv:
                engine.slot_busy[0] = False
                engine.waiting = 1
            self.assertIsNone(engine.index_read(prompt, threading.Event(), "x4"))    # a request waits
            with engine.slot_cv:
                engine.waiting = 0
            engine.close()
            raw = seen.read_bytes()
        self.assertIn(f"SGENT 1 0 keep=0 route=x1 {len(prompt.text.encode())}\n".encode(), raw)
        self.assertEqual(raw.count(b"SGENT"), 1)


if __name__ == "__main__":
    unittest.main()
