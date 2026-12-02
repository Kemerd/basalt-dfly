"""Index a project for the expert index on a running server: python -m serve.index FOLDER [--url URL] [--gen N]
[--max-files N] [--stop]. It starts the server's indexer (POST /v1/project/index) and prints its progress until the
run ends; Ctrl+C or --stop ends the run."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def call(method: str, url: str, body: dict | None, key: str | None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        with e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}


def line(s: dict) -> str:
    eta = f", about {s['eta_s']:.0f} s left" if s.get("eta_s") is not None else ""
    return (f"{s.get('state')}: {s.get('done')}/{s.get('total')} files ({s.get('unchanged')} unchanged, "
            f"{s.get('skipped')} skipped), {s.get('tokens')} tokens read, {s.get('elapsed_s')} s{eta}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m serve.index", description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="the project's root folder")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="the server (default http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default=None, help="the server's API key, when it has one")
    ap.add_argument("--max-files", type=int, default=None, help="read at most this many files")
    ap.add_argument("--gen", type=int, default=0, help="tokens generated after each file's read (default 0)")
    ap.add_argument("--stop", action="store_true", help="stop the run under way instead")
    a = ap.parse_args(argv)
    folder = os.path.abspath(a.folder)
    where = a.url.rstrip("/") + "/v1/project/index"
    query = where + "?path=" + urllib.parse.quote(folder)
    try:
        if a.stop:
            code, body = call("DELETE", query, None, a.api_key)
            print(line(body) if code == 200 else f"error {code}: {body.get('error', {}).get('message', body)}")
            return 0 if code == 200 else 1
        body = {"path": folder, "gen": a.gen, **({"max_files": a.max_files} if a.max_files else {})}
        code, out = call("POST", where, body, a.api_key)
        if code != 202:
            print(f"error {code}: {out.get('error', {}).get('message', out)}")
            return 1
        print(f"indexing {out.get('root')}: {out.get('total')} files", flush=True)
        shown = ""
        while True:
            time.sleep(1.0)
            code, s = call("GET", query, None, a.api_key)
            if code != 200:
                print(f"error {code}: {s.get('error', {}).get('message', s)}")
                return 1
            text = line(s)
            if text != shown:
                print(text, flush=True)
                shown = text
            if s.get("state") != "reading":
                print(f"index: {s.get('files')} files, {s.get('bytes')} bytes", flush=True)
                return 0 if s.get("state") == "done" else 1
    except KeyboardInterrupt:
        call("DELETE", query, None, a.api_key)
        print("stopped", flush=True)
        return 1
    except (urllib.error.URLError, OSError) as e:
        print(f"error: {a.url}: {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
