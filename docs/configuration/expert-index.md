# Expert index

Flash-Next only, off by default. The VRAM tier holds part of the experts; the [adaptive tier](adaptive.md) learns which
ones a conversation routes to, but only as it decodes. The expert index remembers what each project's requests routed
to and moves those experts into VRAM while the engine is idle, before the request that needs them: when a session opens
in a project or a draft comes from one the engine was not working on.

- **Server:** `"expert-index": true` in a Flash-Next model entry (or `--expert-index` on the command line). The engine
  then gets `--expert-index <model cache folder>/expert-index`; a directory instead of `true` names another folder.
  Indexes live under its `projects/` folder, one per project root, so nothing is written into a project.
- **Client:** the header `x-basalt-project: /abs/path/to/project` (or a body field `"project"`) on chat completions,
  messages, responses and [`/v1/ahead/prefill`](ahead-prefill.md) requests, beside the
  [session header](../running.md#session-affinity). A folder inside a project the indexer has read belongs to that
  project; any other folder is a project of its own. The home folder and a file system or drive root are no project.
- **Engine needs:** the adaptive tier on the main card (`adapt-every` and `adapt-swaps` above 0, an expert tier that
  does not hold every expert, no `gpu-mode split`, at most one non-exclusive peer card); for the indexer also the
  prompt cache (`prompt-cache` above 0) and a conversation cache (`conversation-cache-mib` or
  `conversation-cache-disk-mib` above 0).
- **Batch slots** (`parallel`, and Flash-Next serves with them): a request in a project runs alone in a slot when no
  slot is busy and no request waits, and only such a request teaches the index. One that finds a slot busy runs beside
  it, and one running alone that another request arrives for moves into the batch; both report their routing marked
  mixed and teach nothing. Placements and the indexer's reads run only while no slot is busy and no request waits.

Without the key no request carries a routing report and nothing is placed. Greedy output matched the build before this
feature on 3 requests with `adapt-swaps 0`. With the adaptive tier on, that build's greedy output already differed
between two runs of its own, so no such comparison holds there.

## What it does

| When | What is placed |
| --- | --- |
| `POST /v1/project/open` | The project's vector, at once. |
| A draft (`/v1/ahead/prefill`) from a project the engine is not working on | The project's vector, after the draft is read, in the same turn. |
| A request in a project | Nothing; its decode routing is learned once it ends. |

A placement moves each layer's most wanted experts that are not in VRAM yet (two thirds of the VRAM slots a layer has,
rounded up, and at most the 128 a vector keeps), into the slots of resident experts the live conversation is not
routing to. Where a layer has fewer VRAM slots than the 128 a vector keeps, a reply routes to more experts of a layer
than the card holds and every slot holds one routed lately, so there a placement takes the least routed resident
experts whatever their count. It runs between requests in steps of `adapt-swaps` experts; a request, a draft
or another model's turn that arrives meanwhile stops it after the step in flight, and the tier is whole after every
step. The adaptive tier carries on from there.

**The project's vector** is a moving average of the decode routing of its requests (each new one weighs 0.2), once one
request with at least 16 generated rows has ended in it. Before that it is the mean of what reading its files routed to
(the indexer, below). Requests that ran beside batch slots, `keep=0` reads, `fork` requests (a side request's reply is
not the project's work) and requests in no project teach nothing.

**Files.** Each request also teaches the files it names: a path in the last user text or in the arguments of the tool
calls of the last three assistant turns that is a file the index holds, exists under the root, or is a file name only one
indexed file has (a `README.md` in several folders names nothing). A folder's vector is the mean of its files', the
root's (before learning) the mean of all. The lookup places the project's vector only, and per-file entries are kept for
the record. Over 56 files of 7 projects (one decode of one ask per file), the top 32 experts per layer of a file's read
vector held 23% of that file's decode routing and the stock profile's 21%; the mean decode of 7 other files of the same
project held 42%, of 7 files of other projects 30%. Part of that lead is that it is a decode of the same ask, part that
it is the project.

**Measured** (Flash-Next, RTX 5090 at 575 W, a C++ project and a prose project alternating, one request per switch, each
after a two-second draft: 4 prose and 5 code requests, each run twice, greedy, against no placement at the same
position). Placing the project's vector raised prose in every pair: hit rate 0.903 to 0.928, decode 183 to 209 tok/s
(+20 to +37 per request). Code moved from 179 to 187 tok/s on average, but per request from -15 to +23 tok/s (hit rate
-0.004 to +0.019, acceptance 0.734 to 0.751): at this size not told apart from noise. A placement moved about 1250
experts in 200 ms, hidden in the draft's pause. Blending the named file's vectors in matched it on prose (214 tok/s)
and cost code 8 tok/s against no placement. A session-open announce three seconds ahead gave about the same (prose 179
to 211, code 171 to 184 tok/s). The project's vector there was learned from the run's earlier requests, which used the
same ask as the one measured. Placing each request's own recorded routing instead (top 64 a layer, 9 requests) took
prose from 0.908 to 0.933 and code from 0.870 to 0.871: code has little to gain from any placement of this size.

**Size.** Those runs placed 64 a layer. Over 12 files (256-token greedy replies, 3 runs each, against no placement in
the same run), placing a request's own routing took code replies from 182 tok/s to 198 at 32 a layer, 195 at 64, 226
at 128 and 220 at 192 (every VRAM slot), and prose from 153 to 164, 165, 169 and 180. Entries an index can hold, at
128: what other requests in the project routed to, code 171 to 193 tok/s; the same kind of request on the project's
other files, 171 to 193 and, for an edit after an edit, 166 to 195 (prose 152 to 155 and 154 to 163).

**The reply that opens a turn** (`--expert-index-kinds`, an A/B switch, off by default). A placement made while a message
is written serves the first reply of the turn, and that reply routes unlike the one before it. Over 56 turns of 28 agent
sessions in 7 projects, traced request by request, the top 128 experts a layer of the reply before held 46% of an opening
reply's decode routing, the project's vector 77%, the named files' vectors 74% and the reply's own routing 97%. With the
switch on the index learns a vector from the opening replies alone, in each project and over every project (`general/`
beside `projects/`), keeps the last 64 opening replies with what the read of their user message routed to (a draft's
read then writes a route file too), and remembers what the latest `fork` request of a session routed to. A draft, a
session-open announce and the end of a `fork` request then place the sum of the project's opening vector, every
project's, the kept replies weighed by how alike their message's read was to the draft's (cosine over the per-layer
shares; a weight falls by e for every 0.1 below the best), the session's latest `fork` and a quarter of the project's
vector. On the same turns that sum held 82%, and 81% where predictions rode the drafts (the project's vector 75%
there). Telling the opening replies apart adds 4 points, the draft's likeness 1 and the prediction 1; a prediction's
routing by itself held 72%, less than the project's vector. For a reply after a tool call no entry held more than the
project's vector (73% at 128 a layer, 85% at every slot, which the adaptive tier reaches without help), so nothing is
placed for those.
At 192 a wrong entry cost more than at 128. Vectors keep 128 a layer, and a placement asks for two thirds of the VRAM
slots a layer has (`expert_slots` over the layers; 128 where a layer has 192), so the adaptive tier keeps the same share
of a tier that holds fewer experts.

## Endpoints

| Route | Body or query | Reply |
| --- | --- | --- |
| `POST /v1/project/open` | `{"path"}` | `{"object": "project", "root", "indexed_files", "status", ...}` |
| `POST /v1/project/index` | `{"path", "max_files"?, "gen"?}` | `202` with the run's status |
| `GET /v1/project/index` | `?path=` | the run's status, `"state": "idle"` when none ran |
| `DELETE /v1/project/index` | `?path=` | the stopped run's status |

`status` of a placement: `placed` (with `moved`, `kept`, `wanted`, `ms`), `stopped` (a request came first), `kept` (the
engine holds this placement already), `skipped` (the engine is busy, asleep, another model's or not idle) or `no_index`
(nothing learned or read for the project yet). A draft's reply carries the same under `"placement"` when it placed.
`400` for a path that is not an existing directory, the home folder or a file system root, or when the index is off;
`POST /v1/project/index` also without a conversation cache. A run's status has `total` once its files are listed (in
the run's own thread). `GET` only looks: a folder without an index gets none.

## The indexer

```sh
python -m serve.index /abs/path/to/project --url http://127.0.0.1:8080
```

Starts `POST /v1/project/index` on exactly that folder and prints the progress until the run ends; `--stop` (or Ctrl+C)
stops it. It reads every file of the project once, one engine read each, and records what the read routed to. The list
is git's (`git ls-files -co --exclude-standard`) in a work tree, else every file outside dot-folders, `node_modules`,
`__pycache__` and `site-packages`, at most 5000 (`max_files`). It never follows a link or junction, never reads a path
that leads out of the root, `.env*`, `*.pem`, `*.key`, `id_*`, `*secret*`, `*credential*` or anything under `.ssh`,
`.aws`, `.gnupg` or `.git`, files over 8 MiB, binaries or text that is not UTF-8. A file is read as a user message with
its path, cut at 4096 tokens; `gen` tokens (default 0, at most 256) are generated after it and their routing recorded
instead.

A read runs only after a second without a request or draft, and a request stops it at once (the file is read again
later). A read leaves no conversation (`keep=0`) but takes the session: the run's first read parks the conversation
the engine holds in the conversation cache, and that conversation's next turn restores it from there. With batch
slots a read takes a slot no session holds and leaves it empty; when every slot is a session's, it waits. A second run
reads only files whose content changed and drops the entries of files that are gone, now excluded, past `max_files` or
no longer readable. A read costs about what a prompt read of that length does.

## Status and metrics

- `/v1/status` has `expert_index`: the counters below, the root the engine last worked on and the latest placement.
- The request after a placement has `placement` (`root`, `moved`, `ms`, `stopped`, `paths`) in its history entry.
- `/props` lists `"expert_index"` in `basalt.capabilities` when the engine runs with it.
- `/metrics` (Prometheus): `basalt_expert_index_placements_total`, `_moved_total`, `_place_seconds_total`,
  `_stopped_total`, `_learned_total` and the gauge `basalt_expert_index_files`. `hit=` and `tg` in the done lines stay
  the measure of what a placement bought.

## Index files

`<dir>/projects/<first 16 hex of sha256 of the root>/index.bin`, rewritten whole through a temporary file synced to
disk, the one before kept as `index.bin.bak` (read when `index.bin` cannot be): `BXIX`,
uint32 version 1, uint32 length of a JSON head (root, dimensions, each file's hash, size, time, tokens and learned
count, and where its vectors are), the head, then every vector's pair indexes (uint16, or uint32 when layers x
experts is over 65536) and then their weights (float16). A vector holds each layer's 128 largest shares, about 24 KiB
for Flash-Next, so two per file and 5000 files stay under 240 MiB. `meta.json` beside it repeats the root and the
counts. Learning writes at most every 30 s; an indexer run writes when it ends. An index of other dimensions (another
model's) starts again. At most 16 projects stay in memory and 128 on disk; the least recently updated go first.

## Engine primitives

`expert-index DIR` gives the engine two primitives the index is built on. The flag needs the adaptive tier on the main
card as above; otherwise the start is refused. Without it `route=`, `keep=` and `PLACE` are refused.

- **Report.** A request with `route=NAME` writes the experts it routed to `DIR/NAME.route`, the prompt and the decode
  apart. A read (`GEN 0`) reports too.
- **Place.** `PLACE NAME` moves the experts `DIR/NAME.want` asks for into the VRAM tier while the engine is idle, in
  steps that the next request or a `STOP` interrupts.

### Request keys

On `GEN`, `GENT` and their slot forms, between `max_new` and the ids:

| Key | What it does |
| --- | --- |
| `route=NAME` | Write this request's routing to `DIR/NAME.route` before its `DONE` line. `NAME` is 1 to 64 of `A-Z a-z 0-9 _ -`. |
| `keep=0` | The request leaves no conversation: no checkpoints while it reads, and at the end the session holds nothing past where it resumed. The routing counts the adaptive tier keeps go back to what they were, and no adaptive round runs. Refused on a batch admission (`BGEN`); a request alone in a slot (`SGEN`) takes it. |

The prompt part counts every prompt row the request read: the batched read's routing and the verify windows up to the first
generated token, which include the prompt's last rows. The decode part counts every verify-window row after that, rejected drafts
included. A request that resumed from a conversation reports only the rows it read. Flags in the file mark a request that ran
beside batch slots (its counts include theirs), a `keep=0` request and one a `STOP` ended.

### PLACE

`PLACE NAME [top=K] [max=N] [step=N] [hot=V]`, between requests. Once the plan is made, a line opens the steps; the reply ends them:

```
PLACING NAME planned=P
PLACE NAME wanted=W kept=K planned=P moved=M noplace=X steps=S bytes=B ms=T stopped=0|1
```

A `STOP` sent before `PLACING` is dropped, as one sent before a request's `RESUME`; send it again after.

The want is each layer's `top` pairs of highest weight (default 32). `kept` of them were resident already. The missing ones come in
best first, by their share of their layer's weight, at most `max`. Each takes the slot of a resident expert outside the want whose
count of late routing is under `hot` (default 2; `inf` for any count), the least routed first, then the least wanted, then the profile's worst rank. A placement moves
`step` experts at a time (default `adapt-swaps`) with the adaptive rounds' copies, and each step finishes before the next line or
`STOP` is checked, so the tier is always whole. `moved` is what was swapped, `noplace` what waited for a free place in the RAM copy,
`bytes` the bytes copied both ways. The placed experts count as routed twice until the next `keep=1` request: a `keep=0`
read's rounds leave them in place. That request's seed (and a draft read's) decays them like every other count, so from its
first round the experts its own prompt routes compete with them. Until a request starts, a later `PLACE` plans with the counts as they were before, so a newer want takes an
older one's slots, and an expert it sends back to RAM keeps only its own count. `ERR` instead of `PLACE`: a bad name or setting, a missing or malformed want file, a failed copy, or batch
slots decoding.

### File format

`.route` and `.want` share one little-endian layout:

| Field | Type |
| --- | --- |
| magic `BRTE` | 4 bytes |
| version (1), layers, experts, flags, parts | uint32 each |
| per part: rows | uint64 |
| per part: nonzero pairs N | uint32 |
| per part: N times (pair index, count) | uint32, float32 |

A pair's index is `layer * experts + expert`, in ascending order. A `.route` has two parts, the prompt and the decode, and its rows
are each part's routed rows. A `.want` has one part of weights (two are summed). Flags: 1 ran beside batch slots, 2 `keep=0`,
4 stopped. Files are written to a temporary name and renamed, so a reader never sees half a file.

### From the server

`ProcessEngine.generate` passes `route` (a name) and `keep` (`False` sends `keep=0`) from its sampling dictionary.
`ProcessEngine.place(want, cancel, top=None, most=None, step=None, hot=None)` writes the want file, sends `PLACE`, sends `STOP` when
`stop_place()` is called (a request's `preempt_drafts` does, from the request's own thread) or `cancel` is set (again at
`PLACING` if it came first), removes the file and returns the reply's facts as a dictionary.
`ProcessEngine.index_read(prompt, cancel, route, max_new=0)` reads a text with `keep=0 route=NAME` and generates `max_new`
tokens. With batch slots both run only while no slot is busy and no request waits, holding the control lines to their
reply, and return `None` otherwise; `index_read` goes as `SGENT` on a slot no session holds. A request with `route=` or
`fork=1` goes alone in a slot (`SGEN`) when no slot is busy and no request waits, also on a continuous engine, which
runs every other request as an admission. `read_route(path)` and `write_want(path, layers, experts, counts)` in `serve/engine/process.py` read and
write the format. The `INFO` line says `expert_index=1` when the flag is on.

## Later

- **A peer card for the guesses.** A want is a full weighted vector and a placement already orders it by confidence; a
  `peer=` key on `PLACE` would send the ranks past the main card's cut to a peer card's tier through its own copies, the
  main card keeping the confirmed ones.
