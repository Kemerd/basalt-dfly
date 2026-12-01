# Expert index

Flash-Next only, off by default. `expert-index DIR` gives the engine two primitives an index of routing vectors can be built on. The
index itself (what is stored, how a vector is looked up) is not part of the engine.

- **Report.** A request with `route=NAME` writes the experts it routed to `DIR/NAME.route`, the prompt and the decode apart. A read
  (`GEN 0`) reports too.
- **Place.** `PLACE NAME` moves the experts `DIR/NAME.want` asks for into the VRAM tier while the engine is idle, in steps that the
  next request or a `STOP` interrupts.

The flag needs the adaptive tier on the main card: `adapt-every` and `adapt-swaps` above 0, an expert tier that does not hold every
expert, no `gpu-mode split`, and at most one peer card that is not `peer-exclusive`. Otherwise the start is refused. Without the flag
`route=`, `keep=` and `PLACE` are refused, and greedy output is the same as without this feature.

## Request keys

On `GEN`, `GENT` and their slot forms, between `max_new` and the ids:

| Key | What it does |
| --- | --- |
| `route=NAME` | Write this request's routing to `DIR/NAME.route` before its `DONE` line. `NAME` is 1 to 64 of `A-Z a-z 0-9 _ -`. |
| `keep=0` | The request leaves no conversation: no checkpoints while it reads, and at the end the session holds nothing past where it resumed. The routing counts the adaptive tier keeps go back to what they were, and no adaptive round runs. Not with `batch`. |

The prompt part counts every prompt row the request read: the batched read's routing and the verify windows up to the first
generated token, which include the prompt's last rows. The decode part counts every verify-window row after that, rejected drafts
included. A request that resumed from a conversation reports only the rows it read. Flags in the file mark a request that ran
beside batch slots (its counts include theirs), a `keep=0` request and one a `STOP` ended.

## PLACE

`PLACE NAME [top=K] [max=N] [step=N]`, between requests. Once the plan is made, a line opens the steps; the reply ends them:

```
PLACING NAME planned=P
PLACE NAME wanted=W kept=K planned=P moved=M noplace=X steps=S bytes=B ms=T stopped=0|1
```

A `STOP` sent before `PLACING` is dropped, as one sent before a request's `RESUME`; send it again after.

The want is each layer's `top` pairs of highest weight (default 32). `kept` of them were resident already. The missing ones come in
best first, by their share of their layer's weight, at most `max`. Each takes the slot of a resident expert outside the want that was
routed less than twice lately, the least routed first, then the least wanted, then the profile's worst rank. A placement moves
`step` experts at a time (default `adapt-swaps`) with the adaptive rounds' copies, and each step finishes before the next line or
`STOP` is checked, so the tier is always whole. `moved` is what was swapped, `noplace` what waited for a free place in the RAM copy,
`bytes` the bytes copied both ways. The placed experts count as routed twice, so the next request's rounds do not evict them before
its prompt routes them. Until a request starts, a later `PLACE` plans with the counts as they were before, so a newer want takes an
older one's slots, and an expert it sends back to RAM keeps only its own count. `ERR` instead of `PLACE`: a bad name or setting, a missing or malformed want file, a failed copy, or batch
slots decoding.

## File format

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

## From the server

`ProcessEngine.generate` passes `route` (a name) and `keep` (`False` sends `keep=0`) from its sampling dictionary.
`ProcessEngine.place(want, cancel, top=None, most=None, step=None)` writes the want file, sends `PLACE`, sends `STOP` when `cancel`
is set (again at `PLACING` if it came first), removes the file and returns the reply's facts as a dictionary. `read_route(path)` and `write_want(path, layers, experts, counts)` in `serve/engine/process.py` read and
write the format. The `INFO` line says `expert_index=1` when the flag is on.
