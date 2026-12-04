# Reading ahead while the user types

`POST /v1/ahead/prefill` reads a chat that is still being written into its conversation and generates nothing. A chat
client sends the draft as the user types, so the request that finally sends the message has only its last few tokens
left to read.

- **Body:** exactly a `/v1/chat/completions` body, checked by the same code, with the same API key and the same
  [session header](../running.md#session-affinity). The last message is the one being written: a user's text, no images
  (a 400). Sampling fields are checked and otherwise ignored; nothing is sampled.
- **A Messages API client** posts its `/v1/messages` body to `POST /v1/ahead/messages` instead: the same read, with the
  last message a user's text given as a string. The reply and every rule below are the same.
- **What is read:** the prompt as the real request renders it (tools, system prompt, reasoning effort and all), cut
  where the draft's text ends. The engine holds back the unfinished last word, and the whitespace before it, since the
  finished message may spell it with other tokens.
- **Reply:** `200 {"object": "ahead.prefill", "status": "done", "prompt_tokens": N, "reused_tokens": R, "read_tokens":
  N-R-1, "ms": T}`. `prompt_tokens` counts the draft after the hold, `reused_tokens` what the conversation already
  held, `read_tokens` what this call read, `ms` the engine's read time. The prompt's last token is read by the request
  that follows, as with any prompt.
- **`"skipped"`:** nothing was read. The draft adds nothing readable, or the model is not loaded, asleep, swapping or
  busy with another model's turn, or a request or an image waits for it. A draft never loads, wakes or queues a model.
  With `--parallel` 2 or more a draft runs only while no slot is busy and no request waits, on its session's slot or
  else one no session holds; it never takes another session's.
- **`"cancelled"`:** the read was stopped. The conversation keeps the checkpoints the read took (where its message
  begins, once read that far). A read stopped between decode windows, which some models use for a short read, also
  keeps everything it read; one stopped inside a batched chunk keeps only its checkpoints.

## Who goes first

- **One draft per session.** A newer draft replaces one still waiting. It stops one that is reading only when its text
  does not extend that one's and no request has taken that read over; otherwise it waits for it to finish.
- **Real requests win.** A raw completion (`/v1/completions`, the KoboldCpp generate routes), an image or video
  encode, and a chat, messages or responses request that does not extend its session's reading draft stop every draft
  but a read a request has taken over (below), then take their turn as usual. So do `POST /sleep` and an unload
  (`POST /unload`, `/v1/unload`). A client that hangs up stops its own draft. A read stops inside
  the layer of the prefill chunk it is on, and the expert kernels still queued on the card return as they start: the
  chunk is dropped, and the conversation is as its last checkpoint left it.
  A read that is stopped, or that no reply follows, answers before the expert slots it borrowed are filled again:
  a request that follows at once reads on in them, and an idle engine fills them. A reply starts while its read's
  borrowed slots are still being filled (one card, adaptive tier): until they are, their experts are computed from
  RAM.
- **The request that sends a draft follows it.** A chat, messages or responses request whose prompt extends the draft
  its own session is reading lets that read end, up to 30 s and the chunk then in flight, and then reads only what is
  left, since stopping it would only make the request read the same tokens again. From then on the read is that
  request's: its draft's client hanging up, a newer draft and other requests leave it to end. That session's draft
  still waiting is dropped. With `--parallel` 2 or more the read stops as above.
- **Checkpoints.** A draft checkpoints where its message begins and, once read, where it ends, so a request in between
  that takes the conversation elsewhere costs the next draft nothing. Draft checkpoints are the first to go when the
  cache is full, they never push out the end of a real turn, and a newer draft's replace the older ones. A draft of a
  chat's first message checkpoints the end of the system prompt as any new chat does, kept for the next one.
- **A side request on a draft.** A chat request with `"fork": true` reads on from its conversation and leaves it as
  it found it: it takes no checkpoint, and when it ends or is stopped the engine mounts the state it started from. A
  client that asks the model about a draft (which files will this message need?) sends it, so the next draft and the
  message itself continue the draft's read, also when the cache had no place for the draft's checkpoints. Flash-Next;
  elsewhere the field is ignored and the request moves the conversation on. With batch slots, as Flash-Next serves, a
  fork runs alone in a slot (the one a request of its session would take) when no slot is busy and no request waits. A
  request that starts waiting stops it, and the fork's reply ends there. A fork that finds a slot busy runs beside it
  as any request does, and moves the conversation on.

```sh
curl -s localhost:8080/v1/ahead/prefill -H 'Content-Type: application/json' -H 'x-session-id: chat-42' \
  -d '{"model": "basalt", "messages": [{"role": "user", "content": "How do I count the li"}]}'
```

With the [expert index](expert-index.md) on, a draft that carries the project header (`x-basalt-project`) from a
project the engine is not working on also places that project's experts after its read, in the same turn (with batch
slots, only while no slot is busy and no request waits); the reply then has `"placement"`.

`/props` lists `"ahead_prefill"` in `basalt.capabilities` ([detecting Basalt](sampling.md#detecting-basalt)).
