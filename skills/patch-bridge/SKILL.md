---
name: patch-bridge
description: Drive the I Am Patch patcher — headless or inside a DAW — through its HTTP API and the bridge broker. Use when a task asks to build, edit, inspect, hear or save a patcher graph, to import a sample, wavetable or impulse response, or to find which patcher instances are running.
---

# Driving I Am Patch

Everything a person can do to a patch, an agent can do, through one API. The API
is **self-describing**: do not work from this file alone, ask the instance.

## 0. Find the API

Three steps, in this order. Nothing here needs a document.

1. **The card.** A broker a person started leaves `~/.i_am_patch/bridge.json`
   (`--card` changes the path):

   ```json
   {"address":"127.0.0.1:9400","token":"t","mode":"full","pid":9444}
   ```

   If the file is missing, no broker is running. If connecting is refused, the
   card is stale (the broker was killed) — start one, or ask for its address.

2. **`list`.** One frame, one answer:

   ```json
   {"token":"t","list":{}}
   → {"patches":[{"id":"7f3a","name":"Lead","locked":false,"online":true,
                  "writable":true,"why":null,
                  "summary":{"nodes":5,"kinds":["input:midi",…]}}],
      "api":"every patch answers GET /api: its routes, its ops and its text grammar",
      "bridge":{"version":1,"list":"…","call":"…","rename":"…"}}
   ```

   `writable`/`why` tell you up front whether a write would be refused and by
   which gate (`locked`, `offline`).

3. **`GET /api` on a patch** — the routes, the ops and the text grammar:

   ```json
   {"token":"t","call":{"to":"7f3a","method":"GET","path":"/api"}}
   ```

   Then `GET /catalog` for every node kind: ports (as indices), parameters with
   ranges, units, choices and a one-sentence `hint` each.

## 1. Talking to an instance

**Directly** (a headless server on a port):

```bash
cargo run -p i_am_patch_product --example serve -- [port] [--patch file.patch]
# prints http://127.0.0.1:PORT
curl -s http://127.0.0.1:PORT/api
```

The same binary is also an instance the broker can see:

```bash
cargo run -p i_am_patch_product --example serve -- 8990 \
  --connect 127.0.0.1:9400 --token t --name Lead
```

**Through a broker** (this is how a patch inside a DAW is reached):

```bash
# the broker (prints its address, token and the card file)
cargo run -p i_am_bridge --example broker -- serve --port 9400 --token t --mode full

# the same binary is an agent: list, call, ask for a rename
cargo run -p i_am_bridge --example broker -- list --port 9400 --token t
cargo run -p i_am_bridge --example broker -- call 7f3a POST /op \
  --body '{"op":"add","kind":"mod:delay","x":0,"y":600}' --port 9400 --token t
cargo run -p i_am_bridge --example broker -- rename 7f3a "Lead 2" --port 9400 --token t
```

The window can connect itself too: the **…** drawer has address, token and a
Connect button, which is the same `POST /bridge {"connect": …}` an agent could
send. Either end may start the link.

The wire is one JSON object per line; bodies are base64. The routes are the same
either way — the broker only relays, so `/api` through it equals `/api` on a port.

## 2. Building a patch

Fastest is one `POST /text` with the whole graph. The line format:

```text
node <id> <kind> <x> <y> [<param>=<value> ...]
connect <from>.<out-port> -> <to>.<in-port>
mod <source>.<port> -> <target>.<param> depth=<share of the range> [mode=center]
set <id> <param>=<value> ...
text <id> <free text>
points <id> <time>:<value>[:<bend>];...
velocity_points <id> <time>:<value>[:<bend>];...
# a comment runs to the end of the line
```

A minimal instrument:

```text
node 0 input:midi 0 0
node 1 synth:additive 340 0
node 2 out:audio 700 0
connect 0.midi -> 1.notes
connect 1.audio -> 2.audio
```

For one edit at a time use `POST /op` with `{"op": …}`:

`add` `remove` `replace` `duplicate` `move` `connect` `disconnect` `param`
`modulate` `unmodulate` `mod_depth` `mod_mode` `set_points` `text`

`add` answers with the id it assigned; ports are indices, so read `/catalog`
before connecting. `connect` replaces whatever fed that input.

A refused op answers `{"ok":false,"error":"…"}` and the message names the
problem with the numbers to fix it: `no node 7: the graph has 0, 1, 2, 3`,
`mod:filter (node 3) has no parameter "cutooff"; it has cutoff, q, gain_db, …`.
It is worth reading: an op that changes nothing still says `ok` if you asked it
to connect a port that does not exist — that case is now a refusal too.

## 3. Undo

The history belongs to the API, not to a page: `POST /steps` marks where an undo
would land, `GET /steps` says whether there is one, `POST /undo` and
`POST /redo` move. Mark **before** a change; a mark over an unchanged graph is
not a step, so marking every time is safe. Steps are shared with the user's
window — an undo there takes back your change, and the other way round.

## 4. Importing audio and drawings

Payloads are sent as raw bytes in the POST body, never as a parameter value:

| route | what |
| --- | --- |
| `POST /sample?node=3` | a sampler's sample (wav, flac, mp3, ogg) |
| `POST /waves?node=4&mode=auto` | a wavetable; modes: auto, fixed, pitch, single |
| `POST /ir?node=5` | a convolver's impulse response |
| `POST /click?node=6`, `POST /samples?node=6` | a drummer's click and one-shots |
| `POST /canvas?node=7`, `POST /spectrum?node=7` | drawn pages, as JSON |
| `POST /script?node=8` | a script node's source, as text |
| `POST /filter-table/import?node=9` | measure a file into a filter table |
| `POST /spectral-dynamics?node=10` | threshold and ratio curves |

## 5. Checking your work

You cannot hear, so look:

- `GET /render?seconds=2&note=57` — the graph rendered offline as a **wav**. A
  generator patch plays nothing without a note (57 = A3); an effect patch has no
  input and renders silence, which is not a failure. The broker CLI keeps the
  body instead of printing binary:
  `broker call ID GET "/render?seconds=2&note=57" --save out.wav`.
- `GET /scopes` — meters, modulated values and the watched origins.
- `GET /patch` — the graph as JSON (`/text` as the line format).
- `GET /state` — `{"revision", "error", "author", "changes"}`. **`revision` only
  moves when the graph is rebuilt**; a parameter you turned is a live edit, so
  watch `changes` instead. `author` is `page` or `agent`.

A non-empty `error` in `/state` means the graph does not compile: the page shows
it, and the audio thread is playing the last good graph.

## 6. Saving

`POST /save?name=…` opens the host's save dialog (through the bridge it is queued
for the user); `GET /bundle` returns the whole patch as one file (text plus every
payload), `POST /bundle` restores one. `GET /text` / `POST /text` move only the
graph.

## 7. Traps

1. **`/history` is not the undo history.** It is a *history node's* pages. Undo is
   `/steps`, `/undo`, `/redo`.
2. **`Value::Serialized` parameters cannot be written through the map.** A sample,
   a table, an IR and a script go through the routes in §4; `POST /op` with a
   `param` op for one of those returns `false` and changes nothing.
3. **Ids in `/text` are the ids you get**, and `add` answers with the next free
   one. Read `/patch` after a batch of adds rather than assuming.
4. **Ports are indices, not names**, and they differ per kind: read `/catalog`.
5. **`POST /text` refuses whole, and says which line.** `{"ok":false,"error":"line 2:
   …"}` means nothing was applied — a port *name* the node does not have is the
   usual reason (`voice:in` outputs `midi`, not `audio`). Check the reply and
   `GET /patch` before concluding the graph is what you wrote: a render of a graph
   that never loaded shows the previous one.
6. **There is no server-side layout.** `add` puts a card where you say; put cards
   on a **20 px grid** and leave ~60 px between them, or the graph is unreadable.
7. **A modulation depth is a share of the parameter's whole range** (0.33 sweeps
   about two octaves). `mode=base` moves one way from the value, `mode=center`
   moves both ways around it.
8. **The lock is a refusal, not an error of yours.** `423 {"error":"locked"}`
   means the user locked the patch in the window; `410 {"error":"offline"}` means
   the broker is in `online-only` mode and that window is closed. Reads always
   pass. Do not retry a refusal, and do not try to lift it: only the user can.
9. **A rename is a request.** `{"token":T,"rename":{"to":ID,"name":"Lead 2"}}`
   answers `202` and shows a prompt in the window; the name changes only when the
   user agrees. The name is the bridge's, not the graph's: read it from `list`
   (or `GET /bridge` on the instance), never from `/patch`.

## 8. What the API does not carry

The page's own view: card sizes, the snap switch, the selection, the clipboard,
zoom and pan, and the tidy layout. They are not part of the patch and no route
reads them; if a layout matters, set the positions yourself.
