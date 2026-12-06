---
name: patch-bridge
description: Drive an I Am Patch patcher instance — in a DAW or headless — through the bridge broker and its HTTP API. Use when a task asks to build, edit, inspect, hear or save a patcher graph, to import a sample, wavetable or impulse response, or to find which patcher instances are running on this machine.
---

# Driving I Am Patch

I Am Patch is a modular patcher plugin (CLAP/VST3). Its graph is an API: everything
a person can do to a patch in the window, an agent can do over HTTP. This is how to
find that API and use it without opening the window.

**The API is self-describing.** Do not work from this file alone: ask the instance
(`GET /api`) and read the answer. This file only tells you where things are and
what bites.

## 0. Find a patch

A patch is reached through a **broker**: a small relay the user starts, and every
instance (each plugin window, each headless server) connects **out** to it. So you
never dial a DAW; you dial the broker.

1. **The card.** A running broker leaves `~/.i_am_patch/bridge.json`
   (`--card <path>` puts it elsewhere):

   ```json
   {"address":"127.0.0.1:9400","token":"33e7e3921f6fea8af732596e93079e13…","mode":"online-only","pid":24760}
   ```

   No file → no broker is running (step 0b). Connection refused → the card is stale
   (the broker was killed): start one again, or ask the user for the address.

   The token in it is the broker's **admin** grant: full access, and it cannot be
   revoked. When you only need to read, ask the user for something narrower:

   ```bash
   i_am_broker token list --token <admin>            # admin full / claude read …
   i_am_broker token add claude --token <admin>      # a read grant; the token prints once
   i_am_broker token revoke claude --token <admin>   # take it away again
   i_am_broker pair A1B2-C3D4 --name claude --scope read --save agent.json
   ```

   A broker also prints a one-time **pairing code** at startup (`pair  A1B2-C3D4
   (one use, ten minutes)`). `pair` trades it for a grant and writes a card you can
   read the token from; the code cannot be used twice. A `read` grant may list and
   GET; anything else comes back as `{"error":"this grant is read-only"}` — that is
   a convenience, the real write gates are the broker's `--mode` and the patch's lock.

2. **`list`** — who is connected, and whether you may write:

   ```json
   {"token":"<T>","list":{}}
   → {"patches":[{"id":"7f3a","name":"Lead","locked":false,"online":true,
                  "writable":true,"why":null,
                  "summary":{"nodes":5,"kinds":["input:midi",…]}}],
      "api":"every patch answers GET /api: its routes, its ops and its text grammar",
      "bridge":{"version":1,"list":"…","call":"…","rename":"…"}}
   ```

   The reply also spells out the frames, so a fresh agent need not guess them.
   `writable`/`why` say up front whether a write would be refused and by which gate:
   `locked` (the user locked it in the window) or `offline` (the broker runs
   online-only and that window is closed). **Reads always pass.**

3. **`GET /api` on a patch** — the routes, the ops, the text grammar:

   ```json
   {"token":"<T>","call":{"to":"7f3a","method":"GET","path":"/api"}}
   ```

   Then `GET /catalog` for every node kind: ports (as indices), parameters with
   their ranges, units, choices, and a one-sentence `hint` each.

### 0b. If no broker is running

`i_am_broker` is a separate small program (`cargo install --path i_am_bridge` from
a checkout puts it on PATH). Ask the user to start one, or start one yourself when
you are allowed to run commands:

```bash
i_am_broker serve --port 9400                 # prints its address, token and card path
i_am_broker serve --port 9400 --mode full     # write to windows that are closed too
```

Then have the patch connect: in its window, the **…** drawer → address + token →
**Connect** (`POST /bridge {"connect": …}`, same route an agent could call). Without
a window (a headless instance) start it with `--connect host:port --token T`.

## 1. Talking to the broker

`i_am_broker` is both ends of the protocol. As an agent:

```bash
i_am_broker list --token <T>
i_am_broker token list --token <T>          # grants, with their scopes
i_am_broker token add claude --token <T>    # a read-only grant, printed once
i_am_broker call 7f3a POST /op --body '{"op":"add","kind":"mod:delay","x":0,"y":600}' --token <T>
i_am_broker call 7f3a GET "/render?seconds=2&note=57" --save out.wav --token <T>
i_am_broker rename 7f3a "Lead 2" --token <T>
```

The wire is one JSON object per line; bodies are base64. One request at a time per
instance. If you would rather write the frames yourself, `list`'s `bridge` field has
the exact shapes.

A **headless instance** needs no DAW: `cargo install --path i_am_patch_product`
puts `i_am_patch_serve` on PATH (`cargo run -p i_am_patch_product --` from a
checkout). It prints its URL and takes the same routes, so `GET /api` on that port
equals `GET /api` through the broker:

```bash
i_am_patch_serve 9010                                  # the demo graph, on a port
i_am_patch_serve 9010 --patch mine.patch               # start from a saved one
i_am_patch_serve 9010 --tempo 128                       # a tempo for synced nodes
i_am_patch_serve 9010 --connect 127.0.0.1:9400 --token T --name Lead
```

There is no DAW transport here, so a node that syncs to the tempo (the note
envelope's Sync switch) would otherwise fall back to its own milliseconds. Give
the server one with `--tempo`, or change it later: `POST /transport?tempo=128`
(JSON body `{"tempo":128}` works too), read it with `GET /transport`. `/render`
uses the same number, so what you hear offline matches what the tempo says.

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

`set_points` takes `points` as `[[time, value, bend], …]` and, for a MIDI source, a
`curve`: `"velocity"` writes the velocity map, anything else the note map (the text
format spells the same two as `points` and `velocity_points`). `/api`'s `op_notes`
carries these shapes.

`add` answers with the id it assigned; ports are indices, so read `/catalog`
before connecting. An **audio** input sums every wire into it, and a **table or
oscillator** input is mixed the same way (divided by the count, so a second table
changes the timbre and not the level). A second `connect` there adds a source; the
same wire twice is refused as a duplicate, since it would only be louder. Every
other input -- midi, control -- takes one wire, and there `connect` replaces
whatever fed it.

A refused op answers `{"ok":false,"error":"…"}` and names the problem with the
numbers to fix it: `no node 7: the graph has 0, 1, 2, 3`, `mod:filter (node 3) has
no parameter "cutooff"; it has cutoff, q, gain_db, …`. Read it: an op that could not
be done is a refusal, not a silent success.

## 3. Undo

The history belongs to the API, not to the window: `POST /steps` marks where an undo
would land, `GET /steps` says whether there is one, `POST /undo` and `POST /redo`
move. Mark **before** a change; a mark over an unchanged graph is not a step, so
marking every time is safe. Steps are shared with the user's window — an undo there
takes back your change, and the other way round.

## 4. Importing audio and drawings

Payloads are raw bytes in the POST body, never a parameter value:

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
  input and renders silence, which is not a failure. Save the body instead of
  printing it: `i_am_broker call … --save out.wav`.
- `GET /scopes` — meters, modulated values and the watched origins.
- `GET /patch` — the graph as JSON (`/text` as the line format).
- `GET /state` — `{"revision", "error", "author", "changes"}`. **`revision` only
  moves when the graph is rebuilt**; a parameter you turned is a live edit, so watch
  `changes` instead. `author` is `page` or `agent`.

A non-empty `error` means the graph does not compile: the window shows that sentence
and the audio thread keeps playing the last good graph.

## 6. Saving

`POST /save?name=…` opens the host's save dialog (through the broker it is queued for
the user); `GET /bundle` returns the whole patch as one file (text plus every
payload), `POST /bundle` restores one. `GET /text` / `POST /text` move only the graph —
and that means **`POST /text` forgets every payload the previous graph had**: a
wavetable, a sample or an impulse response is stored per node id, so it would
otherwise be inherited by a node that happens to share the id. Send a bundle when
the tables matter.

`POST /init` puts the graph back to the one the product opens with. It is an ordinary
whole-graph change, so it lands on the shared undo stack first — one Ctrl+Z takes it
back.

## 7. Traps

1. **`/history` is not the undo history.** It is a *history node's* pages. Undo is
   `/steps`, `/undo`, `/redo`.
2. **Payload parameters cannot be written through the map.** A sample, a table, an IR
   and a script go through the routes in §4; `POST /op` with a `param` op for one of
   those returns a refusal and changes nothing.
3. **`POST /text` refuses whole, and says which line.** `{"ok":false,"error":"line 2:
   …"}` means nothing was applied — a port *name* the node does not have is the usual
   reason (`voice:in` outputs `midi`, not `audio`). Check the reply and `GET /patch`
   before concluding the graph is what you wrote: a render of a graph that never
   loaded shows the previous one.
4. **Ports are indices, not names**, and they differ per kind: read `/catalog`.
5. **Ids in `/text` are the ids you get**; `add` answers with the next free one.
6. **There is no server-side layout.** `add` puts a card where you say; put cards on
   a **20 px grid** and leave ~60 px between them, or the graph is unreadable.
7. **A modulation depth is a share of the parameter's whole range** (0.33 sweeps about
   two octaves on a cutoff). `mode=base` moves one way from the value, `mode=center`
   moves both ways around it.
8. **The lock is a refusal, not an error of yours.** `423 {"error":"locked"}` means the
   user locked the patch in the window; `410 {"error":"offline"}` means the broker is
   online-only and that window is closed. Do not retry a refusal, and do not try to
   lift it: only the user can.
9. **The voice group is a scope, not a folder.** `voice:in` and `voice:out` fence a
   group rebuilt on every note: whatever sits inside starts each note fresh (a random
   walk restarts unless its `free` is set), and its audio leaves only through
   `voice:out`. A control that steers a node inside the group *joins* the group — and
   the control wires feeding it come too — while a modulation that crosses the fence
   is refused (`CrossScope`). Moving a node across it silently changes what per-note
   means, so read `voice` in `GET /patch` after a build.
10. **A `map` reads 0..1.** A bipolar source (LFO, random, table) is folded into that
   range at compile time (`(v + 1) / 2`), so a map between it and a parameter never
   sees a negative value; a source already in 0..1 (envelope, MIDI, macro, another
   map) passes through. `GET /api`'s text grammar says the same about the fence.
11. **A rename is a request.** `{"token":T,"rename":{"to":ID,"name":"Lead 2"}}` answers
   `202` and shows a prompt in the window; the name changes only when the user agrees.
   The name is the broker's, not the graph's: read it from `list`, never from `/patch`.

## 8. What the API does not carry

The window's own view: card sizes and which cards are folded, the selection, the
clipboard, zoom and pan, and the tidy layout. They are not part of the patch — no
route reads them; if a layout matters, set the positions yourself.

The machine's page settings are a different thing and do have a route: `/prefs`
(`canvas_drag`, `snap`, `curve_grid`) belongs to this machine, not to the patch, so
two instances on one machine share it and a bundle does not carry it.
