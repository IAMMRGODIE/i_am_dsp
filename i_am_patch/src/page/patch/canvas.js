// Part seven: the canvas, its sizes, the drawing, undo and the queue that orders the writes.
  const kindOf = (id) => catalog.find((kind) => kind.id === id);

  /// The depth a fresh modulation starts with, in the parameter's normalized
  /// range. A logarithmic parameter gets about one octave; a linear one gets
  /// half its travel, which is the unit the card's ring already works in.
  function defaultDepth(kind, key) {
    const meta = (kind.param_meta || []).find((item) => item.name === key);

    if (!meta) return 0.5;

    if (meta.log && meta.min > 0 && meta.max > meta.min) {
      const span = Math.log(meta.max / meta.min);

      if (span > 0.0001) return Math.min(0.5, Math.LN2 / span);
    }

    return 0.5;
  }
  const nodeOf = (id) => patch.nodes.find((node) => node.id === id);
  const scaleOf = (id) => scales[id] ?? { x: 1, y: 1 };

  function el(name, attrs = {}) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  }

  function toWorld(event) {
    const rect = svg.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left - view.x) / view.zoom,
      y: (event.clientY - rect.top - view.y) / view.zoom,
    };
  }

  // A product card is wider and taller than the plain ones: the filter's six
  // controls need the room its own faceplate gives them.
  function faceOf(node) {
    const kind = kindOf(node.kind);
    return kind && kind.face ? kind.face : null;
  }

  // The kinds with no product face get a size that fits what they draw: a note
  // and a header for the host ports, a hero and its knobs for a source, knobs
  // and nothing else for the small utilities.
  const COMPACT_SIZES = {
    "input:midi": [260, 150],
    "input:audio": [260, 150],
    "input:sidechain": [260, 150],
    "out:audio": [260, 150],
    "voice:in": [260, 190],
    "voice:out": [260, 150],
    // Two knobs and nothing else: the default card leaves half of it empty.
    macro: [260, 175],
    // The source cards are wide like the rack's: a full-width hero and the
    // knobs in a row under it.
    lfo: [640, 340],
    envelope: [640, 340],
    random: [640, 340],
    table: [640, 340],
    pitch: [600, 320],
    midi: [600, 320],
    // A curve and nothing else: there are no knobs to stack under the hero,
    // so it takes the height the others give their controls.
    map: [600, 260],
    // The constructor cards draw one waveform and a knob or two: a tall card
    // leaves the hero's lower half empty.
    "table:shape": [280, 200],
    "table:canvas": [280, 200],
    "warp:bend": [280, 200],
    "warp:mirror": [280, 200],
    "warp:sync": [280, 200],
    "warp:quantize": [280, 200],
    "warp:remap": [280, 200],
    "osc:am": [280, 230],
    "osc:rm": [280, 230],
    "osc:pm": [280, 230],
    "osc:fm": [280, 230],
    "synth:additive": [300, 210],
    mixer: [280, 190],
    "split:ms": [280, 170],
    "split:lr": [280, 170],
    "split:bands": [300, 210],
    "mix:ms": [280, 170],
    "mix:lr": [280, 170],
    "mix:bands": [340, 190],
    delay: [280, 210],
  };

  function baseSize(node) {
    const face = faceOf(node);

    if (face) return face;

    return COMPACT_SIZES[node.kind] || [BASE_W, BASE_H];
  }

  function baseWidth(node) {
    return baseSize(node)[0];
  }

  function baseHeight(node) {
    return baseSize(node)[1];
  }

  /// The card library's header height: a folded card is that strip and nothing else.
  const FOLDED_HEAD = 28;

  function size(node) {
    const scale = scaleOf(node.id);
    const w = Math.round(baseWidth(node) * scale.x * 1000) / 1000;

    // A folded card is its title strip: as tall as the header is once the width
    // scale applies, so the words stay the size the width gives them instead of
    // collapsing with a height that is no longer there.
    if (folded[node.id]) {
      const h = Math.round(FOLDED_HEAD * (w / baseWidth(node)) * 1000) / 1000;

      return { w, h, sx: scale.x, sy: h / baseHeight(node) };
    }

    return {
      // A scale is a ratio, so a size that was put on a line comes back a hair
      // off it -- 380.00000000000006 -- and a tidy that rounds the step up adds
      // a whole cell for that hair. Rounding the drawn size keeps the arithmetic
      // honest and is a thousandth of a pixel.
      w,
      h: Math.round(baseHeight(node) * scale.y * 1000) / 1000,
      sx: scale.x,
      sy: scale.y,
    };
  }

  // The server stores a point as \`[time, value, bend]\`; the page edits objects.
  function readPatch(patch) {
    for (const node of patch.nodes) {
      node.points = (node.points || []).map((point) => (
        Array.isArray(point)
          ? { time: point[0], value: point[1], bend: point[2] || 0 }
          : point
      ));
      node.velocity_points = (node.velocity_points || []).map((point) => (
        Array.isArray(point)
          ? { time: point[0], value: point[1], bend: point[2] || 0 }
          : point
      ));
    }

    return patch;
  }

  async function load() {
    catalog = await (await fetch("/catalog")).json();
    patch = readPatch(await (await fetch("/patch")).json());
    restoreSizes(patch.nodes);
    refreshWaves(true);
    draw();

    // The default graph is wider than a window: a first look at part of it says
    // the rest is missing. Framed once, at no more than its own size.
    fitView(1);
  }

  // A control inside a card owns the focus while it is being used; the poll
  // must not rebuild the page under it, or the select closes and the knob
  // stops mid-drag.
  let interacting = false;
  let editingPoints = false;

  function busy() {
    if (drag || interacting || editingPoints) return true;
    const active = document.activeElement;
    return !!(active && active.closest && active.closest(".card-host"));
  }

  // Undo is the server's: taking a step back changes the patch, and everything
  // that changes the patch has to be reachable without the page, or an agent
  // could not put back what it did. What stays here is where a step *begins*:
  // consecutive moves of one control coalesce below, so one drag is one step.
  let lastRecord = { key: "", at: 0 };
  let serverError = "";
  let opError = "";
  // Whether the bar is saying where something went rather than what failed.
  let statusNote = false;

  function mutationKey(body) {
    if (body.op === "param") return "param:" + body.id + ":" + body.key;
    if (body.op === "mod_depth") return "depth:" + body.index;
    // The gesture used to send every slot of the knob and the op sends the one slot
    // it changes, so the key takes either: a number here was calling join and
    // throwing, which killed the op before it reached the server.
    if (body.op === "mod_mode") {
      return "mode:" + (Array.isArray(body.index) ? body.index.join(",") : body.index);
    }
    if (body.op === "move") return "move:" + body.id;
    // A note typed in one sitting is one undo step, not one per pause.
    if (body.op === "text") return "text:" + body.id;
    return "";
  }

  // What the user has already dismissed. A compile error is reported on every
  // poll, so closing the bar has to remember the sentence: clearing the text
  // alone would bring it back a quarter of a second later.
  let dismissed = "";

  function paintStatus() {
    const bar = document.getElementById("status");
    const text = serverError || opError;
    const shown = !!text && text !== dismissed;

    bar.querySelector(".status-text").textContent = shown ? text : "";
    // A refusal and a note share the bar; only one of them is red.
    bar.classList.toggle("note", statusNote && !serverError);
    bar.hidden = !shown;
  }

  /// Puts the bar away until something else goes wrong.
  function dismissStatus() {
    dismissed = serverError || opError;
    paintStatus();
  }

  function showStatus(text, note) {
    opError = text || "";
    statusNote = !!text && !!note;

    // A new sentence is worth reading, even if one was waved away before it.
    if (text) dismissed = "";

    paintStatus();
  }

  /// The two buttons follow the server's stack: it is the only one there is.
  function paintHistory(state) {
    document.getElementById("undo").disabled = !state.can_undo;
    document.getElementById("redo").disabled = !state.can_redo;
  }

  async function updateHistory() {
    paintHistory(await (await fetch("/steps", { cache: "no-store" })).json());
  }

  /// Marks where an undo would land. The server records the text it holds, so a
  /// mark that follows another with nothing in between is not a step.
  async function snapshot(body) {
    const key = mutationKey(body);
    const now = Date.now();

    if (key && key === lastRecord.key && now - lastRecord.at < 600) {
      lastRecord.at = now;
      return;
    }

    lastRecord = { key: key, at: now };
    paintHistory(await (await fetch("/steps", { method: "POST" })).json());
  }

  /// Reads the graph back after the server moved it, and redraws.
  async function syncPatch() {
    patch = readPatch(await (await fetch("/patch")).json());
    draw();
  }

  async function undo() {
    paintHistory(await (await fetch("/undo", { method: "POST" })).json());
    await syncPatch();
  }

  async function redo() {
    paintHistory(await (await fetch("/redo", { method: "POST" })).json());
    await syncPatch();
  }

  /// Copies the selected nodes, the edges between them and the modulations
  /// inside the selection.
  function copySelection() {
    copyNodes([...selection]);
  }

  /// Copies the given nodes, with the wires and links between them.
  function copyNodes(ids) {
    if (!ids.length) return;

    const index = new Map(ids.map((id, position) => [id, position]));

    clipboard = {
      nodes: ids.map((id) => {
        const node = nodeOf(id);

        return {
          kind: node.kind,
          x: node.x,
          y: node.y,
          params: Object.entries(node.params || {}),
          points: (node.points || []).map((point) => [point.time, point.value, point.bend || 0]),
          velocity_points: (node.velocity_points || []).map((point) => [point.time, point.value, point.bend || 0]),
          // A note travels with its node: a copied note pasted without its text is
          // an empty card, which is not what was copied.
          text: node.text || "",
        };
      }),
      edges: patch.edges
        .filter((edge) => index.has(edge.from[0]) && index.has(edge.to[0]))
        .map((edge) => ({
          from: index.get(edge.from[0]),
          fromPort: edge.from[1],
          to: index.get(edge.to[0]),
          toPort: edge.to[1],
        })),
      mods: patch.mods
        .filter((mod) => index.has(mod.from[0]) && index.has(mod.to[0]))
        .map((mod) => ({
          from: index.get(mod.from[0]),
          fromPort: mod.from[1],
          to: index.get(mod.to[0]),
          param: mod.to[1],
          depth: mod.depth,
          mode: mod.mode,
        })),
    };
  }

  /// Pastes the clipboard a little off the original, as one undo step.
  async function pasteClipboard() {
    if (!clipboard || !clipboard.nodes.length) return;

    await snapshot({ op: "paste" });
    suspendSnapshot += 1;

    const ids = [];

    try {
      for (const item of clipboard.nodes) {
        const added = await op(
          { op: "add", kind: item.kind, x: item.x + GRID, y: item.y + GRID },
          false,
        );
        const id = added && added.id;

        ids.push(id);

        if (id === undefined) continue;

        for (const [key, value] of item.params) {
          await op({ op: "param", id, key, value }, false);
        }

        if (item.points.length) {
          await op({ op: "set_points", id, points: item.points, curve: "note" }, false);
        }

        if (item.velocity_points && item.velocity_points.length) {
          await op({ op: "set_points", id, points: item.velocity_points, curve: "velocity" }, false);
        }

        if (item.text) {
          await op({ op: "text", id, text: item.text }, false);
        }
      }

      for (const edge of clipboard.edges) {
        if (ids[edge.from] === undefined || ids[edge.to] === undefined) continue;

        await op(
          { op: "connect", from: [ids[edge.from], edge.fromPort], to: [ids[edge.to], edge.toPort] },
          false,
        );
      }

      for (const mod of clipboard.mods) {
        if (ids[mod.from] === undefined || ids[mod.to] === undefined) continue;

        await op(
          { op: "modulate", from: [ids[mod.from], mod.fromPort], to: [ids[mod.to], mod.param], depth: mod.depth },
          false,
        );
      }
    } finally {
      suspendSnapshot -= 1;
    }

    patch = readPatch(await (await fetch("/patch")).json());

    // A centered modulation is a mode on the link; the op adds the link first.
    for (const mod of clipboard.mods) {
      if (mod.mode !== "center") continue;
      if (ids[mod.from] === undefined || ids[mod.to] === undefined) continue;

      const index = patch.mods.findIndex((link) =>
        link.from[0] === ids[mod.from] && link.to[0] === ids[mod.to] && link.to[1] === mod.param);

      if (index >= 0) await op({ op: "mod_mode", index, mode: "center" }, false);
    }

    selection.clear();

    for (const id of ids) {
      if (id !== undefined) selection.add(id);
    }

    draw();
  }

  /// Duplicates the selection a little off the original, as one undo step.
  ///
  /// It is what Copy then Paste would make, kept inside the page so the clipboard the
  /// user filled stays where it was. Copying the whole selection is what keeps a
  /// duplicated voice group whole: its wires and the modulations inside it come along,
  /// which the node menu's Duplicate (one node, its parameters) cannot do.
  async function duplicateSelection() {
    const ids = [...selection];

    if (!ids.length) return;

    const kept = clipboard;

    copyNodes(ids);

    try {
      await pasteClipboard();
    } finally {
      clipboard = kept;
    }
  }

  // The page's writes go out one at a time, in the order the hand made them.
  //
  // A drag posts many of them, and each one first reads the patch for the undo
  // step: left to race, a slower earlier request can land after a later one and
  // put the graph back where the drag started, while the card still shows the
  // new value.
  let writeChain = Promise.resolve();

  function queued(task) {
    writeChain = writeChain.then(task, task);

    return writeChain;
  }

  async function op(body, redraw = true) {
    return queued(async () => {
      // The undo step is a courtesy; a bug in it must not swallow the edit itself,
      // which is how a mode change used to reach the card and never the graph.
      if (suspendSnapshot === 0) {
        try {
          await snapshot(body);
        } catch (error) {
          console.warn("the undo step was skipped:", error);
        }
      }

      const response = await fetch("/op", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      const result = await response.json();
      showStatus(result.error ? String(result.error) : "");
      patch = readPatch(await (await fetch("/patch")).json());

      if (body.op === "param" && typeof body.id === "number") {
        waveCache.delete(body.id);
        waveKeys.delete(body.id);
        repaintDependents(body.id);
        refreshWaves(true);
      }

      if (["connect", "disconnect", "replace", "remove", "add", "duplicate"].includes(body.op)) {
        refreshWaves(true);
      }

      if (redraw) draw();

      return result;
    });
  }

  // The port circles sit on the card's edge, in base coordinates; the world
  // point includes the node's own scale.
  function portY(port, index) {
    return 44 + 20 * index;
  }

  function portXY(node, port, output) {
    const kind = kindOf(node.kind);
    const list = output ? kind.outputs : kind.inputs;
    const index = list.indexOf(port);
    const { w, h, sy } = size(node);

    // A folded card has no height for ports to spread over: they sit on the strip,
    // spread evenly across it so two of them still read as two.
    if (folded[node.id]) {
      const count = list.length || 1;

      return { x: node.x + (output ? w : 0), y: node.y + h * ((index + 0.5) / count) };
    }

    return {
      x: node.x + (output ? w : 0),
      y: node.y + portY(port, index) * sy,
    };
  }

  // The biquad lowpass response, in dB, at a frequency.
  // The voice group is one underlined stretch of the graph: a card inside it
  // plays once per note.
  function drawVoiceBox(world) {
    const members = (patch.voice || []).map((id) => nodeOf(id)).filter(Boolean);

    if (members.length < 1) return;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const node of members) {
      const { w, h } = size(node);
      minX = Math.min(minX, node.x);
      minY = Math.min(minY, node.y);
      maxX = Math.max(maxX, node.x + w);
      maxY = Math.max(maxY, node.y + h);
    }

    const pad = 18;
    world.appendChild(el("rect", {
      x: minX - pad,
      y: minY - pad - 18,
      width: maxX - minX + pad * 2,
      height: maxY - minY + pad * 2 + 18,
      rx: 10,
      class: "voice-box",
    }));

    const label = el("text", { x: minX - pad + 12, y: minY - pad - 4, class: "voice-label" });
    label.textContent = "VOICE";
    world.appendChild(label);
  }

  /// Where a tidy puts the given nodes: columns by signal-flow depth, rows by
  /// the order the cards already sit in, so a graph that was roughly readable
  /// stays roughly the shape its author drew. Only the wires between the chosen
  /// nodes count, which is what makes tidying a selection local.
  function tidyPlaces(nodes) {
    const byId = new Map(nodes.map((node) => [node.id, node]));
    const feeding = new Map(nodes.map((node) => [node.id, 0]));
    const outgoing = new Map(nodes.map((node) => [node.id, []]));

    for (const edge of patch.edges) {
      if (!byId.has(edge.from[0]) || !byId.has(edge.to[0])) continue;

      outgoing.get(edge.from[0]).push(edge.to[0]);
      feeding.set(edge.to[0], feeding.get(edge.to[0]) + 1);
    }

    // The longest path decides the column: a node sits one to the right of the
    // furthest one feeding it, which is the order the signal travels in.
    const level = new Map();
    const waiting = new Map(feeding);
    const queue = nodes.filter((node) => feeding.get(node.id) === 0).map((node) => node.id);

    for (const id of queue) level.set(id, 0);

    while (queue.length) {
      const id = queue.shift();

      for (const next of outgoing.get(id)) {
        level.set(next, Math.max(level.get(next) ?? 0, level.get(id) + 1));
        waiting.set(next, waiting.get(next) - 1);

        if (waiting.get(next) === 0) queue.push(next);
      }
    }

    // A cycle keeps whatever depth the walk reached. The engine refuses such a
    // graph, so its layout only has to keep the cards apart.
    for (const node of nodes) {
      if (level.has(node.id)) continue;

      let deepest = 0;

      for (const edge of patch.edges) {
        if (edge.to[0] === node.id && level.has(edge.from[0])) {
          deepest = Math.max(deepest, level.get(edge.from[0]) + 1);
        }
      }

      level.set(node.id, deepest);
    }

    const columns = new Map();

    for (const node of nodes) {
      const column = level.get(node.id);
      const list = columns.get(column) || [];
      list.push(node);
      columns.set(column, list);
    }

    // The row a card keeps is its place in the column order it already had.
    // The grid starts at the corner the cards already occupied, so tidying a
    // corner of the canvas does not teleport it to the origin.
    //
    // A step is whole cells, not a width: a card that is not a multiple of the
    // grid -- one scaled by hand, or a face whose height ends in ten -- would
    // otherwise push the column beside it off the line, and a tidy exists to put
    // things back on it. The corner snaps for the same reason, unless the snap
    // is off, in which case the author asked for free placement.
    const places = [];
    const gap = 60;
    const step = (length) =>
      (snapToGrid ? Math.ceil((length + gap) / GRID) * GRID : length + gap);
    const left = snapValue(Math.min(...nodes.map((node) => node.x)));
    const top = snapValue(Math.min(...nodes.map((node) => node.y)));
    let x = left;

    for (const column of [...columns.keys()].sort((left, right) => left - right)) {
      const list = columns
        .get(column)
        .sort((left, right) => left.y - right.y || left.id - right.id);
      let y = top;
      let width = 0;

      for (const node of list) {
        const card = size(node);

        places.push({ id: node.id, x, y });
        y += step(card.h);
        width = Math.max(width, card.w);
      }

      x += step(width);
    }

    return places;
  }

  /// Arranges the selection, or the whole graph when nothing is selected, as
  /// one undo step: the moves are one edit of the patch, not one per card.
  async function tidy() {
    const chosen = selection.size
      ? patch.nodes.filter((node) => selection.has(node.id))
      : patch.nodes;
    const places = tidyPlaces(chosen);

    if (!places.length) return;

    await snapshot({ op: "tidy" });
    suspendSnapshot += 1;

    try {
      for (const place of places) {
        await op({ op: "move", id: place.id, x: place.x, y: place.y }, false);
      }
    } finally {
      suspendSnapshot -= 1;
    }

    patch = readPatch(await (await fetch("/patch")).json());
    draw();

    // A whole graph is somewhere else now, so bring it into view: a tidy the
    // hand cannot see is a tidy that looks like nothing happened. A selection
    // stayed where it was, so the view is left alone.
    if (!selection.size) fitView();
  }

  function draw() {
    // A context and a history belong to a node; one the graph no longer holds
    // is dropped.
    for (const id of cardContexts.keys()) {
      if (!patch.nodes.some((node) => node.id === id)) cardContexts.delete(id);
    }

    for (const id of envelopeCards.keys()) {
      if (!patch.nodes.some((node) => node.id === id)) envelopeCards.delete(id);
    }

    for (const id of sourceHistories.keys()) {
      if (!patch.nodes.some((node) => node.id === id)) sourceHistories.delete(id);
    }

    for (const id of sourceCursors.keys()) {
      if (!patch.nodes.some((node) => node.id === id)) sourceCursors.delete(id);
    }

    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const world = el("g", {
      transform: `translate(${view.x} ${view.y}) scale(${view.zoom})`,
    });
    svg.appendChild(world);

    // The stage's dots are the grid the cards snap to, so they pan and zoom
    // with it: a background fixed to the window would promise lines the cards
    // do not sit on.
    svg.style.backgroundSize = `${GRID * view.zoom}px ${GRID * view.zoom}px`;
    svg.style.backgroundPosition = `${view.x}px ${view.y}px`;
    // Below six pixels a dot is nearer its neighbour than its own shape: the
    // grid stops saying "a card sits here" and turns into a grey wash.
    svg.style.backgroundImage = GRID * view.zoom < 6 ? "none" : "";

    drawVoiceBox(world);

    for (const edge of patch.edges) {
      const from = nodeOf(edge.from[0]);
      const to = nodeOf(edge.to[0]);
      if (!from || !to) continue;
      const a = portXY(from, kindOf(from.kind).outputs[edge.from[1]], true);
      const b = portXY(to, kindOf(to.kind).inputs[edge.to[1]], false);
      const mid = (a.x + b.x) / 2;
      const d = `M ${a.x} ${a.y} C ${mid} ${a.y}, ${mid} ${b.y}, ${b.x} ${b.y}`;
      const index = patch.edges.indexOf(edge);

      // A wire that crosses the voice boundary carries nothing: the group's
      // audio only leaves through its own output, so the split drops the edge.
      // Drawing it apart is what says so.
      const voice = new Set(patch.voice || []);
      const crossed = voice.has(edge.from[0]) !== voice.has(edge.to[0]);

      world.appendChild(el("path", { d, class: "wire-hit", "data-edge": index }));
      world.appendChild(el("path", {
        d,
        class: "wire" +
          (crossed ? " crossed" : "") +
          (selectedEdge === index ? " selected" : ""),
      }));
    }

    for (const mod of patch.mods) {
      const from = nodeOf(mod.from[0]);
      const to = nodeOf(mod.to[0]);
      if (!from || !to) continue;
      const a = portXY(from, kindOf(from.kind).outputs[mod.from[1]], true);
      const { w, h } = size(to);
      const b = { x: to.x + w * 0.5, y: to.y + h };
      const d = `M ${a.x} ${a.y} C ${a.x + 60} ${a.y}, ${b.x} ${b.y - 50}, ${b.x} ${b.y}`;
      const index = patch.mods.indexOf(mod);

      world.appendChild(el("path", { d, class: "mod-hit", "data-mod": index }));
      world.appendChild(el("path", {
        d,
        class: "mod" + (selectedMod === index ? " selected" : ""),
      }));
    }

    // A wire drag lights up the ports it could land on. The hints are drawn with
    // the card they sit on, so a card in front hides the ones behind it: drawn
    // after every node, a hidden port's ring sat on top of the picture covering
    // it and promised a drop the pointer could not make.
    const dragging = drag && drag.kind === "port" ? drag : null;
    const dragged = dragging ? nodeOf(dragging.id) : null;
    const dragSignal = dragged
      ? (dragging.output
        ? kindOf(dragged.kind).outputs
        : kindOf(dragged.kind).inputs)[dragging.index].kind
      : null;

    for (const node of patch.nodes) {
      const kind = kindOf(node.kind);
      if (!kind) continue;

      const { w, h, sx, sy } = size(node);
      const u = Math.min(sx, sy);
      const group = el("g", {
        "data-node": node.id,
        transform: `translate(${node.x} ${node.y})`,
      });

      // The box resizes with the handle; the face inside keeps its proportions,
      // so text and knobs are never stretched on one axis only.
      group.appendChild(el("rect", {
        class: "node" + (selection.has(node.id) ? " selected" : ""),
        x: 0, y: 0, width: w, height: h, rx: 6,
      }));

      if (window.IAmCard) {
        const foreign = el("foreignObject", { x: 0, y: 0, width: w, height: h });
        const host = kind.controls && kind.controls.length
          ? productCard(node, kind, w, h)
          : genericCard(node, kind, w, h);
        foreign.appendChild(host);
        group.appendChild(foreign);
      } else {
        group.appendChild(el("rect", {
          x: 0, y: 0, width: w, height: 22 * u, rx: 6, class: "card-head",
        }));

        const title = el("text", { class: "node-name", x: 10, y: 15 * u, "font-size": 12 * u });
        title.textContent = kind.name;
        group.appendChild(title);

        const tag = el("text", {
          class: "node-kind", x: w - 10, y: 15 * u, "font-size": 10 * u, "text-anchor": "end",
        });
        tag.textContent = node.kind;
        group.appendChild(tag);

        const content = el("g", { transform: `scale(${u})` });
        drawBody(content, node, kind);
        group.appendChild(content);
      }

      drawPorts(group, kind, w, sy, u);

      if (dragging) drawDragHints(group, node, kind, dragging, dragSignal);

      if (selection.size === 1 && selection.has(node.id)) {
        group.appendChild(el("rect", {
          class: "scale-handle", x: w - 14, y: h - 14, width: 12, height: 12, rx: 2,
        }));
      }

      world.appendChild(group);
    }

    if (drag && drag.kind === "marquee") {
      const a = drag.from;
      const b = drag.to;
      world.appendChild(el("rect", {
        x: Math.min(a.x, b.x), y: Math.min(a.y, b.y),
        width: Math.abs(b.x - a.x), height: Math.abs(b.y - a.y),
        class: "marquee",
      }));
    }

    // A blade of wire follows the pointer while a port is dragged, and the
    // ports it could land on light up.
    if (drag && drag.kind === "port") {
      const source = nodeOf(drag.id);
      const kind = kindOf(source.kind);
      const list = drag.output ? kind.outputs : kind.inputs;
      const start = portXY(source, list[drag.index], drag.output);
      const end = drag.point || start;
      const mid = (start.x + end.x) / 2;

      world.appendChild(el("path", {
        d: `M ${start.x} ${start.y} C ${mid} ${start.y}, ${mid} ${end.y}, ${end.x} ${end.y}`,
        class: "wire-temp",
      }));
      world.appendChild(el("circle", {
        cx: end.x, cy: end.y, r: 4.5, class: "wire-dot",
      }));

    }

    drawMap();
    paintFold();
  }

  /// The rings a wire drag puts on the ports it could land on, and the glow a
  /// control drag puts around a card that has a parameter.
  ///
  /// They are appended inside the card's own group, in the card's own
  /// coordinates, so painter order does its job: a card drawn after this one
  /// covers the hint with its picture.
  function drawDragHints(group, node, kind, drag, signal) {
    if (node.id === drag.id) return;

    const ports = drag.output ? kind.inputs : kind.outputs;

    ports.forEach((port, index) => {
      // A table may land on an oscillator port: the engine reads it through a
      // table oscillator, and the page has to offer the same pair.
      const feeds = port.kind === signal
        || (signal === "wavetable" && port.kind === "osc")
        || (signal === "osc" && port.kind === "wavetable");
      if (!feeds) return;

      const at = portXY(node, port, !drag.output);
      const hovered = drag.hoverPort && drag.hoverPort.id === node.id &&
        drag.hoverPort.index === index && drag.hoverPort.output === !drag.output;

      group.appendChild(el("circle", {
        cx: at.x - node.x, cy: at.y - node.y, r: hovered ? 8 : 6,
        class: "port-target" + (hovered ? " hover" : ""),
      }));
    });

    // A control drag lands on a knob, so the cards that have one glow.
    if (drag.control && drag.output && kind.params && kind.params.length) {
      const { w, h } = size(node);

      group.appendChild(el("rect", {
        x: -3, y: -3, width: w + 6, height: h + 6, rx: 9, class: "mod-target-hint",
      }));
    }
  }

  function drawBody(group, node, kind) {
    {
      const rows = kind.params.slice(0, 6);
      const meta = new Map((kind.param_meta || []).map((entry) => [entry.name, entry]));

      rows.forEach(([key, fallback], index) => {
        const y = 42 + index * 20;
        const row = el("g", { "data-mod-target": `${node.id}:${key}` });
        const label = el("text", { class: "card-param", x: 12, y });
        label.textContent = key;
        row.appendChild(label);
        const value = el("text", { class: "card-value", x: BASE_W - 12, y, "text-anchor": "end" });
        const entry = meta.get(key);
        const raw = node.params[key] ?? fallback;
        const choice = entry && entry.choices && entry.step === 1
          ? entry.choices[Math.round(raw)]
          : null;
        value.textContent = choice ?? raw.toFixed(2);
        row.appendChild(value);
        row.appendChild(el("rect", { x: 6, y: y - 13, width: BASE_W - 12, height: 18, fill: "transparent" }));
        group.appendChild(row);
      });

    }
  }


  function drawPorts(group, kind, w, sy, u) {
    kind.inputs.forEach((port, index) => {
      const y = portY(port, index) * sy;
      group.appendChild(el("circle", {
        "data-port": "in", "data-index": index, cx: 0, cy: y, r: 5,
        class: "port " + port.kind,
      }));
      const label = el("text", { class: "port-label", x: 8, y: y + 3, "font-size": 9 * u });
      label.textContent = port.name;
      group.appendChild(label);
    });

    kind.outputs.forEach((port, index) => {
      const y = portY(port, index) * sy;
      group.appendChild(el("circle", {
        "data-port": "out", "data-index": index, cx: w, cy: y, r: 5,
        class: "port " + port.kind,
      }));
      const label = el("text", {
        class: "port-label", x: w - 8, y: y + 3, "font-size": 9 * u, "text-anchor": "end",
      });
      label.textContent = port.name;
      group.appendChild(label);
    });
  }

