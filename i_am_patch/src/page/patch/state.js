// Part one: the page's own state, the header, the selection, the macros and the cards.
// The graph editor: every node is its own card on the canvas.
//
// A card is drawn at a base size and scaled by itself, so zooming a node scales
// its face the way the product's faceplate scales to its window. The page talks
// to /catalog, /patch and /op; the graph stays the truth.
(() => {
  const svg = document.getElementById("graph");
  const menu = document.getElementById("menu");
  const NS = "http://www.w3.org/2000/svg";

  // The header's hint folds away before the buttons do: a narrow window keeps the
  // toolbar whole, and the text moves behind the ? button instead of wrapping the
  // header into three lines and pushing the stage down with it.
  const header = document.querySelector("header");
  const hint = document.getElementById("hint");
  const hintToggle = document.getElementById("hint-toggle");
  const hintPanel = document.createElement("div");

  hintPanel.className = "hint-panel";
  hintPanel.hidden = true;
  hintPanel.textContent = hint.textContent;
  header.appendChild(hintPanel);

  // The hint the page ships with describes the box convention. The pan one is the
  // same sentence with the drag swapped, written down here so the header stays the
  // one place the first sentence lives.
  const hintOfBox = hint.textContent;
  const hintOfPan = "drag the canvas to move it (Ctrl or Shift picks a box), a card to move it (Alt places it freely), a port to connect, the corner to scale it (Shift stretches one axis); right-click to add a node; Delete removes";

  function hideHint() {
    hintPanel.hidden = true;
    hintToggle.setAttribute("aria-expanded", "false");
  }

  /// Folds the hint when it no longer fits. The measurement is taken unfolded:
  /// a hidden element has no width of its own to compare against.
  function foldHint() {
    hideHint();
    header.classList.remove("folded");
    header.classList.toggle("folded", hint.scrollWidth > hint.clientWidth + 1);
  }

  hintToggle.addEventListener("click", () => {
    hintPanel.hidden = !hintPanel.hidden;
    hintToggle.setAttribute("aria-expanded", hintPanel.hidden ? "false" : "true");
  });

  window.addEventListener("resize", foldHint);

  // Anywhere else is a dismissal, the way a menu closes.
  window.addEventListener("pointerdown", (event) => {
    if (hintPanel.hidden) return;
    if (event.target.closest("#hint-toggle, .hint-panel")) return;

    hideHint();
  });

  foldHint();

  const BASE_W = 280;
  const BASE_H = 300;

  let catalog = [];
  let patch = { nodes: [], edges: [], mods: [] };
  // What is selected: a set. Delete and copy take the set.
  const selection = new Set();
  let selectedEdge = null;
  let selectedMod = null;
  let view = { x: 30, y: 30, zoom: 1 };
  let spaceHeld = false;
  let clipboard = null;
  let suspendSnapshot = 0;
  let drag = null;
  // Each card scales by itself: x and y are independent, so a wide filter and
  // a narrow one can sit side by side at the sizes they need.
  const scales = {};

  // A card can fold to its title. Which ones are folded is a page affordance like
  // the size, so it lives beside the sizes rather than in the patch.
  const folded = {};

  // The dot pitch of the stage: a card that lands on a line sits where the eye
  // already divides the canvas, and a tidy graph lands on the same lines.
  //
  // Twenty, not twenty-four. Every card's width divides by twenty -- 260, 280,
  // 300, 340 for the compact ones, 600 and 640 for the sources, and every face
  // the catalog ships, 360 to 820 -- while twenty-four fits almost none of them,
  // 600 being the only width that happens to divide. So
  // a card placed on a line ends on one too, and the next card beside it starts
  // on a line. Twenty-four could not do that, which is why the graph the page
  // ships, whose columns are 340 apart, came off the grid the moment a card was
  // dragged. Heights often end in ten (330, 430), so stacking two cards by hand
  // still lands half a cell off; nothing a grid can fix, and the tidy steps in
  // whole cells for that reason.
  const GRID = 20;
  const SNAP_KEY = "i_am_patch.snap";

  /// Whether a drop snaps to the grid. It is a page setting, so it outlives the
  /// window without ever reaching the patch.
  function loadSnap() {
    try {
      return localStorage.getItem(SNAP_KEY) !== "0";
    } catch {
      return true;
    }
  }

  function saveSnap() {
    try {
      localStorage.setItem(SNAP_KEY, snapToGrid ? "1" : "0");
    } catch {
      // Nothing to keep.
    }
  }

  let snapToGrid = loadSnap();

  /// Sets the snap, and keeps it: in this window first, because that is what the
  /// next start needs before any file has been read, and then in the machine's
  /// file, which is what the other instances and the next launch read.
  function setSnap(on, keep = true) {
    snapToGrid = on;
    paintSnap();
    saveSnap();

    if (keep) savePrefs({ snap: snapToGrid });
  }

  /// What a plain drag on the empty canvas does: cover a box, or move the graph.
  ///
  /// Two conventions meet on a canvas this size and neither is wrong, so this is a
  /// setting rather than a decision. Whichever it is, the other gesture stays one
  /// modifier away, and the middle button pans either way.
  let dragMode = "box";

  /// Sets that, and keeps it.
  function setDragMode(mode, keep = true) {
    if (mode !== "box" && mode !== "pan") return;

    dragMode = mode;
    document.getElementById("stage").setAttribute("data-drag", dragMode);

    for (const [id, value] of [["drag-box", "box"], ["drag-pan", "pan"]]) {
      const button = document.getElementById(id);
      if (!button) continue;

      button.classList.toggle("on", value === dragMode);
      button.setAttribute("aria-pressed", value === dragMode ? "true" : "false");
    }

    // A hint that describes the other convention is worse than none: it is read
    // exactly when someone is already unsure.
    hint.textContent = dragMode === "pan" ? hintOfPan : hintOfBox;
    hintPanel.textContent = hint.textContent;
    foldHint();

    if (keep) savePrefs({ canvas_drag: dragMode });
  }

  /// How finely a curve's editor divides its axis: steps per unit, or 0 for a free
  /// hand. The points snap to it and the card draws it.
  let curveGrid = 16;

  /// Sets that, and keeps it.
  ///
  /// Only the ladder the server keeps is taken: a page that applied a number the
  /// file refuses would draw a grid the next window does not have.
  function setCurveGrid(divisions, keep = true) {
    const next = [0, 4, 8, 16, 32, 64].includes(divisions) ? divisions : 16;

    curveGrid = next;

    const select = document.getElementById("curve-grid");
    if (select) select.value = String(next);

    if (keep) savePrefs({ curve_grid: next });
  }

  /// Writes one setting to the machine's file.
  ///
  /// The page applies it either way: a setting that could not be kept is one that
  /// comes back with the next window, not one this window refuses to do.
  function savePrefs(changed) {
    fetch("/prefs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(changed),
    })
      .then((answer) => answer.json())
      .then((kept) => {
        // A setting nobody can keep is still applied here, but the person is told
        // that it goes back to what the machine had the next time the page opens.
        if (kept && kept.ok === false) showStatus(kept.error || "the setting could not be kept");
      })
      .catch(() => {});
  }

  /// Reads what this machine keeps, and paints it.
  ///
  /// `stored` is the file saying it has never spoken. A page that already had its
  /// own answer -- the snap lived in this window before there was a file -- then
  /// writes that one down, rather than letting a default quietly replace it.
  async function loadPrefs() {
    let kept = null;

    try {
      kept = await (await fetch("/prefs")).json();
    } catch (ignore) {
      // No host beside this page, or none that answers: the defaults stand.
      return;
    }

    if (typeof kept.canvas_drag !== "string" || typeof kept.snap !== "boolean") return;
    if (kept.canvas_drag !== "box" && kept.canvas_drag !== "pan") return;

    setDragMode(kept.canvas_drag, false);

    if (kept.stored === false) {
      savePrefs({ canvas_drag: dragMode, snap: snapToGrid, curve_grid: curveGrid });
      return;
    }

    setSnap(kept.snap, false);

    if (typeof kept.curve_grid === "number") setCurveGrid(kept.curve_grid, false);
  }

  /// Folds one card to its title strip, or opens it again.
  function setFolded(id, on) {
    if (on) folded[id] = true;
    else delete folded[id];

    saveSizes();
    paintFold();
    draw();
  }

  /// Folds every card, or opens every card, as one gesture.
  function setAllFolded(on) {
    for (const node of patch.nodes) {
      if (on) folded[node.id] = true;
      else delete folded[node.id];
    }

    saveSizes();
    paintFold();
    draw();
  }

  /// The toolbar's fold button: folds everything, or opens it all once nothing is.
  function paintFold() {
    const button = document.getElementById("fold");

    if (!button) return;

    const anyOpen = patch.nodes.some((node) => !folded[node.id]);

    button.textContent = anyOpen ? "Fold" : "Unfold";
    button.title = anyOpen ? "Fold every card to its title" : "Open every card";
  }

  function toggleFold() {
    setAllFolded(patch.nodes.some((node) => !folded[node.id]));
  }

  /// One coordinate on the grid, or only whole units when the snap is off or
  /// Alt asks for a free placement.
  function snapValue(value, free) {
    return snapToGrid && !free ? Math.round(value / GRID) * GRID : Math.round(value);
  }

  /// One card size on the grid, for the handle that resizes a card.
  ///
  /// A width is what a tidy steps by and what a neighbour lines up with, so a
  /// card that grew by a hand's width has to be able to come back onto the
  /// lines. Alt asks for a free size the way it asks for a free position; with
  /// the snap off the size is left alone rather than rounded.
  function snapSize(value, free) {
    if (!snapToGrid || free) return value;

    return Math.max(GRID, Math.round(value / GRID) * GRID);
  }

  const SIZES_KEY = "i_am_patch.sizes";

  /// What a stored size belongs to: the same nodes with the same kinds. A patch
  /// that reuses their ids for something else gets the default sizes instead.
  function graphSignature(nodes) {
    return nodes.map((node) => node.id + ":" + node.kind).sort().join(",");
  }

  /// A card's size is a page affordance, not part of the patch, so it lives
  /// beside the window rather than in the text the host saves.
  function restoreSizes(nodes) {
    try {
      const saved = JSON.parse(localStorage.getItem(SIZES_KEY) || "null");

      if (!saved || saved.signature !== graphSignature(nodes) || !saved.scales) return;

      if (Array.isArray(saved.folded)) {
        for (const id of saved.folded) folded[id] = true;
      }

      for (const [id, size] of Object.entries(saved.scales)) {
        if (size && typeof size.x === "number" && typeof size.y === "number") {
          scales[id] = { x: size.x, y: size.y };
        }
      }
    } catch {
      // A window with no storage keeps the default sizes.
    }
  }

  function saveSizes() {
    try {
      localStorage.setItem(
        SIZES_KEY,
        JSON.stringify({
          signature: graphSignature(patch.nodes),
          scales,
          folded: Object.keys(folded),
        }),
      );
    } catch {
      // Nothing to keep.
    }
  }

  const cards = {};
  const pagesOf = {};

  // A note a text card carries. It is page text the server keeps in the graph, so
  // it posts on a timer of its own and is flushed before a save or a redraw: a
  // note typed a moment before Ctrl+S still has to be in the file.
  const textTimers = new Map();
  const textPending = new Map();

  function queueText(id, text) {
    textPending.set(id, text);
    clearTimeout(textTimers.get(id));
    textTimers.set(id, setTimeout(flushTexts, 300));
  }

  /// Writes every note still waiting on its timer, oldest first.
  async function flushTexts() {
    const pending = [...textPending];

    textPending.clear();

    for (const [id, text] of pending) {
      clearTimeout(textTimers.get(id));
      textTimers.delete(id);
      await op({ op: "text", id, text }, false);
    }
  }

  // The host's macro values, read from /macros. A macro card draws the one its
  // index names; dragging it writes the atomics a host writes, so a drag is
  // automation rather than a graph edit.
  let macroValues = new Array(64).fill(0);
  let macroPending = null;
  let macroTimer = null;

  function queueMacro(index, value) {
    macroPending = { index, value };

    if (macroTimer) return;
    macroTimer = setTimeout(flushMacro, 30);
  }

  function flushMacro() {
    macroTimer = null;
    const pending = macroPending;
    macroPending = null;

    if (!pending) return;

    fetch("/macro?index=" + pending.index + "&value=" + pending.value, { method: "POST" })
      .catch(() => {});
  }

  async function readMacros() {
    try {
      const answer = await (await fetch("/macros", { cache: "no-store" })).json();
      if (answer && Array.isArray(answer.values)) macroValues = answer.values.slice(0, 64);
    } catch {
      // The next tick tries again.
    }
  }

  /// The sources whose own value never goes below zero. The engine folds a
  /// centered modulation from one of these into 0..1, so it only ever pushes a
  /// parameter up; the ring has to draw the same span the sound moves in.
  // These already sit in 0..1; a map's output and a macro's value do too, which
  // the engine has to agree about or a from-base modulation would start mid-way.
  const UNIPOLAR_SOURCES = ["envelope", "env:note", "pitch", "midi", "map", "macro"];

  function isUnipolarSource(id) {
    const source = nodeOf(id);

    return !!source && UNIPOLAR_SOURCES.includes(source.kind);
  }

  function sourceName(id) {
    const source = nodeOf(id);
    const kind = source ? kindOf(source.kind) : null;
    return kind ? kind.name : "source";
  }

  function modsOf(id) {
    return patch.mods
      .map((mod, index) => ({
        slot: index,
        from: mod.from,
        to: mod.to,
        depth: mod.depth,
        mode: mod.mode || "center",
      }))
      .filter((mod) => mod.to[0] === id);
  }

