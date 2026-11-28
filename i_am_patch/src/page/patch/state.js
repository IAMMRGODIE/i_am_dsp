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
  // What is selected: a set, plus the one clicked last. The scope strip and
  // the scale handle follow the primary; Delete and copy take the set.
  const selection = new Set();
  let primary = null;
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
        JSON.stringify({ signature: graphSignature(patch.nodes), scales }),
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
  const UNIPOLAR_SOURCES = ["envelope", "pitch", "midi"];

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

