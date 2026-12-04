// Part two: the source cards' pictures.
  // The rack's source pictures, ported: a 300x70 drawing stretched over the
  // card's hero, with the live trace and the playhead on top.
  const SOURCE_KINDS = ["lfo", "envelope", "random", "table", "pitch", "midi", "map"];

  /// A table node draws a product's table page, so the product's own wiring
  /// (imports, hero editors, routes) has to reach it the same way.
  function tableProduct(kind) {
    return kind && typeof kind.id === "string" && kind.id.startsWith("table:")
      ? kind.id.slice("table:".length)
      : "";
  }

  function isProductCard(kind, product) {
    return kind.id === "synth:" + product || tableProduct(kind) === product;
  }

  // A source card's trace outlives the card. A rebuild happens on every
  // parameter change, and a history kept on the entry would restart the picture
  // from nothing under the hand.
  const sourceHistories = new Map();

  // How far each source's block history has been read. The server sends only
  // the blocks after this, so a poll is a handful of values, not the whole ring.
  const sourceCursors = new Map();

  function historyOf(node) {
    let history = sourceHistories.get(node);

    if (!history) {
      history = [];
      sourceHistories.set(node, history);
    }

    return history;
  }

  /// The mapping a MIDI source starts with: the note itself, unchanged.
  const MIDI_MAPPING = [
    { time: 0, value: 0, bend: 0 },
    { time: 1, value: 1, bend: 0 },
  ];

  

  function drawSourceStatic(svg, node, kind, dots, values, points) {
    const params = values || (node && node.params) || {};

    if (kind === "lfo") {
      const shape = Math.round(params.shape ?? 0);
      const curve = points || (node && node.points) || [];

      IAmCard.sources.drawPreview(svg, "lfo", {
        points: curve.length >= 2 ? curve : IAmCard.sources.preset(shape),
        shape,
      }, dots);
    } else if (kind === "table") {
      IAmCard.sources.drawPreview(svg, "table", {
        shape: Math.round(params.shape ?? 0),
        morph: params.morph ?? 0,
      }, dots);
    } else if (kind === "midi" || kind === "map") {
      // One picture for both mapping cards: a MIDI source maps a note, a map node
      // maps whatever control reaches its input.
      IAmCard.sources.drawMapping(svg, {
        points,
        color: kind === "map" ? "#8ac926" : "#ff6f91",
        halo: kind === "map" ? "#d6efb0" : "#ffe1ea",
      }, dots);
    } else {
      IAmCard.sources.drawPreview(svg, kind, {}, dots);
    }
  }

  // The live overlay follows the rack's: a playhead for the LFO and the table,
  // a trace for the others. It sits in its own layer, so a poll repaints only
  // this and leaves the static drawing and the editor's handlers alone.
  function drawSourceLive(entry) {
    const layer = entry.live;

    if (!layer) return;

    layer.textContent = "";

    if (entry.liveDots) entry.liveDots.textContent = "";

    if (entry.kind.id === "midi" || entry.kind.id === "map") {
      // One drawing for both mapping cards: a MIDI source maps a note, a map node
      // whatever control reaches its input. The library places the mark, the
      // crosshair and the readout; the two kinds only differ in what the numbers
      // mean.
      const kind = entry.kind.id;
      const input = typeof entry.input === "number" ? entry.input : null;
      const value = typeof entry.lastValue === "number" ? entry.lastValue : 0;

      // A bipolar source swings around zero, and the engine folds it into the
      // curve's 0..1 before the curve reads it; the mark has to land where the
      // engine is reading.
      const upstream = kind === "map" && patch.edges
        ? patch.edges.find((edge) => edge.to[0] === entry.node.id)
        : null;
      const folded = upstream ? !isUnipolarSource(upstream.from[0]) : false;
      const unit = input === null
        ? null
        : kind === "midi"
          ? input
          : folded
            ? (input + 1) / 2
            : input;
      const label = input === null || typeof entry.lastValue !== "number"
        ? ""
        : kind === "midi"
          ? Math.round(input * 127) + " · " + value.toFixed(2)
          : input.toFixed(2) + " · " + value.toFixed(2);

      IAmCard.sources.drawMappingLive(layer, entry.liveDots, {
        unit,
        value,
        color: kind === "map" ? "#8ac926" : "#ff6f91",
        label,
      });

      return;
    }


    if (!entry.history || !entry.history.length) return;

    IAmCard.sources.drawLive(layer, entry.kind.id, {
      history: { patch: entry.history },
      phases: { patch: typeof entry.phase === "number" ? entry.phase : 0 },
      values: { patch: typeof entry.lastValue === "number" ? entry.lastValue : 0 },
    }, "patch", false, entry.liveDots);

    // A trace that sits at one level says nothing on its own: the number is
    // what tells a held value from a flat line.
    if (entry.liveDots && typeof entry.lastValue === "number") {
      const label = document.createElement("div");
      label.className = "hero-label";
      label.style.left = "10px";
      label.style.top = "auto";
      label.style.bottom = "2px";
      label.textContent = entry.lastValue.toFixed(2);
      entry.liveDots.appendChild(label);
    }
  }

  const CARD_HEROES = {
    lfo: "patch-source",
    envelope: "patch-source",
    random: "patch-source",
    table: "patch-source",
    pitch: "patch-source",
    midi: "patch-source",
    map: "patch-source",
  };

  // The source hero is a drawing surface the page fills after every repaint.
  // The picture is stretched over the card, so the dots it would draw (an LFO's
  // points, a playhead) live in their own HTML layer above it, where the card's
  // aspect cannot squash them.
  if (window.IAmCard) {
    window.IAmCard.registerHero("patch-source", () =>
      '<div class="source-hero">' +
        '<svg viewBox="0 0 300 70" preserveAspectRatio="none" class="rack-hero"></svg>' +
        '<div class="source-dots"></div>' +
        '<div class="source-live-dots"></div>' +
      '</div>',
    );
  }


