// Part twelve: the map in the corner.
  //
  // A patcher is wider than any window, and zooming out only takes the cards so
  // far before they stop being cards: at 0.2 a 520-wide face is 104 pixels and
  // its knobs are dots. The map is the one view that always holds the whole
  // graph, and the frame on it says which part of it the window is over. A press
  // moves the window there, which beats panning a graph that is off screen.
  const MAP = { width: 168, height: 104, pad: 7 };
  const mapHost = document.getElementById("map");
  const mapSvg = document.getElementById("map-svg");

  /// How the graph goes onto the map: every card's bounds, one scale for both
  /// axes so the shapes keep their proportions, and the offsets that centre the
  /// drawing in the panel.
  function mapFrame() {
    if (!patch.nodes.length) return null;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const node of patch.nodes) {
      const { w, h } = size(node);

      minX = Math.min(minX, node.x);
      minY = Math.min(minY, node.y);
      maxX = Math.max(maxX, node.x + w);
      maxY = Math.max(maxY, node.y + h);
    }

    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const scale = Math.min(
      (MAP.width - MAP.pad * 2) / spanX,
      (MAP.height - MAP.pad * 2) / spanY,
    );

    return {
      scale,
      offsetX: (MAP.width - spanX * scale) / 2 - minX * scale,
      offsetY: (MAP.height - spanY * scale) / 2 - minY * scale,
    };
  }

  function drawMap() {
    if (!mapHost || !mapSvg) return;

    const frame = mapFrame();

    mapHost.hidden = !frame;

    if (!frame) return;

    while (mapSvg.firstChild) mapSvg.removeChild(mapSvg.firstChild);

    const atX = (x) => x * frame.scale + frame.offsetX;
    const atY = (y) => y * frame.scale + frame.offsetY;

    // The part of the graph the stage is showing. A window that already holds
    // the whole graph makes the frame the whole panel, which says nothing: that
    // one is left out.
    const rect = svg.getBoundingClientRect();
    const box = {
      x: atX(-view.x / view.zoom),
      y: atY(-view.y / view.zoom),
      width: (rect.width / view.zoom) * frame.scale,
      height: (rect.height / view.zoom) * frame.scale,
    };
    const whole = box.x <= 0 && box.y <= 0 &&
      box.x + box.width >= MAP.width && box.y + box.height >= MAP.height;

    // A straight line, not the page's curve: at this size a curve is a smudge,
    // and what the map has to say is which card feeds which.
    for (const edge of patch.edges) {
      const from = nodeOf(edge.from[0]);
      const to = nodeOf(edge.to[0]);

      if (!from || !to) continue;

      const a = size(from);
      const b = size(to);

      mapSvg.appendChild(el("line", {
        x1: atX(from.x + a.w),
        y1: atY(from.y + a.h / 2),
        x2: atX(to.x),
        y2: atY(to.y + b.h / 2),
        class: "map-wire",
      }));
    }

    for (const node of patch.nodes) {
      const { w, h } = size(node);

      mapSvg.appendChild(el("rect", {
        x: atX(node.x),
        y: atY(node.y),
        width: Math.max(2, w * frame.scale),
        height: Math.max(2, h * frame.scale),
        rx: 1.5,
        class: "map-card" + (selection.has(node.id) ? " selected" : ""),
      }));
    }

    // The frame is the window, not part of the graph, so it goes over the cards:
    // a card crossing its edge has to read as one half outside the window.
    if (!whole) mapSvg.appendChild(el("rect", { ...box, class: "map-view" }));
  }

  /// Puts the window's centre on a point of the graph.
  function mapCentreTo(point) {
    const rect = svg.getBoundingClientRect();

    view.x = rect.width / 2 - point.x * view.zoom;
    view.y = rect.height / 2 - point.y * view.zoom;
    draw();
  }

  if (mapHost) {
    mapHost.addEventListener("pointerdown", (event) => {
      const frame = mapFrame();

      if (!frame || event.button !== 0) return;

      event.preventDefault();
      event.stopPropagation();

      const aim = (move) => {
        const box = mapSvg.getBoundingClientRect();

        mapCentreTo({
          x: (move.clientX - box.left - frame.offsetX) / frame.scale,
          y: (move.clientY - box.top - frame.offsetY) / frame.scale,
        });
      };

      // A press is a jump; a drag is a pan that keeps following the hand.
      const moving = (move) => aim(move);
      const done = () => {
        mapHost.removeEventListener("pointermove", moving);
        mapHost.removeEventListener("pointerup", done);
        mapHost.removeEventListener("pointercancel", done);
      };

      aim(event);

      // A pointer that is already gone cannot be captured, and throwing here
      // would leave the jump made and the drag dead.
      try {
        mapHost.setPointerCapture(event.pointerId);
      } catch {
        // The listeners below still carry the moves.
      }

      mapHost.addEventListener("pointermove", moving);
      mapHost.addEventListener("pointerup", done);
      mapHost.addEventListener("pointercancel", done);
    });
  }
