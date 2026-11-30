// Part eleven: zoom, fit and the keyboard.
  // How far the stage may zoom out: where a 520-wide face is still 104 pixels,
  // and where the dots below would be nearer each other than their own size.
  // Past that the corner map is what shows the graph.
  const ZOOM_MIN = 0.2;
  const ZOOM_MAX = 2;

  function zoomAt(factor, clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const point = { x: clientX - rect.left, y: clientY - rect.top };
    const before = { x: (point.x - view.x) / view.zoom, y: (point.y - view.y) / view.zoom };
    view.zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
    view.x = point.x - before.x * view.zoom;
    view.y = point.y - before.y * view.zoom;
    draw();
  }

  function zoomBy(factor) {
    const rect = svg.getBoundingClientRect();
    zoomAt(factor, rect.left + rect.width / 2, rect.top + rect.height / 2);
  }

  /// Frames every node in the view. `upTo` caps the zoom, so the first look at
  /// a small graph is not blown up to twice its size.
  function fitView(upTo = 2) {
    if (!patch.nodes.length) {
      view = { x: 30, y: 30, zoom: 1 };
      draw();
      return;
    }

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

    const rect = svg.getBoundingClientRect();
    const pad = 60;
    const zoom = Math.min(
      upTo,
      Math.max(ZOOM_MIN, Math.min(
        (rect.width - pad * 2) / Math.max(1, maxX - minX),
        (rect.height - pad * 2) / Math.max(1, maxY - minY),
      )),
    );

    view.zoom = zoom;
    view.x = rect.width / 2 - (minX + maxX) / 2 * zoom;
    view.y = rect.height / 2 - (minY + maxY) / 2 * zoom;
    draw();
  }

  svg.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoomAt(event.deltaY < 0 ? 1.1 : 0.9, event.clientX, event.clientY);
  }, { passive: false });

  // The capture phase, because a hero or a knob answers a release of its own and
  // stops it there: the flag would stay up, the poll would skip every redraw after
  // it, and the page would look frozen until something else cleared it.
  window.addEventListener("pointerup", () => {
    interacting = false;
    editingPoints = false;
    document.getElementById("stage").classList.remove("panning");
  }, true);

  window.addEventListener("pointercancel", () => {
    interacting = false;
    editingPoints = false;
    document.getElementById("stage").classList.remove("panning");
  }, true);

  /// Whether a key was typed into a field rather than at the canvas.
  ///
  /// A card's value editor and the node library's search are inputs: Backspace there
  /// edits the number, and it must not also take the selected node off the graph.
  function typingIn(event) {
    return !!(event.target && event.target.closest && event.target.closest("input, textarea, select"));
  }

  /// Whether the next drag on the canvas would pick a box, while the page is set
  /// to pan on a plain drag.
  ///
  /// The cursor is the whole manual for that: a canvas that pans shows a hand and
  /// becomes a crosshair the moment a modifier is down, so nobody has to read
  /// anything to find the other gesture.
  function paintPicking(event) {
    if (dragMode !== "pan") return;

    const pick = !!(event.ctrlKey || event.metaKey || event.shiftKey);
    document.getElementById("stage").classList.toggle("picking", pick);
  }

  // A key released while the window is away never sends its keyup: without this
  // the crosshair would still be on after Alt-Tabbing back.
  window.addEventListener("blur", () => {
    document.getElementById("stage").classList.remove("picking");
  });

  window.addEventListener("keydown", (event) => {
    paintPicking(event);

    if (event.key === "Escape") {
      closeMenu();
      return;
    }

    if ((event.ctrlKey || event.metaKey) && !event.altKey) {
      const key = event.key.toLowerCase();

      // A field owns its own editing keys: the search in the node library and the
      // script editor must not duplicate a node, or undo the graph, under the caret.
      if (typingIn(event)) return;

      if (key === "z") {
        if (event.shiftKey) redo();
        else undo();
        event.preventDefault();
        return;
      }

      if (key === "y") {
        redo();
        event.preventDefault();
        return;
      }

      if (key === "c") {
        copySelection();
        event.preventDefault();
        return;
      }

      if (key === "v") {
        pasteClipboard();
        event.preventDefault();
        return;
      }

      // The browser would save the page itself, which is not a patch: Ctrl+S asks
      // the same question the button does.
      if (key === "s") {
        openSaveMenu(document.getElementById("save"));
        event.preventDefault();
        return;
      }

      if (key === "d") {
        duplicateSelection();
        event.preventDefault();
        return;
      }
    }

    if (event.key === " " && !typingIn(event)) {
      spaceHeld = true;
      event.preventDefault();
      return;
    }

    if (event.key !== "Delete" && event.key !== "Backspace") return;

    // The value editor is a text field: Backspace belongs to the number in it.
    if (typingIn(event)) return;

    if (selectedEdge !== null) {
      op({ op: "disconnect", index: selectedEdge });
      selectedEdge = null;
    } else if (selectedMod !== null) {
      op({ op: "unmodulate", index: selectedMod });
      selectedMod = null;
    } else if (selection.size) {
      const ids = [...selection];
      selection.clear();

      (async () => {
        await snapshot({ op: "remove" });
        suspendSnapshot += 1;

        try {
          for (const id of ids) {
            delete cards[id];
            await op({ op: "remove", id }, false);
          }
        } finally {
          suspendSnapshot -= 1;
        }

        draw();
      })();
    }
  });

  window.addEventListener("keyup", (event) => {
    paintPicking(event);

    if (event.key === " ") spaceHeld = false;
  });

