// Part ten: the pointer, dragging cards, knobs, wires and ports.
  svg.addEventListener("pointerdown", (event) => {
    if (event.target.closest(".card-host")) {
      interacting = true;
    }

    const knobEl = event.target.closest("[data-knob]");
    const wire = event.target.closest("[data-edge]");
    const mod = event.target.closest("[data-mod]");

    if (event.target.closest(".mcard .knob, .mcard button, .mcard select, .mcard input, .mcard textarea, .mcard .mcard-select, .mcard .mcard-script, .mcard-hero")) {
      return;
    }

    if (knobEl) {
      const id = Number(knobEl.getAttribute("data-node"));
      const key = knobEl.getAttribute("data-knob");
      const node = nodeOf(id);

      drag = {
        kind: "knob", id, key,
        startY: event.clientY,
        start: node.params[key] ?? 0,
        min: key === "cutoff" ? 20 : 0.3,
        max: key === "cutoff" ? 20000 : 10,
      };
      return;
    }

    if (wire) {
      selection.clear();
      selectedEdge = Number(wire.getAttribute("data-edge"));
      selectedMod = null;
      draw();
      return;
    }

    if (mod) {
      selection.clear();
      selectedEdge = null;
      selectedMod = Number(mod.getAttribute("data-mod"));
      draw();
      return;
    }

    const port = event.target.closest("[data-port]");
    const nodeEl = event.target.closest("[data-node]");

    if (port) {
      const id = Number(nodeEl.getAttribute("data-node"));
      drag = {
        kind: "port", id,
        output: port.getAttribute("data-port") === "out",
        control: port.classList.contains("control"),
        index: Number(port.getAttribute("data-index")),
        start: toWorld(event),
        point: toWorld(event),
        hoverPort: null,
        hoverKnob: null,
      };
      document.getElementById("stage").classList.toggle("connecting-control", drag.control && drag.output);
      draw();
      return;
    }

    if (nodeEl) {
      const id = Number(nodeEl.getAttribute("data-node"));
      const point = toWorld(event);
      const node = nodeOf(id);
      const additive = event.shiftKey || event.metaKey || event.ctrlKey;

      // The handle scales the card, not moves it, and it is answered before the
      // selection bookkeeping: Shift on it asks for both axes to be sized, and
      // read as a shift-click it would deselect the card the handle belongs to
      // and the drag would never start.
      if (event.target.closest(".scale-handle")) {
        selection.clear();
        selection.add(id);
        draw();
        startScope(id);
        drag = { kind: "scale", id, start: { ...scaleOf(id) }, from: point };

        return;
      }

      if (additive) {
        if (selection.has(id)) {
          selection.delete(id);
          draw();
          return;
        }

        selection.add(id);
      } else if (!selection.has(id)) {
        selection.clear();
        selection.add(id);
      }

      draw();
      startScope(id);

      const start = [...selection].map((nid) => {
        const item = nodeOf(nid);
        return { id: nid, x: item.x, y: item.y };
      });

      drag = {
        kind: "node", id,
        dx: point.x - node.x, dy: point.y - node.y,
        start, origin: point,
      };
      return;
    }

    // A right press belongs to the menu that opens where the graph is empty: it is
    // not a drag, and it used to start a box behind that menu and leave a
    // selection there under a press that only wanted to add a node.
    if (event.button !== 0 && event.button !== 1) return;

    selection.clear();
    stopScope();

    // Which convention this drag follows. The middle button and a held space
    // always pan; so does a plain left drag when the page is set to that, unless
    // Ctrl, Shift or Cmd asks for the pick instead -- those keys already mean "add
    // to the selection" on a card, so they read the same way here.
    const picks = event.ctrlKey || event.shiftKey || event.metaKey;
    const pans = event.button === 1 || spaceHeld || (dragMode === "pan" && !picks);

    if (pans) {
      drag = { kind: "pan", x: event.clientX, y: event.clientY, vx: view.x, vy: view.y, moved: false };
      document.getElementById("stage").classList.add("panning");
    } else {
      const point = toWorld(event);
      drag = { kind: "marquee", from: point, to: point };
    }

    draw();
  });

  svg.addEventListener("pointermove", (event) => {
    if (!drag) return;

    if (drag.kind === "node") {
      const point = toWorld(event);

      if (drag.start.length > 1) {
        const dx = point.x - drag.origin.x;
        const dy = point.y - drag.origin.y;
        // A whole selection moves as one: the card under the hand snaps, and
        // every other card keeps the offset it had, so a dragged group stays
        // the shape it was.
        const anchor = drag.start.find((item) => item.id === drag.id) || drag.start[0];
        const target = {
          x: snapValue(anchor.x + dx, event.altKey),
          y: snapValue(anchor.y + dy, event.altKey),
        };
        const shift = { x: target.x - anchor.x, y: target.y - anchor.y };

        for (const item of drag.start) {
          const node = nodeOf(item.id);
          node.x = Math.round(item.x + shift.x);
          node.y = Math.round(item.y + shift.y);
        }
      } else {
        const node = nodeOf(drag.id);
        node.x = snapValue(point.x - drag.dx, event.altKey);
        node.y = snapValue(point.y - drag.dy, event.altKey);
      }

      draw();
    } else if (drag.kind === "marquee") {
      drag.to = toWorld(event);
      draw();
    } else if (drag.kind === "knob") {
      const node = nodeOf(drag.id);
      const span = drag.max - drag.min;
      let value = drag.start + ((drag.startY - event.clientY) / 120) * span;
      value = Math.min(drag.max, Math.max(drag.min, value));
      if (drag.key === "cutoff") value = Math.round(value);
      node.params[drag.key] = value;
      draw();
    } else if (drag.kind === "scale") {
      const point = toWorld(event);
      const fx = 1 + (point.x - drag.from.x) / 160;
      const fy = 1 + (point.y - drag.from.y) / 120;
      // The face is drawn at its own proportions, so stretching one axis
      // squashes its text and its picture. The handle therefore keeps the ratio
      // and takes the axis the hand moved further; Shift asks for both.
      const free = event.shiftKey;
      const uniform = Math.abs(fx - 1) >= Math.abs(fy - 1) ? fx : fy;
      const node = nodeOf(drag.id);
      const base = { w: baseWidth(node), h: baseHeight(node) };

      // The handle sizes a card in whole cells for the same reason a drag lands
      // on a line: a card 624 wide is one the tidy has to step around, and the
      // card beside it stops lining up. Keeping the ratio means snapping the
      // width and letting the height follow it; Shift sizes both axes.
      if (free) {
        const width = snapSize(base.w * drag.start.x * fx, event.altKey);
        const height = snapSize(base.h * drag.start.y * fy, event.altKey);

        scales[drag.id] = {
          x: Math.max(0.1, width / base.w),
          y: Math.max(0.1, height / base.h),
        };
      } else {
        const width = snapSize(base.w * drag.start.x * uniform, event.altKey);
        const factor = width / (base.w * drag.start.x);

        scales[drag.id] = {
          x: Math.max(0.1, drag.start.x * factor),
          y: Math.max(0.1, drag.start.y * factor),
        };
      }

      draw();
    } else if (drag.kind === "pan") {
      // A pan that never moved is a click on the empty canvas, which deselects the
      // way it does everywhere else; only a real move leaves the selection alone,
      // because panning should not cost someone what they just picked.
      if (!drag.moved && Math.abs(event.clientX - drag.x) + Math.abs(event.clientY - drag.y) > 3) {
        drag.moved = true;
      }

      view.x = drag.vx + (event.clientX - drag.x);
      view.y = drag.vy + (event.clientY - drag.y);
      draw();
    } else if (drag.kind === "port") {
      drag.point = toWorld(event);

      const source = nodeOf(drag.id);
      const kind = kindOf(source.kind);
      const signal = (drag.output ? kind.outputs : kind.inputs)[drag.index].kind;
      let best = null;
      let bestDistance = 18;

      for (const other of patch.nodes) {
        if (other.id === drag.id) continue;
        const otherKind = kindOf(other.kind);
        const ports = drag.output ? otherKind.inputs : otherKind.outputs;

        ports.forEach((port, index) => {
          // A table may land on an oscillator port: the engine reads it through
          // a table oscillator, and the page has to offer the same pair.
          const feeds = port.kind === signal
            || (signal === "wavetable" && port.kind === "osc")
            || (signal === "osc" && port.kind === "wavetable");
          if (!feeds) return;
          const at = portXY(other, port, !drag.output);
          const distance = Math.hypot(at.x - drag.point.x, at.y - drag.point.y);

          if (distance < bestDistance) {
            bestDistance = distance;
            best = { id: other.id, index, output: !drag.output };
          }
        });
      }

      drag.hoverPort = best;

      if (drag.control && drag.output) {
        const under = document.elementFromPoint(event.clientX, event.clientY);
        const knobRow = (under && under.closest("[data-drop-target]")) ||
          event.target.closest("[data-mod-target]");

        if (drag.hoverKnob !== knobRow) {
          if (drag.hoverKnob) drag.hoverKnob.classList.remove("mod-hover");
          drag.hoverKnob = knobRow || null;
          if (drag.hoverKnob) drag.hoverKnob.classList.add("mod-hover");
        }
      }

      draw();
    }
  });

  svg.addEventListener("pointerup", (event) => {
    if (!drag) return;

    if (drag.kind === "node") {
      // The positions are read now: each op replaces the page's patch with the
      // server's, which would undo the moves that have not been sent yet.
      const moves = (drag.start.length ? drag.start : [{ id: drag.id }]).map((item) => {
        const node = nodeOf(item.id);
        return { id: item.id, x: node.x, y: node.y };
      });

      (async () => {
        for (const move of moves) {
          await op({ op: "move", id: move.id, x: move.x, y: move.y }, false);
        }

        draw();
      })();
    } else if (drag.kind === "marquee") {
      const a = drag.from;
      const b = drag.to;
      const left = Math.min(a.x, b.x);
      const right = Math.max(a.x, b.x);
      const top = Math.min(a.y, b.y);
      const bottom = Math.max(a.y, b.y);

      selection.clear();

      for (const node of patch.nodes) {
        const { w, h } = size(node);
        const inside = node.x + w >= left && node.x <= right &&
          node.y + h >= top && node.y <= bottom;

        if (inside) selection.add(node.id);
      }

      draw();
    } else if (drag.kind === "pan") {
      if (!drag.moved) {
        selection.clear();
        draw();
      }
    } else if (drag.kind === "knob") {
      const node = nodeOf(drag.id);
      op({ op: "param", id: node.id, key: drag.key, value: node.params[drag.key] });
    } else if (drag.kind === "scale") {
      // The scale is a page affordance, not part of the patch: it stays with
      // the window, and the graph is not told about it.
      saveSizes();
    } else if (drag.kind === "port" && drag.control && drag.output) {
      // A control wire ends either on a parameter, which is a modulation, or
      // on a control input port, which is a node that maps the signal. The
      // port is the more specific target, so it wins when it is under the
      // pointer.
      if (drag.hoverPort && drag.hoverPort.output !== drag.output) {
        const voice = patch.voice || [];

        const fromOutside = !voice.includes(drag.id);

        if (voice.includes(drag.hoverPort.id) === voice.includes(drag.id)) {
          op({
            op: "connect",
            from: [drag.id, drag.index],
            to: [drag.hoverPort.id, drag.hoverPort.index],
          });
        } else if (fromOutside) {
          // A control that feeds something inside the voice joins the voice, so a
          // wire from outside in is the one crossing that becomes legal: the next
          // compile carries the source in with it.
          op({
            op: "connect",
            from: [drag.id, drag.index],
            to: [drag.hoverPort.id, drag.hoverPort.index],
          });
        } else {
          showStatus(
            "A control wire cannot cross the VOICE group: move both nodes into the same group.",
          );
        }

        document.getElementById("stage").classList.remove("connecting-control");
        drag = null;
        draw();
        return;
      }

      const row = event.target.closest("[data-mod-target]");
      const target = event.target.closest("[data-node]");
      const under = document.elementFromPoint(event.clientX, event.clientY);
      const knob = under ? under.closest("[data-drop-target]") : null;

      let id = null;
      let key = null;

      if (row) {
        [id, key] = row.getAttribute("data-mod-target").split(":");
        id = Number(id);
      } else if (knob) {
        const [owner, param] = knob.getAttribute("data-drop-target").split(":");
        if (Number(owner) !== drag.id) {
          id = Number(owner);
          key = param;
        }
      } else if (target && Number(target.getAttribute("data-node")) !== drag.id) {
        id = Number(target.getAttribute("data-node"));
        key = kindOf(nodeOf(id).kind).params[0]?.[0] ?? null;
      }

      if (id !== null && key) {
        // A source that modulates a voice node joins the voice group itself, so
        // everything else it drives has to be in the group too; the compiler
        // rejects the old link otherwise.
        const voice = patch.voice || [];
        const targetInside = voice.includes(id);
        const sourceInside = voice.includes(drag.id);

        if (targetInside && !sourceInside) {
          const outside = patch.mods.filter(
            (mod) => mod.from[0] === drag.id && !voice.includes(mod.to[0]),
          );

          if (outside.length) {
            const other = nodeOf(outside[0].to[0]);
            const name = (other && kindOf(other.kind).name) || "a node";

            showStatus(
              "The source would join the VOICE group, but it also modulates " +
                name +
                " outside it: move that node inside the group, or use another source.",
            );

            return;
          }
        } else if (!targetInside && sourceInside) {
          showStatus("A control inside the VOICE group cannot modulate a node outside it.");

          return;
        }

        const depth = defaultDepth(kindOf(nodeOf(id).kind), key);

        op({ op: "modulate", from: [drag.id, drag.index], to: [id, key], depth });
      }
    } else if (drag.kind === "port") {
      const target = drag.hoverPort;

      if (target && target.output !== drag.output) {
        const from = drag.output ? [drag.id, drag.index] : [target.id, target.index];
        const to = drag.output ? [target.id, target.index] : [drag.id, drag.index];
        op({ op: "connect", from, to });
      }
    }

    if (drag.kind === "port") {
      document.getElementById("stage").classList.remove("connecting-control");
      if (drag.hoverKnob) drag.hoverKnob.classList.remove("mod-hover");
    }

    const wasPort = drag.kind === "port";
    drag = null;

    if (wasPort) draw();
  });

