// Part nine: the knob, which every page draws and every card shares.
// Part nine: the controls themselves.
  function makeKnob(spec, value, onEdit) {
    var wrap = document.createElement("div");
    wrap.className = "knob-wrap";

    var dial = document.createElement("div");
    dial.className = "knob";
    dial.tabIndex = 0;
    dial.setAttribute("role", "slider");
    dial.setAttribute("aria-label", spec.label);

    if (spec.dropTarget) dial.setAttribute("data-drop-target", spec.dropTarget);

    dial.setAttribute("aria-valuemin", String(spec.min));
    dial.setAttribute("aria-valuemax", String(spec.max));

    var drawing = svg("svg", { viewBox: "0 0 64 64" });
    drawing.appendChild(svg("circle", { class: "knob-bg", cx: 32, cy: 32, r: 25 }));
    drawing.appendChild(svg("path", {
      class: "knob-track",
      d: arcPath(32, 32, 25, START, START + SWEEP)
    }));

    var modulations = spec.modulations || [];

    var mods = svg("g", { class: "knob-mods" });
    var fill = svg("path", { class: "knob-arc" });
    var hand = svg("line", { class: "knob-hand" });
    var live = svg("line", { class: "knob-live" });
    live.style.display = "none";
    drawing.appendChild(mods);
    drawing.appendChild(fill);
    drawing.appendChild(hand);
    drawing.appendChild(live);
    dial.appendChild(drawing);

    if (modulations.some(function (assignment) { return assignment.selected; })) {
      dial.classList.add("mod-selected");
    }

    // A thin needle for where the modulation is right now, so the knob shows
    // the sound while its main hand keeps the value a person set.
    /// The needle is an offset from the hand, so turning the knob carries it
    /// along and the modulation keeps its distance.
    var liveOffset = null;

    wrap.__live = function (offset) {
      liveOffset = offset;
      paintLive();
    };

    function paintLive() {
      if (liveOffset === null) {
        live.style.display = "none";
        return;
      }

      var position = clamp(norm(spec, current) + liveOffset, 0, 1);
      var angle = START + SWEEP * position;
      var inner = polar(32, 32, 18, angle);
      var tip = polar(32, 32, 29, angle);
      live.setAttribute("x1", inner.x.toFixed(2));
      live.setAttribute("y1", inner.y.toFixed(2));
      live.setAttribute("x2", tip.x.toFixed(2));
      live.setAttribute("y2", tip.y.toFixed(2));
      live.style.display = "";
    }

    // The depth a source is adding while it is dragged with Alt.
    var modHint = document.createElement("span");
    modHint.className = "knob-mod-hint";
    modHint.style.display = "none";
    wrap.appendChild(modHint);

    var label = document.createElement("div");
    label.className = "knob-label";
    label.textContent = spec.label;

    var readout = document.createElement("div");
    readout.className = "knob-value";

    var current = clamp(value, spec.min, spec.max);

    function paint() {
      var position = clamp(norm(spec, current), 0, 1);
      var angle = START + SWEEP * position;
      fill.setAttribute("d", arcPath(32, 32, 25, START, angle));

      // One arc per source, in that source's colour: a knob driven by two of
      // them shows two arcs instead of one merged span nobody can attribute.
      while (mods.firstChild) {
        mods.removeChild(mods.firstChild);
      }

      modulations.forEach(function (assignment) {
        var depth = assignment.depth || 0;
        var mode = assignment.mode || "centered";
        var low = position;
        var high = position;

        // A centered modulation on a unipolar source (an envelope, the pitch
        // tracker, the MIDI input) only rises: the engine folds its value into
        // 0..1, so the arc runs from the hand upward rather than both ways.
        if (mode === "frombase" || mode === "from-base" || mode === "start" ||
            assignment.unipolar) {
          var end = clamp(position + depth, 0, 1);
          low = Math.min(low, end);
          high = Math.max(high, end);
        } else {
          var span = Math.abs(depth);
          low = Math.min(low, clamp(position - span, 0, 1));
          high = Math.max(high, clamp(position + span, 0, 1));
        }

        if (high - low <= 0.0001) return;

        var arc = svg("path", {
          class: "knob-mod",
          d: arcPath(32, 32, 29, START + SWEEP * low, START + SWEEP * high)
        });

        if (assignment.color) arc.style.stroke = assignment.color;
        mods.appendChild(arc);
      });

      if (modulations.length) {
        dial.title = modulations
          .map(function (assignment) {
            var depth = assignment.depth || 0;
            return (assignment.label || "source") + "  " +
              (depth >= 0 ? "+" : "") + Math.round(depth * 100) + "%";
          })
          .join("\n");
      }
      var inner = polar(32, 32, 9, angle);
      var tip = polar(32, 32, 25, angle);
      hand.setAttribute("x1", inner.x.toFixed(2));
      hand.setAttribute("y1", inner.y.toFixed(2));
      hand.setAttribute("x2", tip.x.toFixed(2));
      hand.setAttribute("y2", tip.y.toFixed(2));
      readout.textContent = display(spec, current);
      dial.setAttribute("aria-valuenow", String(current));
      dial.setAttribute("aria-valuetext", display(spec, current));
      paintLive();
    }

    function set(value, send) {
      current = clamp(value, spec.min, spec.max);
      if (spec.kind === "int") current = Math.round(current);
      // A stepped parameter only takes its own intervals: a kernel length that
      // has to be odd, a semitone, an eighth note.
      if (spec.step > 0) {
        current = clamp(
          spec.min + Math.round((current - spec.min) / spec.step) * spec.step,
          spec.min,
          spec.max
        );
        if (spec.kind === "int") current = Math.round(current);
      }
      paint();
      if (send && onEdit) onEdit(spec.id, current);
    }

    var drag = null;
    var modDrag = null;
    // Which source the knob's gestures act on. The panel picks one by being
    // touched; until then it is the first, which is the only unambiguous answer
    // for a knob that has never shown its list.
    var modChoice = 0;

    function activeModulation() {
      if (!modulations.length) return null;

      modChoice = Math.min(modChoice, modulations.length - 1);

      return modulations[modChoice];
    }

    dial.addEventListener("pointerdown", function (event) {
      if (event.button !== 0) return;

      var target = activeModulation();

      if (event.altKey && target) {
        modDrag = {
          y: event.clientY,
          assignment: target,
          depth: target.depth || 0,
          name: target.label || "source"
        };
        dial.classList.add("mod-drag");
        modHint.textContent = modDrag.name + "  " + Math.round(modDrag.depth * 100) + "%";
        modHint.style.display = "";
      } else {
        drag = { y: event.clientY, position: norm(spec, current) };
      }

      dial.setPointerCapture(event.pointerId);
      event.preventDefault();
    });

    dial.addEventListener("pointermove", function (event) {
      if (modDrag) {
        // Shift is the fine drag here too: a modulation depth is a share of the
        // parameter's own range, and a tenth of the travel is what a hand can aim.
        var fine = event.shiftKey ? 0.1 : 1;
        var next = clamp(modDrag.depth + (modDrag.y - event.clientY) / 150 * fine, -1, 1);
        modDrag.assignment.depth = next;
        modHint.textContent = modDrag.name + "  " +
          (next >= 0 ? "+" : "") + Math.round(next * 100) + "%";
        modHint.style.display = "";

        if (spec.onModulation && modDrag.assignment.slot !== undefined) {
          spec.onModulation(modDrag.assignment.slot, next);
        }

        paint();
        return;
      }

      if (!drag) return;
      // Shift is the fine drag, the same gesture the faceplate used to have.
      var distance = (drag.y - event.clientY) / 150 * (event.shiftKey ? 0.1 : 1);
      var position = clamp(drag.position + distance, 0, 1);
      set(at(spec, position), true);
    });

    function stop(event) {
      if (!drag && !modDrag) return;
      drag = null;
      modDrag = null;
      modHint.style.display = "none";
      dial.classList.remove("mod-drag");
      try {
        dial.releasePointerCapture(event.pointerId);
      } catch (ignore) {
        // Released outside the window.
      }
    }

    dial.addEventListener("pointerup", stop);
    dial.addEventListener("pointercancel", stop);
    dial.addEventListener("dblclick", function () { set(spec.default, true); });
    dial.addEventListener("click", function (event) {
      if (!event.ctrlKey || !modulations.length) return;
      var next = (modulations[0].mode || "frombase") === "frombase" ? "center" : "start";
      if (spec.onModeToggle) {
        spec.onModeToggle(modulations.map(function (modulation) { return modulation.slot; }), next);
      }
      event.preventDefault();
    });
    // The parameter's own sentence leads: what the range cannot say is what
    // a person needs before the gesture, not after it.
    var gesture = "Drag to change; right-click to type a value";
    dial.title = spec.hint ? spec.hint + "\n\n" + gesture : gesture;
    dial.addEventListener("contextmenu", function (event) {
      // The modifiers belong to the modulation gestures below.
      if (event.altKey || event.ctrlKey || event.metaKey) return;

      event.preventDefault();
      // The page underneath has a menu of its own: a right click on a knob is
      // not a right click on the canvas.
      event.stopPropagation();
      openKnobEditor(spec, current, set, dial);
    });

    if (spec.dropTarget) {
      dial.addEventListener("dragover", function (event) {
        event.preventDefault();
        if (event.dataTransfer) event.dataTransfer.dropEffect = "link";
        dial.classList.add("drop-target");
      });
      dial.addEventListener("dragleave", function () {
        dial.classList.remove("drop-target");
      });
      dial.addEventListener("drop", function (event) {
        event.preventDefault();
        // The knob stops the drop: without this the slot underneath would read
        // the source as a module and try to move it.
        event.stopPropagation();
        dial.classList.remove("drop-target");
        var data = event.dataTransfer ? event.dataTransfer.getData("text/plain") : "";
        if (data && spec.onModulationDrop) spec.onModulationDrop(data, spec.dropTarget);
      });
    }

    // Alt + right click edits how far each source pushes this knob; ctrl +
    // right click takes every source off it.
    dial.addEventListener("contextmenu", function (event) {
      if (!modulations.length) return;

      if (event.ctrlKey || event.metaKey) {
        event.preventDefault();
        event.stopPropagation();

        if (spec.onClearModulations) {
          spec.onClearModulations(modulations.map(function (modulation) {
            return modulation.slot;
          }));
        }

        return;
      }

      if (!event.altKey) return;

      event.preventDefault();
      event.stopPropagation();
      openDepths();
    });

    function openDepths() {
      var box = document.createElement("div");
      box.className = "knob-depths";

      modulations.forEach(function (assignment, index) {
        var row = document.createElement("label");
        row.className = "knob-depth";

        var name = document.createElement("span");
        name.textContent = assignment.label || "source";

        var range = document.createElement("input");
        range.type = "range";
        range.min = "-100";
        range.max = "100";
        range.step = "1";
        range.value = String(Math.round((assignment.depth || 0) * 100));

        // The number is the same value as the slider: a depth of 0.5 is hard to
        // hit by dragging, and a patch wants the number it was told.
        var value = document.createElement("input");
        value.type = "number";
        value.min = "-100";
        value.max = "100";
        value.step = "1";
        value.className = "knob-depth-value";
        value.value = range.value;

        var apply = function (depth, source) {
          depth = Math.max(-1, Math.min(1, depth));
          assignment.depth = depth;
          // The knob's own alt-drag follows the row last touched: with two
          // sources on one knob, "the first" is otherwise a coin toss.
          modChoice = index;
          range.value = String(Math.round(depth * 100));

          if (source !== value) value.value = range.value;

          paint();

          if (spec.onModulation) spec.onModulation(assignment.slot, depth);
        };

        range.addEventListener("input", function () {
          apply(Number(range.value) / 100, range);
        });
        value.addEventListener("change", function () {
          var percent = Math.max(-100, Math.min(100, Math.round(Number(value.value) || 0)));

          value.value = String(percent);
          apply(percent / 100, value);
        });

        var step = function (delta) {
          var next = Math.max(-100, Math.min(100, Math.round((Number(value.value) || 0) + delta)));

          value.value = String(next);
          apply(next / 100, value);
        };

        // ArrowUp/Down step without waiting for the field to lose focus, so the
        // field and its buttons agree on what a step is.
        value.addEventListener("keydown", function (event) {
          if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;

          event.preventDefault();
          step(event.key === "ArrowUp" ? 1 : -1);
        });

        var wrap = document.createElement("span");
        wrap.className = "knob-depth-value-wrap";
        wrap.appendChild(value);

        var steps = document.createElement("span");
        steps.className = "knob-depth-steps";

        [["up", 1, "Increase depth"], ["down", -1, "Decrease depth"]].forEach(function (item) {
          var button = document.createElement("button");

          button.type = "button";
          button.className = item[0];
          button.setAttribute("aria-label", item[2]);
          button.addEventListener("click", function () { step(item[1]); });
          steps.appendChild(button);
        });

        wrap.appendChild(steps);

        row.appendChild(name);
        row.appendChild(range);
        row.appendChild(wrap);

        // How the depth is measured is part of the depth: from the knob's own value,
        // or around it. The ring gesture (ctrl + click on the knob) is easy to miss,
        // so the panel that shows the number also shows what the number means.
        if (spec.onModeToggle) {
          var fromBase = ["frombase", "from-base", "start"].indexOf(assignment.mode || "centered") >= 0;
          var modeButton = document.createElement("button");

          modeButton.type = "button";
          modeButton.className = "knob-depth-mode";

          var paintMode = function () {
            modeButton.textContent = fromBase ? "From base" : "Centered";
            modeButton.dataset.mode = fromBase ? "frombase" : "centered";
            modeButton.title = fromBase
              ? "Starts at the knob's value and moves one way; click for centered"
              : "Swings around the knob's value; click for from base";
          };

          modeButton.addEventListener("click", function () {
            fromBase = !fromBase;
            assignment.mode = fromBase ? "frombase" : "centered";
            modChoice = index;
            paintMode();
            paint();
            spec.onModeToggle([assignment.slot], fromBase ? "start" : "center");

            // A page that rebuilds its card on the change (the rack reloads after a
            // matrix edit) leaves this panel hanging over a knob that is gone.
            setTimeout(function () {
              if (!dial.isConnected) box.remove();
            }, 600);
          });

          paintMode();
          row.appendChild(modeButton);
        }

        box.appendChild(row);
      });

      var rect = dial.getBoundingClientRect();
      // The panel has a width of its own (a mode button rides beside the number), so
      // it is measured rather than assumed: 240 was the width before that.
      document.body.appendChild(box);
      var size = box.getBoundingClientRect();
      box.style.left = Math.max(8, Math.min(window.innerWidth - size.width - 8, rect.left)) + "px";
      box.style.top = Math.min(window.innerHeight - size.height - 8, rect.bottom + 8) + "px";

      function dismiss(event) {
        if (box.contains(event.target)) {
          document.addEventListener("pointerdown", dismiss, { once: true, capture: true });
          return;
        }

        box.remove();
      }

      setTimeout(function () {
        document.addEventListener("pointerdown", dismiss, { once: true, capture: true });
      }, 0);
    }

    dial.addEventListener("wheel", function (event) {
      event.preventDefault();
      // A knob on a card that lives on a zooming board: the wheel is the knob's,
      // not the board's.
      event.stopPropagation();
      var direction = event.deltaY < 0 ? 1 : -1;
      set(stepBy(spec, current, direction, event.shiftKey), true);
    }, { passive: false });

    dial.addEventListener("keydown", function (event) {
      var fine = event.shiftKey;
      if (event.key === "ArrowUp" || event.key === "ArrowRight") {
        set(stepBy(spec, current, 1, fine), true);
        event.preventDefault();
      } else if (event.key === "ArrowDown" || event.key === "ArrowLeft") {
        set(stepBy(spec, current, -1, fine), true);
        event.preventDefault();
      } else if (event.key === "Home") {
        set(spec.min, true);
        event.preventDefault();
      } else if (event.key === "End") {
        set(spec.max, true);
        event.preventDefault();
      }
    });

    paint();
    wrap.appendChild(dial);
    wrap.appendChild(label);
    wrap.appendChild(readout);

    return { el: wrap, set: set };
  }

