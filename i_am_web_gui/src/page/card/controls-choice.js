// The controls that pick one of a few: the choice, the slider, the switch, the pill, the dot and the note picker.
  function makeChoiceHandle(spec, value, onEdit, className) {
    var select = document.createElement("select");
    select.className = className || "mcard-select";
    select.setAttribute("aria-label", spec.label);

    spec.choices.forEach(function (name, index) {
      var option = document.createElement("option");
      option.value = String(index);
      option.textContent = name;
      select.appendChild(option);
    });

    function set(next) {
      select.value = String(Math.round(next));
    }

    set(value);
    select.addEventListener("change", function () {
      if (onEdit) onEdit(spec.id, Number(select.value));
    });

    return { el: select, set: set };
  }

  /// The parameter's own sentence, when it declared one: a tooltip on the
  /// control, which is where a person looks after the range has surprised them.
  function hintOf(el, spec) {
    if (spec.hint) el.title = spec.hint;
    return el;
  }

  function makeChoice(spec, value, onEdit, className) {
    return hintOf(makeChoiceHandle(spec, value, onEdit, className).el, spec);
  }

  function makeSliderHandle(spec, value, onEdit) {
    var wrap = document.createElement("div");
    wrap.className = "mcard-slider";

    var top = document.createElement("div");
    top.className = "mcard-slider-top";
    var label = document.createElement("span");
    label.className = "mcard-row-label";
    label.textContent = spec.label;
    var readout = document.createElement("span");
    readout.className = "mcard-slider-value";
    top.appendChild(label);
    top.appendChild(readout);
    wrap.appendChild(top);

    var track = document.createElement("div");
    track.className = "mcard-slider-track";
    track.tabIndex = 0;
    track.setAttribute("role", "slider");
    track.setAttribute("aria-label", spec.label);
    track.setAttribute("aria-valuemin", String(spec.min));
    track.setAttribute("aria-valuemax", String(spec.max));

    var fill = document.createElement("div");
    fill.className = "mcard-slider-fill";
    var knob = document.createElement("div");
    knob.className = "mcard-slider-handle";
    track.appendChild(fill);
    track.appendChild(knob);
    wrap.appendChild(track);

    var zero = spec.bipolar ? clamp(norm(spec, 0), 0, 1) : 0;
    var current = clamp(value, spec.min, spec.max);

    function paint() {
      var position = clamp(norm(spec, current), 0, 1);
      fill.style.left = (Math.min(zero, position) * 100) + "%";
      fill.style.width = (Math.abs(position - zero) * 100) + "%";
      knob.style.left = (position * 100) + "%";
      readout.textContent = display(spec, current);
      track.setAttribute("aria-valuenow", String(current));
      track.setAttribute("aria-valuetext", display(spec, current));
    }

    function set(next, send) {
      current = clamp(next, spec.min, spec.max);
      if (spec.kind === "int") current = Math.round(current);
      paint();
      if (send && onEdit) onEdit(spec.id, current);
    }

    function apply(event) {
      var box = track.getBoundingClientRect();
      var position = box.width > 0 ? (event.clientX - box.left) / box.width : 0;
      set(at(spec, position), true);
    }

    var drag = false;
    track.addEventListener("pointerdown", function (event) {
      if (event.button !== 0) return;
      drag = true;
      track.setPointerCapture(event.pointerId);
      event.preventDefault();
      apply(event);
    });
    track.addEventListener("pointermove", function (event) {
      if (drag) apply(event);
    });
    function stop(event) {
      if (!drag) return;
      drag = false;
      try { track.releasePointerCapture(event.pointerId); } catch (ignore) {}
    }
    track.addEventListener("pointerup", stop);
    track.addEventListener("pointercancel", stop);
    track.addEventListener("wheel", function (event) {
      event.preventDefault();
      // As on a knob: the slider owns the wheel while the pointer is on it.
      event.stopPropagation();
      set(stepBy(spec, current, event.deltaY < 0 ? 1 : -1, event.shiftKey), true);
    }, { passive: false });
    track.addEventListener("keydown", function (event) {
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
    return { el: wrap, set: set };
  }

  function makeSwitch(spec, value, onEdit) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "mcard-switch";
    var current = !!value;
    var thumb = document.createElement("i");
    button.appendChild(thumb);
    button.setAttribute("role", "switch");
    button.setAttribute("aria-label", spec.label);
    button.setAttribute("aria-checked", current ? "true" : "false");
    button.classList.toggle("on", current);

    function paint() {
      button.classList.toggle("on", current);
      button.setAttribute("aria-checked", current ? "true" : "false");
    }

    function set(value, send) {
      current = !!value;
      paint();
      if (send && onEdit) onEdit(spec.id, current ? 1 : 0);
    }

    button.addEventListener("click", function () {
      set(!current, true);
    });

    paint();
    return { el: button, set: set };
  }

  function makeToggle(spec, value, onEdit) {
    return hintOf(makeSwitch(spec, value, onEdit).el, spec);
  }

  /// The rack's source cards put a Sync pill in the header: a text button that
  /// lights up when the source follows the host's tempo.
  function makePill(spec, value, onEdit) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "mcard-pill";
    button.textContent = spec.label;
    button.setAttribute("aria-pressed", "false");

    var on = !!Number(value);

    function paint() {
      button.classList.toggle("on", on);
      button.setAttribute("aria-pressed", on ? "true" : "false");
    }

    button.addEventListener("click", function () {
      on = !on;
      paint();
      if (onEdit) onEdit(spec.id, on ? 1 : 0);
    });

    paint();
    return button;
  }

  /// A boolean in the header is a dot, like the bypass one: the product page
  /// draws it that way and the caption sits to its right.
  function makeHeaderDot(spec, value, onEdit) {
    var button = document.createElement("button");
    button.type = "button";
    button.className = "mcard-dot";
    button.title = spec.label;
    button.setAttribute("aria-label", spec.label);
    var dot = document.createElement("span");
    dot.className = "dot";
    button.appendChild(dot);

    var on = !!Number(value);

    function paint() {
      button.setAttribute("aria-pressed", on ? "true" : "false");
    }

    button.addEventListener("click", function () {
      on = !on;
      paint();
      if (onEdit) onEdit(spec.id, on ? 1 : 0);
    });

    paint();
    return button;
  }

  function makeNotePickerHandle(spec, value, onEdit) {
    var labels = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    var mask = Math.round(Number(value) || 0) & 4095;
    var wrap = document.createElement("div");
    wrap.className = "mcard-notes";
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", spec.label);
    var buttons = [];

    function paint() {
      buttons.forEach(function (button, index) {
        var on = (mask & (1 << index)) !== 0;
        button.classList.toggle("on", on);
        button.setAttribute("aria-checked", on ? "true" : "false");
      });
    }

    function set(next) {
      mask = Math.round(Number(next) || 0) & 4095;
      paint();
    }

    labels.forEach(function (label, index) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "mcard-note" + (label.length > 1 ? " sharp" : "");
      button.textContent = label;
      button.setAttribute("role", "checkbox");
      button.setAttribute("aria-label", label);
      button.addEventListener("click", function () {
        mask ^= 1 << index;
        paint();
        if (onEdit) onEdit(spec.id, mask);
      });
      buttons.push(button);
      wrap.appendChild(button);
    });

    paint();
    return { el: wrap, set: set };
  }

  function makeNotePicker(spec, value, onEdit) {
    return makeNotePickerHandle(spec, value, onEdit).el;
  }

