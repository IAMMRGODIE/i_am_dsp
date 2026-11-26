// The one entry a card body goes through, the modulation wrapper and the exports.
  function makeBodyControl(spec, value, onEdit) {
    if (spec.widget === "notes") {
      return makeNotePicker(spec, value, onEdit);
    }

    if (spec.kind === "bool") {
      // The product page draws a toggle as a column: switch, label, value.
      var wrap = document.createElement("div");
      wrap.className = "knob-wrap";

      var label = document.createElement("div");
      label.className = "knob-label";
      label.textContent = spec.label;

      var readout = document.createElement("div");
      readout.className = "knob-value";

      var on = !!Number(value);

      function paintReadout() {
        readout.textContent = on ? "On" : "Off";
      }

      var handle = makeSwitch(spec, value, function (id, next) {
        on = !!Number(next);
        paintReadout();
        if (onEdit) onEdit(id, next);
      });

      paintReadout();
      wrap.appendChild(handle.el);
      wrap.appendChild(label);
      wrap.appendChild(readout);
      return wrap;
    }

    if (spec.widget === "slider") {
      return makeSliderHandle(spec, value, onEdit).el;
    }

    if (spec.widget === "choice" || (spec.kind === "int" && spec.choices && spec.choices.length)) {
      // The product page stacks a choice's label above its select; the card
      // keeps the same column so the rows wrap the same way.
      var choice = document.createElement("div");
      choice.className = "mcard-choice";
      var choiceLabel = document.createElement("div");
      choiceLabel.className = "mcard-choice-label";
      choiceLabel.textContent = spec.label;
      choice.appendChild(choiceLabel);
      choice.appendChild(makeChoice(spec, value, onEdit));
      return choice;
    }

    var knob = makeKnob(spec, value, onEdit);
    knob.el.__set = knob.set;

    return knob.el;
  }

  /// One control with its modulation ring: the assignments it shows and the
  /// gestures that change them. Both pages build their cards from this.
  function modulate(control, options) {
    options = options || {};

    var spec = Object.assign({}, control);
    spec.modulations = options.assignments || [];

    if (options.onDepth) spec.onModulation = options.onDepth;
    if (options.onMode) spec.onModeToggle = options.onMode;
    if (options.onClearModulations) spec.onClearModulations = options.onClearModulations;

    if (options.dropTarget) {
      spec.dropTarget = options.dropTarget;
      spec.onModulationDrop = options.onDrop;
    }

    return spec;
  }

  function control(spec, value, onEdit) {
    return makeBodyControl(spec, value, onEdit);
  }

  /// A bare knob with a setter, for a faceplate that owns its own layout.
  function controlHandle(spec, value, onEdit) {
    return makeKnob(spec, value, onEdit);
  }

  function setting(label, control) {
    var box = document.createElement("div");
    box.className = "mcard-setting";
    var name = document.createElement("span");
    name.className = "mcard-setting-label";
    name.textContent = label.toUpperCase();
    box.appendChild(name);
    box.appendChild(control);
    return box;
  }

  /// The product page's header order: the control first, its caption after.
  function settingAfter(control, label) {
    var box = document.createElement("div");
    box.className = "mcard-setting";
    box.appendChild(control);
    var name = document.createElement("span");
    name.className = "mcard-setting-label";
    name.textContent = label.toUpperCase();
    box.appendChild(name);
    return box;
  }
