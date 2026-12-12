// Part two: the number formatting and the value mapping.
  function element(tag, className) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    return node;
  }

  function mixHex(from, to, amount) {
    var a = [1, 3, 5].map(function (i) { return parseInt(from.slice(i, i + 2), 16); });
    var b = [1, 3, 5].map(function (i) { return parseInt(to.slice(i, i + 2), 16); });
    return "#" + a.map(function (value, i) {
      return Math.round(value + (b[i] - value) * amount).toString(16).padStart(2, "0");
    }).join("");
  }

  // ------------------------------------------------------------- formatting
  function beats(value) {
    var forms = [[1, ""], [1.5, " dotted"], [2 / 3, " triplet"]];
    for (var i = 0; i < forms.length; i++) {
      var note = value / forms[i][0];
      if (note <= 0) continue;
      var denominator = Math.round(4 / note);
      if (denominator >= 1 && denominator <= 128 &&
          (denominator & (denominator - 1)) === 0 &&
          Math.abs(4 / denominator - note) < 1e-4) {
        return "1/" + denominator + forms[i][1];
      }
    }
    return value.toFixed(2) + " beats";
  }

  /// A ratio read as the interval it is: two decimals, so a detune of a few
  /// cents shows instead of rounding away.
  function semitones(value) {
    var count = 12 * Math.log2(Math.max(value, 1e-6));
    var shown = Math.abs(count) < 0.005 ? 0 : Number(count.toFixed(2));

    return (shown < 0 ? "" : "+") + shown.toFixed(2) + " st";
  }

  /// The value is the angle, so this is a sign and a degree mark.
  function degrees(value) {
    var shown = Math.abs(value) < 0.05 ? 0 : value;

    return (shown > 0 ? "+" : "") + shown.toFixed(1) + "°";
  }

  function format(spec, value) {
    if (spec.kind === "bool") return value ? "on" : "off";
    if (spec.kind === "int" && spec.choices && spec.choices.length) {
      return spec.choices[clamp(Math.round(value), 0, spec.choices.length - 1)] || String(value);
    }
    switch (spec.unit) {
      case "db": return (value > 0 ? "+" : "") + value.toFixed(2) + " dB";
      case "hz":
        if (value >= 1000) return (value / 1000).toFixed(2) + " kHz";
        if (value >= 10) return value.toFixed(0) + " Hz";
        return value.toFixed(2) + " Hz";
      case "percent": return (value * 100).toFixed(1) + " %";
      case "ms": return value.toFixed(1) + " ms";
      case "s": return value.toFixed(3) + " s";
      case "samples": return value.toFixed(0);
      case "beats": return beats(value);
      case "semitones": return semitones(value);
      case "degrees": return degrees(value);
      default: return spec.kind === "int" ? String(Math.round(value)) : value.toFixed(2);
    }
  }


  function snap(spec, value) {
    if (spec.step && spec.step > 0) value = Math.round(value / spec.step) * spec.step;
    return clamp(value, spec.min, spec.max);
  }

  function setValue(control, value, send) {
    value = snap(control.spec, value);

    // An integer parameter has to go back as an integer: the host parses it with
    // the parameter's own kind, and "8.37" is not an integer.
    if (control.spec.kind === "int") value = Math.round(value);

    control.value = value;
    control.paint();
    markDirty();
    applySwitches();

    if (control.spec.id.indexOf("_type") >= 0) applyEqType();

    if (send && window.ipc) {
      var wire = control.spec.kind === "int" ? Math.round(value) : value;
      window.ipc.postMessage(control.spec.id + "=" + wire);
    }
  }

  // --------------------------------------------------------------- controls
