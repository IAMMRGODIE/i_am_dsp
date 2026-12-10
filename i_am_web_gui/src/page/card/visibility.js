  /// Hides the controls a switch turns off and the ones the current mode does not
  /// list.
  ///
  /// A face that draws sections scopes a mode's list the way the product page
  /// does: only the sections the list names are swept, so a sampler's Envelope
  /// page keeps its knobs when another mode is chosen. A flat card has no
  /// sections, so its list applies to every control.
  function cardVisibility(entries, settings, values, mode, sectioned) {
    var hidden = Object.create(null);

    // A switch trades one branch of a pair for the other: the delay's free time
    // gives way to its beats, the chorus's hertz to its beats.
    (settings.switches || []).forEach(function (row) {
      var on = Number(values[row.control] || 0) !== 0;
      (on ? row.off : row.on).forEach(function (id) { hidden[id] = true; });
    });

    var allowed = null;

    if (settings.visible) {
      for (var i = 0; i < settings.visible.length; i++) {
        if (Number(settings.visible[i][0]) === mode) allowed = settings.visible[i][1];
      }
    }

    var touched = [];

    if (sectioned && allowed) {
      entries.forEach(function (entry) {
        if (allowed.indexOf(entry.id) < 0) return;

        var section = entry.el.closest(".mcard-section");

        if (section && touched.indexOf(section) < 0) touched.push(section);
      });
    }

    entries.forEach(function (entry) {
      var show = !hidden[entry.id];

      if (allowed) {
        if (!sectioned) {
          show = show && allowed.indexOf(entry.id) >= 0;
        } else if (touched.length) {
          var section = entry.el.closest(".mcard-section");
          var inMode = section !== null && touched.indexOf(section) >= 0;

          if (inMode) show = show && allowed.indexOf(entry.id) >= 0;
        }
      }

      entry.el.style.display = show ? "" : "none";
    });
  }
