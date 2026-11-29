// The tuned voices: the resonator, the formant filter and the autotune.
  function resonatorHero(values) {
    var note = clamp(valueOf(values, "note", 60), 0, 127);
    var decay = clamp(valueOf(values, "decay", 1.5), 0.05, 10);
    var damping = clamp(valueOf(values, "damping", 8000), 200, 18000);
    var saw = clamp(valueOf(values, "saw", 0.25), 0, 1);
    var frequency = 440 * Math.pow(2, (note - 69) / 12);
    var names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    var noteName = names[Math.round(note) % 12] + (Math.floor(note / 12) - 1);
    var brightness = clamp(damping / 18000, 0.08, 1);
    var ring = clamp(decay / 4, 0.15, 1);
    var bars = "";

    for (var harmonic = 1; harmonic <= 64; harmonic++) {
      var partial = frequency * harmonic;
      if (partial > 20000) break;
      var x = 20 + Math.log(partial / 20) / Math.log(1000) * 480;
      var height = 90 * Math.pow(1 / harmonic, 0.55) * (0.35 + 0.65 * brightness) *
        (0.45 + 0.55 * ring);
      bars += '<rect x="' + (x - 1.2).toFixed(1) + '" y="' + (146 - height).toFixed(1) +
        '" width="2.4" height="' + height.toFixed(1) + '" fill="var(--accent)" fill-opacity="' +
        (0.25 + 0.75 / harmonic).toFixed(3) + '"/>';
    }

    return heroSvg(
      '<line x1="20" y1="146" x2="500" y2="146" stroke="#3a3a3a"/>' +
      '<line x1="20" y1="14" x2="20" y2="146" stroke="#2b2b2b"/>' +
      bars +
      '<line x1="20" y1="' + (146 - 72 * saw).toFixed(1) + '" x2="500" y2="' +
        (146 - 72 * saw).toFixed(1) + '" stroke="#8a8a8a" stroke-dasharray="3 5"/>'
    ) + '<div class="hero-label" style="left:2%;top:2%">SAW EXCITE</div>' +
      '<div class="hero-badge">' + noteName + '</div>';
  }

  function formantHero(values) {
    var vowels = ["A", "E", "I", "O", "U"];
    // The first three formants of each vowel, and the width each one sits at in
    // hertz: the same two tables `formant_filter.rs` builds its bandpasses from,
    // so the picture narrows exactly where the filter does.
    var formants = [
      [800, 1150, 2900],
      [400, 1700, 2600],
      [350, 1700, 2700],
      [450, 800, 2830],
      [325, 700, 2530]
    ];
    var widths = [
      [80, 90, 120],
      [70, 80, 100],
      [60, 80, 100],
      [70, 80, 100],
      [50, 60, 80]
    ];
    var vowel = clamp(Math.round(valueOf(values, "vowel", 0)), 0, 4);
    var shift = clamp(valueOf(values, "shift", 0), -24, 24);
    var factor = Math.pow(2, shift / 12);
    var resonance = clamp(valueOf(values, "resonance", 4), 0.5, 12);
    // Four is the width the table is measured at; every band narrows by the same
    // factor, which is what the engine's `BANDWIDTHS[vowel][band] * (4 / q)` does.
    var narrow = 4 / resonance;
    var centers = formants[vowel].map(function (frequency) { return frequency * factor; });
    var bands = centers.map(function (center, band) {
      var bandwidth = clamp(widths[vowel][band] * narrow, 20, 2000);

      return { center: center, bandwidth: bandwidth, q: center / bandwidth };
    });
    var markers = "";
    var labelsHtml = "";

    // Where the picture is sampled: at each band's centre and at fixed fractions
    // of its half-width, so a peak a pixel wide still gets the five points that
    // make it a peak -- an even step would walk past it. The tails are flat, and
    // the line between them is the curve.
    var units = [0, 1];

    bands.forEach(function (band) {
      var middle = Math.log(band.center / 20) / Math.log(1000);
      // A pixel and a half is as narrow as the line can be drawn: below it the
      // filter is narrower than the plot, and the plot draws its sharpest line.
      var half = Math.max(
        Math.log(1 + band.bandwidth / (2 * band.center)) / Math.log(1000),
        1.5 / 480
      );

      [-32, -16, -8, -4, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 4, 8, 16, 32].forEach(function (step) {
        var unit = middle + step * half;

        if (unit > 0 && unit < 1) units.push(unit);
      });
    });

    units.sort(function (a, b) { return a - b; });

    var path = "";

    units.forEach(function (unit, index) {
      var frequency = 20 * Math.pow(1000, unit);
      var amplitude = 0;

      // A bandpass of the engine's kind: one at its centre, -3 dB at its
      // bandwidth, and the same curve either side of it.
      bands.forEach(function (band) {
        var detune = band.q * (frequency / band.center - band.center / frequency);

        amplitude += 1 / Math.sqrt(1 + detune * detune);
      });

      path += (index ? " L " : "M ") + (20 + unit * 480).toFixed(1) + " " +
        (146 - Math.min(amplitude, 1.6) * 82).toFixed(1);
    });

    centers.forEach(function (center, band) {
      var x = 20 + Math.log(clamp(center, 20, 20000) / 20) / Math.log(1000) * 480;

      markers += '<line x1="' + x.toFixed(1) + '" y1="12" x2="' + x.toFixed(1) +
        '" y2="146" stroke="var(--accent)" stroke-opacity=".25" stroke-dasharray="2 4"/>';
      labelsHtml += heroLabel(x, 14 + band * 12, "F" + (band + 1),
        "color:var(--accent);font-size:10px;transform:translateX(-50%)");
    });

    return heroSvg(
      '<line x1="20" y1="146" x2="500" y2="146" stroke="#3a3a3a"/>' +
      '<path d="' + path + '" fill="none" stroke="var(--accent)" stroke-width="2" ' +
        'vector-effect="non-scaling-stroke"/>' +
      markers
    ) + labelsHtml +
      '<div class="hero-label" style="left:2%;top:2%">' + vowels[vowel] + '</div>' +
      '<div class="hero-badge">' + (shift > 0 ? "+" : "") + shift.toFixed(0) + ' st</div>';
  }

  function autotuneHero(values, context) {
    var labels = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    var labelsHtml = "";
    var live = context && context.autotune && context.autotune.notes;
    var mask = Math.round(live >= 0 ? live : valueOf(values, "notes", 4095)) & 4095;
    var strength = clamp(valueOf(values, "strength", 1), 0, 1);
    var cells = "";

    labels.forEach(function (label, index) {
      var on = (mask & (1 << index)) !== 0;
      var sharp = label.length > 1;
      var x = 20 + index * 40;
      var fill = on ? "var(--accent)" : (sharp ? "#202020" : "#2a2a2a");
      var opacity = on && sharp ? ' fill-opacity=".5"' : "";
      var text = on ? (sharp ? "var(--text1)" : "#111") : "var(--text3)";
      labelsHtml += heroLabel(x + 18, 143, label,
        "color:" + text + ";transform:translateX(-50%)");

      cells += '<rect x="' + x + '" y="26" width="36" height="104" rx="4" ' +
        'fill="' + fill + '"' + opacity +
        ' stroke="' + (on ? "var(--accent)" : "#414141") + '"/>' +
        '';
    });

    return heroSvg(cells) + labelsHtml +
      '<div class="hero-label" style="left:2%;top:2%">ALLOWED NOTES</div>' +
      '<div class="hero-badge">' + Math.round(strength * 100) + '%</div>';
  }

  /// The history time map: one page at a time, with the same 300x64 editor the
  /// LFO uses.
