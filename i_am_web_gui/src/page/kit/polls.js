// Part six: the polling that keeps the scope, the note and the file slots live.
// Part six: the polling that keeps the scope, the panels and the meters live.
  function pollScope() {
    if (document.hidden || !wantsScope) {
      setTimeout(pollScope, 150);
      return;
    }

    fetch("/scope", { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) throw new Error("scope " + response.status);
        return response.arrayBuffer();
      })
      .then(function (buffer) {
        var data = new Float32Array(buffer);
        var third = data.length / 3;

        if (third > 64) {
          scope.input = data.subarray(0, third);
          scope.output = data.subarray(third, third * 2);
          scope.sidechain = data.subarray(third * 2);
          seedEnvelope(scope.input, scope.output);
          pushEnvelope(scope.input, scope.output);

          // Only a picture that reads the scope needs the face repainted.
          if (scopeHeroVisible()) markDirty();
        }
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollScope, 50);
      });
  }

  /// The note the host last sent, shown beside the title. A product without
  /// The autotune publishes the mask it is actually using: MIDI held notes win
  /// over the faceplate mask. The preview server has no /allowed and the hero
  /// falls back to the note control.
  function pollAllowed() {
    if (!wantsAutotune) return;
    if (isPreview || document.hidden) {
      setTimeout(pollAllowed, 100);
      return;
    }

    fetch("/allowed", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (data) {
        if (data && typeof data.notes === "number") {
          autotuneState.notes = data.notes;
          updateHeroes();
        }
      })
      .catch(function () {
        autotuneState.notes = -1;
      })
      .then(function () {
        setTimeout(pollAllowed, 100);
      });
  }

  /// note input answers with -1 and the badge stays hidden.
  function pollNote() {
    if (document.hidden || !noteBadge) {
      setTimeout(pollNote, 250);
      return;
    }

    fetch("/note", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (data) {
        if (data && data.note >= 0) {
          var names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
          var index = ((Math.round(data.note) % 12) + 12) % 12;
          var octave = Math.floor(Math.round(data.note) / 12) - 1;
          noteBadge.textContent = names[index] + octave;
          noteBadge.style.display = "";
        } else {
          noteBadge.style.display = "none";
        }
      })
      .catch(function () {
        noteBadge.style.display = "none";
      })
      .then(function () {
        setTimeout(pollNote, 100);
      });
  }

  /// The loaded impulse response, with its picture. The product owns /ir; the
  /// preview server does not, so a failed fetch just leaves the empty hero.
  function pollIr() {
    if (document.hidden || !wantsIr || irDragging) {
      setTimeout(pollIr, 500);
      return;
    }

    fetch("/ir", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (value) {
        if (!value) return;
        var changed = JSON.stringify(value) !== JSON.stringify(irState);
        irState = value;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollIr, 500);
      });
  }

  /// Hands an audio file to the product's upload route as it is. The Rust side
  /// decodes and resamples it, so the page never has to parse an audio format.
  function postIr(file) {
    if (!file) return;

    var reader = new FileReader();
    reader.onload = function () {
      fetch("/ir?name=" + encodeURIComponent(file.name), {
        method: "POST",
        body: reader.result
      })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.error) {
            irState = { name: null, rate: 0, samples: 0, peaks: [], error: result.error };
            markDirty();
          }
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  /// The picker's change handler: the same upload, and a cleared input so the
  /// same file can be chosen twice.
  function uploadIr() {
    postIr(irInput && irInput.files && irInput.files[0]);

    if (irInput) irInput.value = "";
  }

  /// What the shapes face has imported: the route decodes the WAV into frames,
  /// so the page asks it for the frames instead of parsing the file itself.
  function pollWaves() {
    if (document.hidden || !wantsWaves) {
      setTimeout(pollWaves, 1000);
      return;
    }

    var since = wavesState && wavesState.version ? "?since=" + wavesState.version : "";

    fetch("/waves" + since, { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (value) {
        if (!value || value.unchanged) return;
        var changed = JSON.stringify(value) !== JSON.stringify(wavesState);
        wavesState = value;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollWaves, 1000);
      });
  }

  /// Hands a dropped or picked WAV to the table route.
  function postWave(file) {
    if (!file) return;

    var reader = new FileReader();
    reader.onload = function () {
      fetch("/waves?name=" + encodeURIComponent(file.name) + "&mode=" + waveMode, {
        method: "POST",
        body: reader.result
      })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.error) {
            wavesState = { name: null, count: 0, previews: [], error: result.error };
            markDirty();
          } else if (result && result.version) {
            wavesState = result;
            markDirty();
          }
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  /// What the sampler face has imported: the route decodes the WAV and returns
  /// the picture, so the page never parses the file itself.
  function pollSample() {
    if (document.hidden || !wantsSample || sampleDragging) {
      setTimeout(pollSample, 1000);
      return;
    }

    fetch("/sample", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (value) {
        if (!value) return;
        var changed = JSON.stringify(value) !== JSON.stringify(sampleState);
        sampleState = value;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollSample, 1000);
      });
  }

  /// Hands a dropped or picked audio file to the sample route.
  function postSample(file) {
    if (!file) return;

    var reader = new FileReader();
    reader.onload = function () {
      fetch("/sample?name=" + encodeURIComponent(file.name), {
        method: "POST",
        body: reader.result
      })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.error) {
            sampleState = { name: null, peaks: [], error: result.error };
            markDirty();
          } else if (result && result.version) {
            sampleState = result;
            sampleView.from = 0;
            sampleView.to = 1;
            markDirty();
          }
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  /// Moves one slice mark, once a drag on it ends.
  /// Asks the route for a fresh set of slice marks, from the grid settings or
  /// from the transients.
  function generateSlices() {
    var mode = controls["oscillator.slice_mode"] ? Math.round(controls["oscillator.slice_mode"].value) : 0;
    var start = controls["oscillator.slice_start"] ? controls["oscillator.slice_start"].value : 0;
    var step = controls["oscillator.slice_step"] ? controls["oscillator.slice_step"].value : 0.125;

    fetch("/sample?action=slices&mode=" + (mode === 1 ? "transient" : "grid") +
      "&start=" + start + "&step=" + step, { method: "POST", body: "slices" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (result) {
        if (result && result.version) {
          sampleState = result;
          markDirty();
        }
      })
      .catch(function () {});
  }

  /// Adds one mark where the picture was double-clicked.
  /// Removes the mark under a right-click.
  /// Sets where the sample starts playing, from a drag on the picture.
  /// Sets the loop region from a right-drag; the ends are ordered here.
  /// Flips one of the sampler hero's switches.
  /// The picker's change handler.
  function uploadSample() {
    postSample(sampleInput && sampleInput.files && sampleInput.files[0]);

    if (sampleInput) sampleInput.value = "";
  }

  /// Runs one of the shape hero's buttons.
  /// The table's frame count and the frame the morph sits on.
  function waveCount() {
    return wavesState && wavesState.previews ? wavesState.previews.length : 0;
  }

  function waveFrame() {
    var count = waveCount();
    var control = controls["oscillator.smooth_factor"];
    var morph = control ? Math.min(Math.max(control.value, 0), 1) : 0;

    return IAmPage.index(morph, count);
  }

  /// Moves the morph to a whole frame, which is how a frame is picked.
  function setWaveFrame(index) {
    var count = waveCount();

    if (count <= 1) {
      setControl("oscillator.smooth_factor", 0);
      return;
    }

    var frame = Math.min(Math.max(index, 0), count - 1);

    setControl("oscillator.smooth_factor", frame / (count - 1));
  }

  function stepWaveFrame(step) {
    setWaveFrame(waveFrame() + step);
  }

  /// Removes the frame the morph sits on, then parks the morph on the neighbour.
  function deleteWaveFrame() {
    var count = waveCount();

    if (count <= 1) return;

    var frame = waveFrame();

    fetch("/waves?action=delete&frame=" + frame, { method: "POST", body: "delete" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (result) {
        if (!result || !result.version) return;
        wavesState = result;
        setWaveFrame(Math.min(frame, waveCount() - 1));
        markDirty();
      })
      .catch(function () {});
  }

  /// Cycles how the next import cuts the file.
  function cycleWaveMode() {
    var modes = ["auto", "fixed", "pitch", "single"];

    waveMode = modes[(modes.indexOf(waveMode) + 1) % modes.length];
    markDirty();
  }

  /// Flips the imported table; the route rebuilds it and describes it back.
  /// The picker's change handler.
  function uploadWave() {
    postWave(waveInput && waveInput.files && waveInput.files[0]);

    if (waveInput) waveInput.value = "";
  }

  /// Hands a picked table or sample to the product's route. A `.bin` is a
  /// table the fitter already wrote; a `.wav` is one recorded note, which the
  /// product fits itself before it stores it.
  function postTableFile(file) {
    if (!file) return;

    var sample = /\.wav$/i.test(file.name);
    var reader = new FileReader();
    reader.onload = function () {
      fetch(sample ? "/sample?name=" + encodeURIComponent(file.name) : "/table", {
        method: "POST",
        body: reader.result
      })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.ok) markDirty();
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  /// The picker's change handler: the same upload, and a cleared input so the
  /// same file can be chosen twice.
  function uploadTable() {
    postTableFile(tableInput && tableInput.files && tableInput.files[0]);

    if (tableInput) tableInput.value = "";
  }

