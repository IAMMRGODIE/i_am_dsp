// The meters and the switches: the amp, the click, the fall, the stereo pair, the level and the bypass.
  /// The pitch fall the editor keeps, so a reopened window shows the curve the
  /// voice is actually playing.
  /// The six amplitude envelopes.
  function pollAmp() {
    if (document.hidden || !wantsAmp) {
      setTimeout(pollAmp, 700);
      return;
    }

    fetch("/amp", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (ampDrag) return;
        if (!state || !state.curves) return;
        if (JSON.stringify(state.curves) === JSON.stringify(ampCurves)) return;

        ampCurves = state.curves;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollAmp, 700);
      });
  }

  /// The six one-shot slots: what each drum is playing.
  function pollSamples() {
    if (document.hidden || !wantsSamples) {
      setTimeout(pollSamples, 800);
      return;
    }

    fetch("/samples", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;
        if (JSON.stringify(state) === JSON.stringify(samplesState)) return;
        samplesState = state;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollSamples, 800);
      });
  }

  function uploadSampleSlot(slot, file) {
    if (!file) return;

    var reader = new FileReader();
    reader.onload = function () {
      fetch("/samples?slot=" + encodeURIComponent(slot), {
        method: "POST",
        body: reader.result
      })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.ok) pollSamples();
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  function clearSampleSlot(slot) {
    fetch("/samples?slot=" + encodeURIComponent(slot) + "&clear=1", { method: "POST", body: "clear" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (result) {
        if (result && result.ok) pollSamples();
      })
      .catch(function () {});
  }

  /// The kit's click: which one the voices are using, and loading a new one.
  function pollClick() {
    if (document.hidden || !wantsClick) {
      setTimeout(pollClick, 800);
      return;
    }

    fetch("/click", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;
        if (JSON.stringify(state) === JSON.stringify(clickState)) return;
        clickState = state;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollClick, 800);
      });
  }

  function uploadClick(file) {
    if (!file) return;

    var reader = new FileReader();
    reader.onload = function () {
      fetch("/click", { method: "POST", body: reader.result })
        .then(function (response) {
          return response.ok ? response.json() : null;
        })
        .then(function (result) {
          if (result && result.ok) pollClick();
        })
        .catch(function () {});
    };
    reader.readAsArrayBuffer(file);
  }

  function pollFall() {
    if (!wantsFall || document.hidden) {
      setTimeout(pollFall, 400);
      return;
    }

    fetch("/pitch", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.points || fallDrag) return;
        if (JSON.stringify(state) === JSON.stringify(fallState)) return;
        fallState = state;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollFall, 400);
      });
  }

  // The goniometer needs L/R before and after the effect; the mono /scope is not
  // enough for it, so it has its own small poll.
  function pollStereo() {
    if (document.hidden || !wantsStereo) {
      setTimeout(pollStereo, 150);
      return;
    }

    fetch("/stereo", { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) throw new Error("stereo " + response.status);
        return response.arrayBuffer();
      })
      .then(function (buffer) {
        var data = new Float32Array(buffer);
        var points = data.length / 4;

        if (points > 64) {
          stereoScope.inputLeft = data.subarray(0, points);
          stereoScope.inputRight = data.subarray(points, points * 2);
          stereoScope.outputLeft = data.subarray(points * 2, points * 3);
          stereoScope.outputRight = data.subarray(points * 3);
          markDirty();
        }
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollStereo, 50);
      });
  }

  // The level meter is tiny JSON, polled alongside the scope for the transfer
  // marker. A plug-in without one just answers 404.
  function pollMeter() {
    if (document.hidden || !wantsMeter) return;

    fetch("/meter", { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) throw new Error("meter " + response.status);
        return response.json();
      })
      .then(function (value) {
        meter.input = typeof value.input === "number" ? value.input : null;
        meter.sidechain = typeof value.sidechain === "number" ? value.sidechain : null;
        markDirty();
      })
      .catch(function () {});
  }

  // ------------------------------------------------------------------- build
  function setBypassed(value) {
    bypassed = !!value;
    app.classList.toggle("bypassed", bypassed);
    if (powerButton) powerButton.setAttribute("aria-pressed", bypassed ? "true" : "false");
  }

  function toggleBypass() {
    setBypassed(!bypassed);
    if (window.ipc) window.ipc.postMessage("__bypass=" + (bypassed ? 1 : 0));
  }

  /// Show the controls the current mode has. A mode with no entry shows all.