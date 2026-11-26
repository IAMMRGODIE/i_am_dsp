// The polling behind every editor panel: the canvases, the pages, the scripts and the curves.
  /// The vocoder bank: the modulator bands above the centre line and the output
  /// bands below it, one pair per band.
  function pollVocoder() {
    if (!wantsVocoder || document.hidden) {
      setTimeout(pollVocoder, 60);
      return;
    }

    fetch("/bands", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;
        var changed = JSON.stringify(state) !== JSON.stringify(vocoderState);
        vocoderState = state;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollVocoder, 60);
      });
  }

  /// The canvas product's drawn curves. It is not a parameter, so the page has
  /// to ask the product for it.
  function pollCanvas() {
    fetch("/canvas", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.shape) return;
        if (document.querySelector(".hero[data-busy='1']")) return;
        if (canvasState && canvasState.shape === state.shape) return;

        canvasState = state;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollCanvas, 1500);
      });
  }

  /// The Spectrum product's drawn pages live outside the parameter map, so the
  /// page asks the product for them, and posts new ones back on an edit.
  function pollSpectrum() {
    fetch("/spectrum", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.frames) return;
        if (document.querySelector(".hero[data-busy='1']")) return;

        if (!spectrumState) spectrumState = { generation: 0, page: 0, frames: null };

        spectrumState.generation = state.generation;
        spectrumState.gains = state.gains;
        spectrumState.frames = state.frames;
        spectrumState.page = Math.min(spectrumState.page || 0, state.frames.length - 1);
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollSpectrum, 1500);
      });
  }

  /// The History product's pages, like the Spectrum's: its own route, not a
  /// parameter.
  function pollHistory() {
    if (!document.querySelector(".hero[data-hero='history']")) {
      setTimeout(pollHistory, 500);
      return;
    }

    fetch("/history", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.pages) return;

        var changed = !historyState ||
          JSON.stringify(historyState.pages) !== JSON.stringify(state.pages);
        historyState = state;

        var line = document.querySelector(".hero .history-playhead");
        if (line && typeof state.phase === "number") {
          line.style.left = (state.phase * 100).toFixed(2) + "%";
        }

        if (changed && !document.querySelector(".hero[data-busy='1']")) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollHistory, 100);
      });
  }

  /// The playhead is one number; poll it quickly without re-reading all pages.
  function pollHistoryPhase() {
    if (!document.querySelector(".hero[data-hero='history']")) {
      setTimeout(pollHistoryPhase, 250);
      return;
    }

    fetch("/history-phase", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || typeof state.phase !== "number") return;
        var line = document.querySelector(".hero .history-playhead");
        if (line) line.style.left = (state.phase * 100).toFixed(2) + "%";
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollHistoryPhase, 50);
      });
  }

  /// The Filter Table frame lives outside the parameter map, like the canvas.
  function pollFilterTable() {
    fetch("/filter-table", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.pages) return;
        if (document.querySelector(".hero[data-busy='1']")) return;
        state.view = filterTableState && filterTableState.view;
        state.windowSamples = filterTableState && filterTableState.windowSamples;
        state.frozen = filterTableState && filterTableState.frozen;
        state.importMode = filterTableState && filterTableState.importMode;
        state.sliceMode = filterTableState && filterTableState.sliceMode;
        filterTableState = state;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollFilterTable, 1500);
      });
  }

  /// The sidechain trace the Filter Table follows, read from the scope's third
  /// channel so the panel shows exactly what the effect heard.
  function pollFilterTableSidechain() {
    if (!filterTableSidechain.wanted) {
      setTimeout(pollFilterTableSidechain, 200);
      return;
    }

    fetch("/filter-table/sidechain", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.arrayBuffer() : null;
      })
      .then(function (buffer) {
        if (!buffer || !buffer.byteLength) return;
        filterTableSidechain.input = new Float32Array(buffer);
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollFilterTableSidechain, 120);
      });
  }

  /// The Spectral Dynamics pages, which live outside the parameter map.
  function pollSpectralDynamics() {
    fetch("/spectral-dynamics", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state || !state.threshold) return;
        if (document.querySelector(".hero[data-busy='1']")) return;

        var toPoints = function (pages) {
          return (pages || []).map(function (page) {
            return page.map(function (point) {
              return { time: point[0], value: point[1], bend: point[2] || 0 };
            });
          });
        };

        var next = {
          threshold: toPoints(state.threshold),
          ratio: toPoints(state.ratio)
        };

        // A repaint replaces the hero's canvas, which kills a double click that
        // straddles it; only repaint when the pages really moved.
        if (JSON.stringify(next) === JSON.stringify(spectralDynamicsState)) return;

        spectralDynamicsState = next;
        markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollSpectralDynamics, 1200);
      });
  }

  /// The OTT band meters, in dB of net gain: positive is attenuation, negative
  /// is the upward compressor's boost.
  function pollOtt() {
    if (!wantsOtt || document.hidden) {
      setTimeout(pollOtt, 60);
      return;
    }

    fetch("/bands", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;
        var changed = JSON.stringify(state) !== JSON.stringify(ottState);
        ottState = state;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollOtt, 60);
      });
  }

  /// The script panel's text and status. The worker owns the script; the page
  /// only shows what it reports.
  function pollScript() {
    if (!wantsScript || document.hidden) {
      setTimeout(pollScript, 500);
      return;
    }

    var epoch = scriptEpoch;

    fetch("/script", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;

        // A poll that started before an edit or an apply is stale: writing its
        // source back would undo what the person just typed. The next poll reads
        // the applied source.
        if (epoch !== scriptEpoch) return;

        scriptState = state;

        var fingerprint = String(state.applied) + "|" + (state.error || "") + "|" +
          JSON.stringify(state.spectrum || []);

        if (fingerprint !== scriptFingerprint) {
          scriptFingerprint = fingerprint;
          markDirty();
        }

        if (scriptArea && !scriptDirty && document.activeElement !== scriptArea) {
          scriptArea.value = state.source || "";
        }

        if (scriptError) scriptError.textContent = state.error || "";

        if (scriptStatus) {
          scriptStatus.textContent = state.error
            ? "error"
            : "applied " + (state.applied || 0);
        }
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollScript, 500);
      });
  }

  function applyScript() {
    if (!scriptArea) return;

    if (scriptStatus) scriptStatus.textContent = "applying...";
    if (scriptError) scriptError.textContent = "";

    var source = scriptArea.value;
    scriptDirty = false;
    scriptEpoch += 1;

    fetch("/script", { method: "POST", body: source })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (result) {
        if (result && result.error && scriptError) scriptError.textContent = result.error;
        pollScript();
      })
      .catch(function () {});
  }

  function buildScriptPanel() {
    var panel = element("details", "script-panel");
    var summary = element("summary", "");
    summary.textContent = "Script (Rhai)";

    scriptArea = document.createElement("textarea");
    scriptArea.className = "script-area";
    scriptArea.spellcheck = false;
    scriptArea.rows = 7;
    scriptArea.addEventListener("input", function () {
      scriptDirty = true;
      scriptEpoch += 1;
    });

    var actions = element("div", "script-actions");
    var apply = element("button", "script-apply");
    apply.type = "button";
    apply.textContent = "Apply";
    apply.addEventListener("click", applyScript);

    scriptStatus = element("span", "script-status");
    scriptError = element("div", "script-error");

    actions.appendChild(apply);
    actions.appendChild(scriptStatus);
    panel.appendChild(summary);
    panel.appendChild(scriptArea);
    panel.appendChild(actions);
    panel.appendChild(scriptError);

    return panel;
  }

  /// The curve the worker rendered, downsampled by it for the picture.
  function pollCurve() {
    if (!wantsCurve || document.hidden) {
      setTimeout(pollCurve, 400);
      return;
    }

    fetch("/curve", { cache: "no-store" })
      .then(function (response) {
        return response.ok ? response.json() : null;
      })
      .then(function (state) {
        if (!state) return;
        var changed = JSON.stringify(state) !== JSON.stringify(curveState);
        curveState = state;
        if (changed) markDirty();
      })
      .catch(function () {})
      .then(function () {
        setTimeout(pollCurve, 400);
      });
  }

