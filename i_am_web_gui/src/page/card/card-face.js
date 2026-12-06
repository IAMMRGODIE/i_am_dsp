// The card a product face draws, and the exports the page and the rack share.
  // A card built from a product face: the sections, pages and heroes the
  // product's own page draws, so a card page shows the same layout instead of
  // reassembling it from the flat control list.
  function faceCard(options) {
    var face = options.face || {};
    var controls = face.controls || [];
    var values = {};
    var byId = {};

    controls.forEach(function (spec) {
      byId[spec.id] = spec;
      values[spec.id] = valueOf(options.values, spec.id, spec.default);
    });

    var card = document.createElement("section");
    card.className = "mcard";
    card.style.setProperty("--accent", face.accent || "#8a6aff");

    var head = document.createElement("header");
    head.className = "mcard-head";

    var name = document.createElement("span");
    name.className = "mcard-name";
    name.textContent = face.title || face.name || "";
    head.appendChild(name);

    var modeSpec = face.mode ? byId[face.mode] : null;
    var currentMode = modeSpec ? Math.round(values[modeSpec.id]) : 0;
    var modeSelect = null;

    function edited(id, value) {
      values[id] = value;

      if (typeof card.repaintHero === "function") card.repaintHero(values);
      else repaint();

      applyVisibility();

      if (options.onEdit) options.onEdit(id, value);
    }

    if (modeSpec) {
      modeSelect = makeChoice(modeSpec, values[modeSpec.id], function (_, value) {
        currentMode = Math.round(value);
        applyVisibility();
        edited(modeSpec.id, currentMode);
      }, "mcard-select mcard-mode");
      head.appendChild(setting(modeSpec.label || "Mode", modeSelect));
    }

    (face.header || []).forEach(function (id) {
      var spec = byId[id];

      if (!spec) return;

      var control;

      if (spec.kind === "int" && spec.choices && spec.choices.length) {
        control = makeChoice(spec, values[id], function (_, value) { edited(id, value); });
      } else if (spec.kind === "bool") {
        control = makeHeaderDot(spec, values[id], function (_, value) { edited(id, value); });
      } else {
        control = makeToggle(spec, values[id], function (_, value) { edited(id, value); });
      }

      head.appendChild(control.classList.contains("mcard-dot") ? settingAfter(control, spec.label) : setting(spec.label, control));
    });

    if (options.clear || face.clear) {
      var clear = document.createElement("button");
      clear.type = "button";
      clear.className = "mcard-clear";
      clear.textContent = "CLEAR";
      clear.title = "Stop the tail immediately";
      clear.addEventListener("click", function () {
        if (options.onClear) options.onClear();
        else fetch("/clear", { method: "POST" }).catch(function () {});

        clear.classList.add("cleared");
        setTimeout(function () { clear.classList.remove("cleared"); }, 600);
      });
      head.appendChild(clear);
    }

    // The same collapse the plain card has: a face card is a big card too, and a
    // folded one is a title strip.
    var collapse = document.createElement("button");

    collapse.type = "button";
    collapse.className = "mcard-collapse";
    collapse.textContent = options.collapsed ? "\u25B8" : "\u25BE";
    collapse.title = options.collapsed ? "Expand" : "Collapse";
    collapse.setAttribute("aria-label", collapse.title);
    collapse.addEventListener("click", function (event) {
      event.stopPropagation();

      var folded = card.classList.toggle("collapsed");

      collapse.textContent = folded ? "\u25B8" : "\u25BE";
      collapse.title = folded ? "Expand" : "Collapse";
      collapse.setAttribute("aria-label", collapse.title);
      if (options.onCollapse) options.onCollapse(folded);
    });
    // The arrow leads the title, the way the plain card's does: the fold is a
    // property of the card, not of the controls the header happens to carry.
    head.insertBefore(collapse, head.firstChild);

    if (options.collapsed) card.classList.add("collapsed");

    // Clicking a folded strip opens it again, the way the plain card does: the
    // arrow is a small target once the card is one line tall.
    card.addEventListener("click", function (event) {
      if (!card.classList.contains("collapsed")) return;

      event.stopPropagation();
      collapse.click();
    });

    card.appendChild(head);

    var tabs = null;

    if ((face.pages || []).length > 1) {
      tabs = document.createElement("div");
      tabs.className = "mcard-tabs";

      face.pages.forEach(function (page, index) {
        var tab = document.createElement("button");
        tab.className = "mcard-tab" + (index === options.activePage ? " active" : "");
        tab.textContent = page.name;
        tab.onclick = function () {
          if (options.onPage) options.onPage(index);
        };
        tabs.appendChild(tab);
      });

      card.appendChild(tabs);
    }

    var sectionsBox = document.createElement("div");
    sectionsBox.className = "mcard-sections";
    var heroes = [];
    var bodies = [];

    var activePage = (face.pages || [])[options.activePage || 0];
    var sections = activePage
      ? (face.sections || []).filter(function (section) {
          return (activePage.sections || []).indexOf(section.name) >= 0;
        })
      : (face.sections && face.sections.length
          ? face.sections
          : [{ name: "", hero: face.hero, controls: controls }]);

    var manySections = sections.length > 1;
    var oneSectionPerPage =
      activePage && (activePage.sections || []).length === 1;
    var heroPageOf = {};
    var usedHeroes = {};

    (face.pages || []).forEach(function (page, index) {
      (page.sections || []).forEach(function (name) {
        heroPageOf[name] = index;
      });
    });

    function setActive(id) {
      options.context.active = id;

      if (typeof card.repaintHero === "function") card.repaintHero(values);
      else repaint();
    }

    sections.forEach(function (section) {
      var box = document.createElement("div");
      box.className = "mcard-section";

      if (manySections && section.name && !oneSectionPerPage) {
        var caption = document.createElement("div");
        caption.className = "mcard-section-caption";
        caption.textContent = section.name;
        box.appendChild(caption);
      }

      // One hero per page is enough: a nested effect can ask for the same
      // picture in a second section on the same page, and drawing the same live
      // trace twice only costs space.
      var heroPage = Object.prototype.hasOwnProperty.call(heroPageOf, section.name)
        ? heroPageOf[section.name]
        : -1;
      var heroUsed = usedHeroes[section.hero];
      var heroAllowed = section.hero && (heroUsed === undefined ||
        (heroPage >= 0 && heroUsed >= 0 && heroPage !== heroUsed));

      if (heroAllowed) {
        usedHeroes[section.hero] = heroPage;
        var heroBox = document.createElement("div");
        heroBox.className = "mcard-hero";
        heroBox.innerHTML = hero(section.hero, values, options.context);
        box.appendChild(heroBox);
        heroes.push({ el: heroBox, name: section.hero });

        // The picture of an instrument that takes a file is also its target: a
        // drop hands over the file itself. The page owns the route, because
        // only it knows which node this is.
        if (options.sample) {
          heroBox.classList.add("ir-target");
          heroBox.title = options.sampleHint || "Click or drop a file";
          heroBox.addEventListener("dragover", function (event) {
            event.preventDefault();
            if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
            heroBox.classList.add("drop");
          });
          heroBox.addEventListener("dragleave", function () {
            heroBox.classList.remove("drop");
          });
          heroBox.addEventListener("drop", function (event) {
            event.preventDefault();
            heroBox.classList.remove("drop");
            var file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
            if (file && options.pickSample) options.pickSample(file);
          });
        }

        // What a click on the picture means is the hero's own business, and the
        // page supplies the context it acts on: the same behaviour drives the
        // product's page and a patcher node. A page that only takes a file gets
        // the plain click.
        if (options.heroContext) {
          wireHero(heroBox, section.hero, options.heroContext);
        } else if (options.sample) {
          heroBox.addEventListener("click", function (event) {
            if (event.target.closest("button, select, input, textarea, a")) return;
            if (options.pickSample) options.pickSample();
          });
        }
      }

      var body = document.createElement("div");
      body.className = "mcard-body";

      (section.controls || []).forEach(function (control) {
        if ((face.header || []).indexOf(control.id) >= 0) return;
        if (face.mode && control.id === face.mode) return;

        var spec = options.wrapControl ? options.wrapControl(control) : control;
        var el = makeBodyControl(spec, values[control.id], edited);
        el.__controlId = control.id;
        // The hero highlights the part the held control edits, as it does on the
        // product page.
        el.addEventListener("pointerdown", function () { setActive(control.id); });
        el.addEventListener("focusin", function () { setActive(control.id); });
        el.addEventListener("pointerup", function () { setActive(""); });
        el.addEventListener("focusout", function () { setActive(""); });
        body.appendChild(el);
        bodies.push({ id: control.id, el: el });
      });

      box.appendChild(body);
      sectionsBox.appendChild(box);
    });

    card.appendChild(sectionsBox);

    if (options.script || face.script) {
      var script = buildScriptPanel(options);
      head.appendChild(script.toggle);
      card.appendChild(script.panel);
      card.setScript = function (source) {
        if (document.activeElement !== script.area) script.area.value = source || "";
      };
      card.setScriptError = function (message) {
        script.error.textContent = message || "";
        script.error.style.display = message ? "" : "none";
      };
    }

    function repaint() {
      heroes.forEach(function (entry) {
        entry.el.innerHTML = hero(entry.name, values, options.context);
      });
    }

    function applyVisibility() {
      var hidden = Object.create(null);

      (face.switches || []).forEach(function (row) {
        var on = Number(values[row.control] || 0) !== 0;
        (on ? row.off : row.on).forEach(function (id) { hidden[id] = true; });
      });

      var allowed = null;

      if (face.visible) {
        for (var i = 0; i < face.visible.length; i++) {
          if (Number(face.visible[i][0]) === currentMode) allowed = face.visible[i][1];
        }
      }

      // A mode's list names the controls of the mode's own section: the envelope
      // and the voice pages are not part of it and must not be swept away. The
      // product page scopes the list the same way (kit/face.js), so a sampler's
      // Envelope page keeps its knobs on a card too.
      var touched = [];

      if (allowed) {
        bodies.forEach(function (entry) {
          if (allowed.indexOf(entry.id) < 0) return;

          var section = entry.el.closest(".mcard-section");

          if (section && touched.indexOf(section) < 0) touched.push(section);
        });
      }

      bodies.forEach(function (entry) {
        var show = !hidden[entry.id];

        if (allowed && touched.length) {
          var section = entry.el.closest(".mcard-section");
          var inMode = section !== null && touched.indexOf(section) >= 0;

          if (inMode) show = show && allowed.indexOf(entry.id) >= 0;
        }

        entry.el.style.display = show ? "" : "none";
      });
    }

    applyVisibility();
    card.repaintHero = repaint;
    card.values = values;

    /// Moves one control's value from the page, without calling the page back.
    ///
    /// A hero gesture updates the picture and its knob from what it already
    /// posted, so the card must not send the same edit a second time.
    card.setValue = function (id, value) {
      values[id] = value;

      bodies.forEach(function (entry) {
        if (entry.id === id && entry.el.__set) entry.el.__set(value, false);
      });

      if (typeof card.repaintHero === "function") card.repaintHero(values);
      else repaint();

      applyVisibility();
    };

    /// Draws a parameter where the engine is running it rather than where the
    /// hand left it, and answers whether anything moved.
    ///
    /// A modulation swings a parameter between blocks, so the picture of that
    /// parameter has to follow it; the control keeps the value the page posted,
    /// which is the one a click would edit. The caller repaints, because the
    /// page that watches a node already paints its card on every poll.
    card.liveValues = function (pairs) {
      var changed = false;

      (pairs || []).forEach(function (pair) {
        var id = pair && pair[0];
        var value = pair && pair[1];

        if (typeof value !== "number" || !isFinite(value)) return;
        if (!(id in byId)) return;
        if (values[id] === value) return;

        values[id] = value;
        changed = true;
      });

      return changed;
    };

    return card;
  }

  window.IAmCard = {
    create: create,
    faceCard: faceCard,
    control: control,
    controlHandle: controlHandle,
    switchHandle: makeSwitch,
    dotHandle: makeHeaderDot,
    notePickerHandle: makeNotePickerHandle,
    choiceHandle: makeChoiceHandle,
    sliderHandle: makeSliderHandle,
    hero: hero,
    openKnobEditor: openKnobEditor,
    wire: function (el, kind, values, state) {
      if (kind === "canvas") wireCanvas(el, kind, values, state);
      else if (kind === "spectrum" || kind === "morph-spectrum") {
        wireSpectrum(el, kind === "morph-spectrum" ? "spectrum" : kind, values, state);
      } else if (kind === "history") {
        wireHistory(el, kind, values, state);
      } else if (kind === "filtertable") {
        wireFilterTable(el, kind, values, state);
      } else if (kind === "spectraldynamics-curve") {
        wireSpectralCurve(el, state, values);
      }
    },
    modulate: modulate,
    registerHero: registerHero,
    bandsOf: bandsOf,
    smoothBands: smoothBands,
    bandsPath: bandsPath,
    format: format,
    norm: norm,
    at: at
  };
})();
