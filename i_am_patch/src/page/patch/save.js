// Part twelve: save and open, and the page starting up.
  // The patch saves as the text the host state stores, and opens from one.
  document.getElementById("undo").onclick = undo;

  // Back to the graph the product opens with. It is an ordinary whole-graph
  // change on the server, so the shared undo stack takes it back.
  document.getElementById("init").onclick = async () => {
    try {
      const answer = await (await fetch("/init", { method: "POST" })).json();

      // The bar is the graph's refusal: red. This went right, so it is a note.
      if (answer.ok === true) {
        note("the patch is back to the one it opened with (Ctrl+Z undoes it)");
      } else {
        showStatus("the patch could not go back");
      }
    } catch (error) {
      showStatus("the patch could not go back: " + error);
    }
  };
  document.querySelector("#status .status-close").onclick = dismissStatus;
  document.getElementById("redo").onclick = redo;
  document.getElementById("zoom-in").onclick = () => zoomBy(1.2);
  document.getElementById("zoom-out").onclick = () => zoomBy(1 / 1.2);
  // Not `fitView` itself: its first parameter is the zoom cap, and a click event
  // there becomes `upTo`, which makes every coordinate NaN and the page unmovable.
  document.getElementById("zoom-fit").onclick = () => fitView();
  updateHistory().catch(() => {});

  // The snap is a page setting, like a card's size: it decides where a drop
  // lands, not what the patch holds.
  const snapButton = document.getElementById("snap");

  function paintSnap() {
    snapButton.classList.toggle("on", snapToGrid);
    snapButton.setAttribute("aria-pressed", snapToGrid ? "true" : "false");
  }

  snapButton.onclick = () => setSnap(!snapToGrid);

  // Folding is a view: one button folds everything, and opens it again once
  // nothing is folded.
  const foldButton = document.getElementById("fold");
  if (foldButton) foldButton.onclick = toggleFold;

  // The curve grid: one number for every curve the page edits.
  const curveGridSelect = document.getElementById("curve-grid");

  if (curveGridSelect) {
    curveGridSelect.value = String(curveGrid);
    curveGridSelect.onchange = () => setCurveGrid(Number(curveGridSelect.value));
  }

  paintSnap();

  // How a plain drag on the empty canvas answers. The two conventions are one
  // button apart, and the drawer is where a person says which one this machine
  // uses; in both, the middle button pans and the other gesture is one key away.
  document.getElementById("drag-box").onclick = () => setDragMode("box");
  document.getElementById("drag-pan").onclick = () => setDragMode("pan");

  // Painted from the default first, so the drawer is right before the file has
  // answered, then read: the file wins when it is there.
  setDragMode(dragMode, false);
  loadPrefs();

  document.getElementById("tidy").onclick = () => {
    tidy().catch((error) => showStatus("the graph did not tidy: " + error));
  };

  /// The patch file's name: the moment in the local zone, so two saves are two files.
  function patchName() {
    const now = new Date();
    const pad = (value) => String(value).padStart(2, "0");

    return (
      "patch-" + now.getFullYear() + "-" + pad(now.getMonth() + 1) + "-" + pad(now.getDate()) +
      "-" + pad(now.getHours()) + pad(now.getMinutes()) + ".txt"
    );
  }

  /// Says something in the status bar and lets it go by itself.
  function note(text) {
    showStatus(text, true);
    setTimeout(() => {
      if (opError === text) showStatus("");
    }, 6_000);
  }

  /// Saves the patch as the text file the Open button reads back.
  ///
  /// Beside a host the file is written where the native save-as dialog says; a page
  /// served on its own has no dialog to ask, so it falls back to a download (the one
  /// file route a browser and a webview both have). The host's own state saves itself,
  /// so this button is the export.
  async function savePatch() {
    await flushTexts();
    // Every edit the hand made has to be on the server before the file is read:
    // the writes go out one at a time through the chain, and a save that jumped
    // it would export the value from one knob move ago.
    await writeChain;

    const text = await (await fetch("/text")).json();

    try {
      const asked = await (await fetch("/save?name=" + encodeURIComponent(patchName()), { method: "POST" })).json();

      if (asked && asked.ok && asked.dialog) {
        await watchSave();
        return;
      }
    } catch (ignore) {
      // No route: this page is served by something that cannot save.
    }

    downloadPatch(text);
  }

  /// Waits for the dialog to close and says where the file went.
  async function watchSave() {
    for (let tries = 0; tries < 480; tries++) {
      await new Promise((done) => setTimeout(done, 250));

      let state;

      try {
        state = await (await fetch("/save", { cache: "no-store" })).json();
      } catch (error) {
        showStatus("the patch did not save: " + error);
        return;
      }

      if (state.state === "pending") continue;

      if (state.state === "saved") note("saved " + state.path);
      else if (state.state === "failed") showStatus("the patch did not save: " + state.error);

      // Cancelled says nothing: the answer was no file.
      return;
    }
  }

  /// The download, for a page with no host dialog to ask.
  function downloadPatch(text) {
    const name = patchName();
    const link = document.createElement("a");

    link.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();

    note("saved " + name + " to your downloads");
    // The blob is only needed until the download has taken its name.
    setTimeout(() => URL.revokeObjectURL(link.href), 3_000);
  }

  /// The Save button is one button and two files: the graph as text a person can
  /// read and edit, or one bundle carrying the samples, tables and responses
  /// beside it. The format is a choice under the button, not a second button.
  function openSaveMenu(button) {
    const rect = button.getBoundingClientRect();

    menu.innerHTML = "";
    menu.appendChild(menuButton("Save the graph as text", () => {
      closeMenu();
      saving(savePatch);
    }));
    menu.appendChild(menuButton("Save the graph and what it plays", () => {
      closeMenu();
      saving(saveAll);
    }));
    placeMenu(rect.left, rect.bottom + 4);
  }

  /// A save that fails says so where a save that works does.
  function saving(save) {
    save().catch((error) => showStatus("the patch did not save: " + error));
  }

  document.getElementById("save").onclick = (event) => openSaveMenu(event.currentTarget);

  document.getElementById("open").onclick = () => document.getElementById("file").click();

  /// Saves everything the patch plays, not only its graph: one file that opens
  /// somewhere else with its samples, tables and responses still inside it.
  async function saveAll() {
    await flushTexts();
    await writeChain;

    const name = patchName().replace(/\.txt$/, ".iamp");

    try {
      const asked = await (await fetch(
        "/save?bundle=1&name=" + encodeURIComponent(name),
        { method: "POST" },
      )).json();

      if (asked && asked.ok && asked.dialog) {
        await watchSave();
        return;
      }
    } catch (ignore) {
      // No route: this page is served by something that cannot save.
    }

    try {
      const bytes = await (await fetch("/bundle", { cache: "no-store" })).arrayBuffer();
      const link = document.createElement("a");

      link.href = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
      link.download = name;
      document.body.appendChild(link);
      link.click();
      link.remove();

      note("saved " + name + " to your downloads");
      setTimeout(() => URL.revokeObjectURL(link.href), 3_000);
    } catch (error) {
      showStatus("the patch did not save: " + error);
    }
  }

  document.getElementById("file").onchange = async (event) => {
    const file = event.target.files && event.target.files[0];

    if (!file) return;

    // A saved bundle starts with its magic; anything else is the text a person saved
    // with the text button, or wrote by hand.
    const bytes = new Uint8Array(await file.arrayBuffer());
    const bundled = bytes.length >= 4
      && bytes[0] === 0x49 && bytes[1] === 0x41 && bytes[2] === 0x4d && bytes[3] === 0x50;

    const result = bundled
      ? await (await fetch("/bundle", { method: "POST", body: bytes })).json()
      : await (await fetch("/text", { method: "POST", body: await file.text() })).json();

    if (result.error) {
      showStatus(String(result.error));
    }

    event.target.value = "";

    if (bundled && result.ok === false) return;

    patch = readPatch(await (await fetch("/patch")).json());
    refreshWaves(true);
    draw();
  };

  startScopes();

  load();
  readMacros().then(draw);

  // A host moving a macro does not touch the graph, so the revision poll below
  // never sees it. The values are small enough to read on their own faster timer,
  // and a card is redrawn only when one of them actually moved.
  setInterval(async () => {
    if (busy() || drag) return;

    const before = macroValues.join(",");
    await readMacros();

    if (macroValues.join(",") !== before) draw();
  }, 120);

  // The graph changes from outside the page too: the host restores its saved
  // state, another client posts text, the fitting route writes parameters back.
  // One small request says whether anything moved, and the graph itself is only
  // read when it did.
  let patchRevision = -1;
  let patchChanges = -1;
  let spectrumTick = 0;

  setInterval(async () => {
    if (busy()) return;

    try {
      const state = await (await fetch("/state", { cache: "no-store" })).json();

      serverError = state.error || "";
      paintStatus();

      // The drawn pages are not part of the graph, so a page edited in another
      // window does not move the revision: ask for them on a slow tick.
      if (++spectrumTick >= 8) {
        spectrumTick = 0;

        for (const entry of Object.values(cards)) {
          if (entry && entry.kind && isProductCard(entry.kind, "spectrum")) refreshSpectrum(entry);
        }

      }

      // Whose change it was: the page says so when it was not theirs, because a
      // card that moves on its own is alarming otherwise. The counter is what
      // catches a live edit, which does not move the revision.
      if (patchChanges < 0) {
        // The first look is where the page starts counting, not a change.
        patchChanges = state.changes;
      } else if (state.changes !== patchChanges) {
        patchChanges = state.changes;

        if (state.author === "agent") note("An agent changed this patch");
      }

      if (state.revision === patchRevision) return;

      patchRevision = state.revision;

      const next = readPatch(await (await fetch("/patch", { cache: "no-store" })).json());

      if (JSON.stringify(next) === JSON.stringify(patch)) return;

      patch = next;
      refreshWaves();
      draw();
    } catch {
      // The next tick tries again.
    }
  }, 250);

  // The drawer: the broker and the files. It is a panel rather than more toolbar
  // -- the row was already long, and these are things a person sets once.
  const drawer = document.getElementById("drawer");
  const drawerToggle = document.getElementById("drawer-toggle");

  function paintDrawer() {
    const open = !drawer.hidden;

    drawerToggle.classList.toggle("on", open);
    drawerToggle.setAttribute("aria-expanded", open ? "true" : "false");
    document.body.classList.toggle("drawer-open", open);
  }

  drawerToggle.onclick = () => {
    drawer.hidden = !drawer.hidden;
    paintDrawer();

    // A mask left off after the panel closes is a leak, not a convenience.
    if (drawer.hidden) maskToken();
  };

  paintDrawer();

  // The bridge. The page owns the two things it carries -- the name an agent sees
  // and the lock that stops it writing -- and answers a rename an agent asked for.
  const bridgeAddress = document.getElementById("bridge-address");
  const bridgeToken = document.getElementById("bridge-token");
  const bridgeConnect = document.getElementById("bridge-connect");
  const bridgeLeave = document.getElementById("bridge-disconnect");
  const bridgeStatus = document.getElementById("bridge-status");
  const bridgeName = document.getElementById("bridge-name");
  const lockBox = document.getElementById("lock");
  const bridgeAsk = document.getElementById("bridge-ask");
  let bridgeState = { id: null, name: "", locked: false, online: true, pending: null };
  let askedName = "";

  function paintBridge() {
    const connected = typeof bridgeState.id === "string";

    bridgeConnect.hidden = connected;
    bridgeLeave.hidden = !connected;
    bridgeAddress.disabled = connected;
    bridgeToken.disabled = connected;

    bridgeStatus.classList.toggle("on", connected);
    bridgeStatus.classList.remove("error");
    bridgeStatus.textContent = connected
      ? bridgeState.name + " #" + bridgeState.id + (bridgeState.locked ? " · locked" : "")
      : "Not connected.";

    lockBox.disabled = !connected;
    lockBox.checked = !!bridgeState.locked;

    if (document.activeElement !== bridgeName) bridgeName.value = bridgeState.name;

    bridgeName.disabled = !connected;

    bridgeAsk.hidden = !bridgeState.pending;

    if (bridgeState.pending) {
      bridgeAsk.querySelector("span").textContent =
        'An agent asks to name this patch "' + bridgeState.pending + '"';
    }
  }

  async function pollBridge() {
    try {
      const next = await (await fetch("/bridge", { cache: "no-store" })).json();

      if (JSON.stringify(next) === JSON.stringify(bridgeState)) return;

      bridgeState = next;
      paintBridge();
    } catch {
      // The next tick tries again.
    }
  }

  /// One POST, then whatever state the server has now. Answers `ok: false` to the
  /// caller so it can say why where the control is, not only in the status bar.
  async function postBridge(payload) {
    const answer = await (await fetch("/bridge", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    })).json();

    if (answer.ok === false) showStatus(String(answer.error || "the bridge refused"));

    await pollBridge();

    return answer;
  }

  bridgeConnect.onclick = () => {
    const address = bridgeAddress.value.trim();

    if (!address.includes(":")) {
      showStatus("the address looks like 127.0.0.1:9400");

      return;
    }

    postBridge({ connect: { address, token: bridgeToken.value } })
      .then((answer) => {
        // The reason belongs next to the button the user just pressed: a token
        // typed wrong should not have to be hunted for in the status bar.
        if (answer && answer.ok === false) {
          bridgeStatus.classList.add("error");
          bridgeStatus.textContent = String(answer.error || "the broker turned this down");
        } else {
          // The token has done its job; there is no reason to keep it readable.
          maskToken();
        }
      })
      .catch((error) => showStatus("the bridge did not connect: " + error));
  };

  bridgeLeave.onclick = () => postBridge({ disconnect: true }).catch(() => {});

  // A token pasted from a terminal is easy to get wrong by one character, so the
  // field stays masked but can be looked at while it is being typed.
  const reveal = document.getElementById("bridge-reveal");

  function paintReveal() {
    const shown = bridgeToken.type === "text";

    reveal.textContent = shown ? "Hide" : "Show";
    reveal.setAttribute("aria-pressed", shown ? "true" : "false");
    reveal.title = shown ? "Hide the token" : "Show the token";
  }

  reveal.onclick = () => {
    bridgeToken.type = bridgeToken.type === "text" ? "password" : "text";
    paintReveal();
  };

  function maskToken() {
    bridgeToken.type = "password";
    paintReveal();
  }

  paintReveal();
  lockBox.onchange = () => postBridge({ locked: lockBox.checked }).catch(() => {});

  // The name goes out when the field is left or entered, not on every keystroke.
  function sendName() {
    const name = bridgeName.value.trim();

    if (!name || name === bridgeState.name || name === askedName) return;

    askedName = name;
    postBridge({ name }).catch(() => {});
  }

  bridgeName.onblur = sendName;
  bridgeName.onkeydown = (event) => {
    if (event.key === "Enter") {
      sendName();
      bridgeName.blur();
    }
  };

  bridgeAsk.querySelector(".yes").onclick = () => postBridge({ accept: true });
  bridgeAsk.querySelector(".no").onclick = () => postBridge({ reject: true });

  paintBridge();
  pollBridge();
  setInterval(pollBridge, 1000);
})();
