  // Part thirteen: the About panel, and the crates the build is made of.
  const aboutToggle = document.getElementById("about-toggle");
  const aboutList = document.getElementById("about-list");
  const aboutVersion = document.getElementById("about-version");
  let aboutLoaded = false;

  function paintAbout(entry) {
    const item = document.createElement("li");

    item.textContent = entry.name + " " + entry.version;

    const license = document.createElement("span");
    license.className = "about-license";
    license.textContent = entry.license;
    item.append(license);

    if (entry.repository) {
      const link = document.createElement("a");
      link.href = entry.repository;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = "source";
      item.append(link);
    }

    return item;
  }

  aboutToggle.onclick = async () => {
    const open = aboutList.hidden;

    aboutList.hidden = !open;
    aboutToggle.setAttribute("aria-expanded", String(open));

    if (!open || aboutLoaded) return;

    aboutLoaded = true;

    try {
      const about = await (await fetch("/about")).json();

      aboutVersion.textContent = "I Am Patch " + about.version + " · " + about.license;

      for (const entry of about.crates) {
        aboutList.append(paintAbout(entry));
      }
    } catch (error) {
      aboutVersion.textContent = "the About data could not be loaded: " + error;
    }
  };
