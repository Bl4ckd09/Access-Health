// Static-demo shim: serves /api/* from captured JSON. Must load before app.js.
(function () {
  const realFetch = window.fetch.bind(window);
  let presets = [];
  const presetsReady = realFetch("data/presets.json").then((r) => r.json()).then((p) => { presets = p; });

  function nearest(lat, lon) {
    let best = null, bd = Infinity;
    presets.forEach((p) => {
      const d = (p.lat - lat) ** 2 + ((p.lon - lon) * Math.cos(lat * Math.PI / 180)) ** 2;
      if (d < bd) { bd = d; best = p; }
    });
    return best;
  }

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : input.url;
    const path = url.replace(location.origin, "");
    const method = ((init && init.method) || "GET").toUpperCase();
    if (path === "/api/smb/exposure" && method === "POST") {
      await presetsReady;
      const b = JSON.parse(init.body);
      const p = nearest(b.lat, b.lon);
      window.__demoSnap = p;
      return realFetch(`data/exposure/${p.id}.json`);
    }
    if (path.startsWith("/api/")) return realFetch("data/" + path.slice(5).split("?")[0] + ".json");
    if (path.startsWith("/thumbs/")) return realFetch(path.slice(1));
    return realFetch(input, init);
  };

  window.addEventListener("DOMContentLoaded", async () => {
    // banner
    let meta = { captured: "an earlier date", incidents_empty: false };
    try { meta = await (await realFetch("data/meta.json")).json(); } catch (e) {}
    const bar = document.createElement("div");
    bar.style.cssText = "position:fixed;bottom:0;left:0;right:0;z-index:99999;background:#10151c;color:#dbe6f2;" +
      "font:13px/1.4 system-ui,sans-serif;padding:6px 12px;text-align:center;border-top:1px solid #2a3544";
    bar.innerHTML = `Demo with data captured on ${meta.captured}. The live version watches TfL cameras in real time. ` +
      (meta.incidents_empty ? "Camera classification is off in this demo. " : "") +
      `<a href="https://github.com/Bl4ckd09/Access-Health" target="_blank" rel="noopener" style="color:#4ea1ff">GitHub</a> · ` +
      `Click a marker to see how access to that high street is affected.`;
    document.body.appendChild(bar);

    // preset markers + click snapping (app.js's `map` is a top-level const in a classic script)
    await presetsReady;
    if (typeof map === "undefined") return;
    // Bounds must match ZONE1 in scripts/build_demo.py.
    map.fitBounds([[51.488, -0.200], [51.534, -0.068]], { padding: [16, 16] });
    presets.forEach((p) => {
      L.marker([p.lat, p.lon], { title: p.name })
        .addTo(map).bindTooltip(p.name, { direction: "top" })
        .on("click", (e) => { L.DomEvent.stopPropagation(e); runExposure(p.lat, p.lon); });
    });
  });
})();
