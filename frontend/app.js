// Access Health HUD: Zone 1 cameras, live incident labels, blurred frames on demand.
const ZONE1 = [[51.488, -0.200], [51.534, -0.068]]; // matches AEGIS_BBOX in modal_api.py
const POLL_MS = 30_000;
const LABELS = {
  accident: "Accident", hazard: "Hazard", congestion: "Congestion",
  stalled_vehicle: "Stalled vehicle", obscured: "Camera unclear", clear: "Clear",
};

const css = (n) => getComputedStyle(document.body).getPropertyValue(`--${n}`).trim();
const map = L.map("map").fitBounds(ZONE1, { padding: [12, 12] });
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
  attribution: "Tiles &copy; Esri &middot; Cameras &copy; TfL", maxZoom: 16,
}).addTo(map);

const $ = (id) => document.getElementById(id);
const markers = new Map(); // camera id -> circle marker
let cameras = new Map();   // camera id -> camera
let states = {};           // camera id -> category
let incidents = [];

$("legend").innerHTML = Object.entries(LABELS)
  .map(([k, v]) => `<li style="--c:var(--${k})">${v}</li>`).join("");

const ago = (iso) => {
  if (!iso) return "";
  const m = Math.max(0, Math.round((Date.now() - new Date(iso)) / 60000));
  return m < 1 ? "just now" : `${m} min ago`;
};
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function styleFor(cat) {
  const incident = cat && cat !== "clear" && cat !== "obscured";
  return incident
    ? { radius: 9, weight: 3, color: "#fff", fillColor: css(cat), fillOpacity: 1 }
    : { radius: 3.5, weight: 0, fillColor: css(cat || "clear"), fillOpacity: 0.9 };
}

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} ${r.status}`);
  return r.json();
}

async function showDetail(id) {
  const cam = cameras.get(id);
  if (!cam) return;
  const inc = incidents.find((x) => x.camera_id === id);
  const cat = inc?.category || states[id] || "clear";
  const d = $("detail");
  d.hidden = false;
  d.innerHTML = `
    <button class="close" aria-label="Close camera details">×</button>
    <h2>${esc(cam.name)}</h2>
    <p class="label" style="--c:var(--${cat})">${LABELS[cat] || cat}</p>
    <p class="meta">${inc ? `Confidence ${Math.round(inc.confidence * 100)}%, ${ago(inc.detected_at)}` : states[id] ? "No incident in the latest check" : "Not checked yet"}</p>
    <figure class="frame"><span class="wait">Fetching and blurring the live frame…</span>
      <figcaption>Live frame, blurred. Not stored.</figcaption></figure>
    ${inc?.description ? `<p class="why">${esc(inc.description)}</p>` : ""}`;
  d.querySelector(".close").onclick = () => { d.hidden = true; markers.get(id)?.getElement()?.focus?.(); };
  d.querySelector(".close").focus();
  try {
    const r = await fetch(`/api/frame/${encodeURIComponent(id)}`, { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const n = r.headers.get("X-Blurred-Regions");
    const url = URL.createObjectURL(await r.blob());
    const fig = d.querySelector(".frame");
    fig.querySelector(".wait").remove();
    fig.insertAdjacentHTML("afterbegin", `<img alt="Live view from ${esc(cam.name)}, with detected people and number plates blurred">`);
    const img = fig.querySelector("img");
    img.onload = () => URL.revokeObjectURL(url);
    img.src = url;
    if (n !== null) fig.querySelector("figcaption").textContent = `Live frame, ${n} area${n === "1" ? "" : "s"} blurred. Not stored.`;
  } catch {
    const w = d.querySelector(".wait");
    if (w) w.textContent = "This camera's frame is not available right now.";
  }
}

function renderList() {
  const ul = $("incidents");
  if (!incidents.length) {
    ul.innerHTML = `<li><p class="empty">No incidents right now. Roads in view look clear.</p></li>`;
    return;
  }
  ul.innerHTML = incidents.map((x) => `
    <li><button data-id="${esc(x.camera_id)}" style="--c:var(--${x.category})">
      <span class="bar"></span>
      <span><strong>${LABELS[x.category] || x.category}</strong><br>${esc(x.common_name)}</span>
      <span class="ago">${ago(x.detected_at)}</span>
    </button></li>`).join("");
  ul.querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      const c = cameras.get(b.dataset.id);
      if (c) map.setView([c.lat, c.lon], 16);
      showDetail(b.dataset.id);
    };
  });
}

async function refresh() {
  try {
    const [st, inc, health] = await Promise.all([getJSON("/api/states"), getJSON("/api/incidents"), getJSON("/api/health")]);
    states = st;
    incidents = inc.filter((x) => cameras.has(x.camera_id));
    for (const [id, m] of markers) m.setStyle(styleFor(states[id]));
    renderList();
    $("status").textContent = `${health.scanned} of ${health.cameras_monitored} cameras checked`;
  } catch {
    $("status").textContent = "Waking up the server…";
  }
}

async function start() {
  try {
    const cams = await getJSON("/api/cameras");
    cameras = new Map(cams.map((c) => [c.id, c]));
    for (const c of cams) {
      const m = L.circleMarker([c.lat, c.lon], styleFor())
        .bindTooltip(c.name)
        .on("click", () => showDetail(c.id))
        .addTo(map);
      markers.set(c.id, m);
    }
  } catch {
    $("status").textContent = "Waking up the server, retrying…";
    setTimeout(start, 5000);
    return;
  }
  refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
}

start();
