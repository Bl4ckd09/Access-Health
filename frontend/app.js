// Access Health HUD: Zone 1 cameras, live incident labels, blurred frames on demand.
const AREA = [[51.450, -0.270], [51.572, 0.005]]; // Zones 1-2, matches AEGIS_BBOX in modal_api.py
const POLL_MS = 30_000;
const LABELS = {
  collision: "Collision", lane_blocked: "Lane blocked", emergency: "Emergency on scene",
  hazard: "Flooding or hazard", standstill: "Standstill traffic", roadworks: "Roadworks",
  obscured: "Camera unclear", clear: "Clear",
};

const css = (n) => getComputedStyle(document.body).getPropertyValue(`--${n}`).trim();
const small = matchMedia("(max-width: 760px)").matches;
// On narrow screens the map sits above the list: let wheel and one-finger swipes scroll the page.
// Zoom there with the +/- buttons or a pinch.
const map = L.map("map", { zoomSnap: 0.25, scrollWheelZoom: !small, dragging: !small }).fitBounds(AREA, { padding: small ? [0, 0] : [12, 12] });
// Basemap: OpenStreetMap by default (light-use tile policy suits a portfolio demo); ?tiles=street for Esri.
const TILES = {
  street: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
           "Tiles &copy; Esri &middot; Cameras &copy; TfL"],
  osm: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "&copy; OpenStreetMap contributors &middot; Cameras &copy; TfL"],
};
const [tileUrl, tileAttr] = TILES[new URLSearchParams(location.search).get("tiles")] || TILES.osm;
L.tileLayer(tileUrl, { attribution: tileAttr, maxZoom: 19 }).addTo(map);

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
// "Seen first on camera": TfL's feed has not logged it yet, or logged it after the camera saw it.
function lead(x) {
  if (!x.matched_disruption_id) return "Not in TfL feed yet";
  if (x.lead_time_seconds > 60) return `Seen ${Math.round(x.lead_time_seconds / 60)} min before TfL`;
  return "";
}
// "ongoing 3 h" from first_seen; omitted when the incident is new (under 15 min).
function ongoing(x) {
  if (!x.first_seen) return "";
  const m = Math.round((Date.now() - new Date(x.first_seen)) / 60000);
  if (m < 15) return "";
  return m < 120 ? `ongoing ${m} min` : `ongoing ${Math.round(m / 60)} h`;
}
const checked = (x) => (x.rechecking ? "re-checking…" : `checked ${ago(x.last_checked || x.detected_at)}`);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function styleFor(cat) {
  const incident = cat && cat !== "clear" && cat !== "obscured";
  return incident
    ? { radius: small ? 7 : 9, weight: small ? 2 : 3, color: "#fff", fillColor: css(cat), fillOpacity: 1 }
    : { radius: small ? 2 : 3.5, weight: 0, fillColor: css(cat || "clear"), fillOpacity: small ? 0.6 : 0.9 };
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
    <p class="meta">${inc ? [`Confidence ${Math.round(inc.confidence * 100)}%`, ongoing(inc), checked(inc)].filter(Boolean).join(" · ") : states[id] ? "No incident in the latest check" : "Not checked yet"}</p>
    <figure class="frame"><span class="wait">Fetching and blurring the live frame…</span>
      <figcaption>Live frame, blurred. Not stored.</figcaption></figure>
    ${inc && lead(inc) ? `<p class="lead">${lead(inc)}</p>` : ""}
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

// Incidents are grouped by type, each group collapsed to one row with a count, so the
// list stays short and "How it works" is visible without scrolling. Open groups stay open
// across the 30 s refresh.
const openGroups = new Set();

function renderList() {
  const ul = $("incidents");
  if (!incidents.length) {
    ul.innerHTML = `<li><p class="empty">No incidents right now. Roads in view look clear.</p></li>`;
    return;
  }
  const groups = Object.keys(LABELS)
    .map((cat) => [cat, incidents.filter((x) => x.category === cat)])
    .filter(([, xs]) => xs.length);
  ul.innerHTML = groups.map(([cat, xs]) => `
    <li><details data-cat="${cat}" ${openGroups.has(cat) ? "open" : ""} style="--c:var(--${cat})">
      <summary><span class="bar"></span><strong>${LABELS[cat]}</strong><span class="count">${xs.length}</span></summary>
      <ul class="group">${xs.map((x) => `
        <li><button data-id="${esc(x.camera_id)}" class="${x.rechecking ? "stale" : ""}">
          <span>${esc(x.common_name)}${lead(x) && !x.rechecking ? `<br><em class="lead">${lead(x)}</em>` : ""}</span>
          <span class="ago">${[ongoing(x), checked(x)].filter(Boolean).join("<br>")}</span>
        </button></li>`).join("")}
      </ul>
    </details></li>`).join("");
  ul.querySelectorAll("details").forEach((d) => {
    d.addEventListener("toggle", () => (d.open ? openGroups.add(d.dataset.cat) : openGroups.delete(d.dataset.cat)));
  });
  ul.querySelectorAll("button[data-id]").forEach((b) => {
    b.onclick = () => {
      const c = cameras.get(b.dataset.id);
      if (c) map.setView([c.lat, c.lon], 16);
      showDetail(b.dataset.id);
    };
  });
}

async function refresh() {
  try {
    const [st, inc, health, insight] = await Promise.all([
      getJSON("/api/states"), getJSON("/api/incidents"), getJSON("/api/health"),
      getJSON("/api/insight").catch(() => null)]);
    states = st;
    incidents = inc.filter((x) => cameras.has(x.camera_id));
    for (const [id, m] of markers) m.setStyle(styleFor(states[id]));
    renderList();
    const mins = Math.round(health.fresh_window_s / 60);
    $("status").textContent = health.calls_today >= health.daily_cap
      ? "Daily AI budget reached. Showing the last results."
      : health.fresh
        ? `${health.cameras_monitored} cameras · ${health.fresh} checked in the last ${mins} min`
        : health.last_scan_at
          ? `${health.cameras_monitored} cameras · showing results from ${ago(health.last_scan_at)}, refreshing now`
          : `${health.cameras_monitored} cameras · first check under way`;
    const ahead = insight?.not_in_feed || 0;
    const best = insight?.best_lead;
    $("headline").hidden = !(ahead || best);
    $("headline").textContent = [
      ahead ? `${ahead} incident${ahead === 1 ? "" : "s"} seen on camera that TfL hasn't logged yet.` : "",
      best ? `Best lead: ${Math.round(best.lead_time_seconds / 60)} min before TfL at ${best.common_name}.` : "",
    ].filter(Boolean).join(" ");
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
