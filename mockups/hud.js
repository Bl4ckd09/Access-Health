// Shared mockup logic. Theme colours come from CSS custom properties on <body>.
const ZONE1 = [[51.488, -0.200], [51.534, -0.068]]; // same box as ZONE1 in scripts/build_demo.py
const SAMPLE = [ // sample incidents for the mockup only
  { i: 0, label: "collision", conf: 0.91, ago: 3 },
  { i: 17, label: "roadworks", conf: 0.88, ago: 7 },
  { i: 33, label: "congestion", conf: 0.79, ago: 2 },
  { i: 58, label: "obstruction", conf: 0.72, ago: 11 },
  { i: 90, label: "roadworks", conf: 0.84, ago: 16 },
  { i: 121, label: "congestion", conf: 0.81, ago: 5 },
];
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
const colourFor = (label) => css(`--${label}`) || css("--ink");

const map = L.map("map", { zoomControl: true, attributionControl: true }).fitBounds(ZONE1, { padding: [12, 12] });
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
  attribution: "Tiles &copy; Esri", maxZoom: 16,
}).addTo(map);

const list = document.getElementById("incidents");
const detail = document.getElementById("detail");

function show(cam, inc) {
  const label = inc ? inc.label : "clear";
  detail.hidden = false;
  detail.innerHTML = `
    <button class="close" aria-label="Close camera details">×</button>
    <h2>${cam.name}</h2>
    <p class="label" style="--c:${colourFor(label)}">${label[0].toUpperCase() + label.slice(1)}</p>
    <p class="meta">${inc ? `Confidence ${Math.round(inc.conf * 100)}%, ${inc.ago} min ago` : "No incident in the latest frame"}</p>
    <figure class="frame" aria-label="Live frame with people and number plates blurred">
      <span class="redact" style="left:18%;top:52%;width:9%;height:26%"></span>
      <span class="redact" style="left:61%;top:66%;width:14%;height:7%"></span>
      <figcaption>Live frame, blurred. Not stored.</figcaption>
    </figure>`;
  detail.querySelector(".close").onclick = () => { detail.hidden = true; };
  detail.querySelector(".close").focus();
}

fetch("../demo/data/cameras.json").then((r) => r.json()).then((cams) => {
  const byIdx = new Map(SAMPLE.map((s) => [s.i, s]));
  cams.forEach((cam, i) => {
    const inc = byIdx.get(i);
    const m = inc
      ? L.circleMarker([cam.lat, cam.lon], { radius: 9, weight: 3, color: css("--ring") || colourFor(inc.label), fillColor: colourFor(inc.label), fillOpacity: 1 })
      : L.circleMarker([cam.lat, cam.lon], { radius: 3.5, weight: 0, fillColor: css("--clear"), fillOpacity: 0.9 });
    m.bindTooltip(cam.name).on("click", () => show(cam, inc)).addTo(map);
  });
  document.getElementById("count").textContent = `${cams.length} cameras`;
  SAMPLE.sort((a, b) => a.ago - b.ago).forEach((s) => {
    const cam = cams[s.i];
    const li = document.createElement("li");
    li.innerHTML = `<button style="--c:${colourFor(s.label)}"><span class="dot"></span><span><strong>${s.label[0].toUpperCase() + s.label.slice(1)}</strong><br>${cam.name}</span><span class="ago">${s.ago} min</span></button>`;
    li.querySelector("button").onclick = () => { map.setView([cam.lat, cam.lon], 16); show(cam, s); };
    list.appendChild(li);
  });
});
