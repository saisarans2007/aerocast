/* ══════════════════════════════════════════════════════════════
   AeroSense AI — app.js
   ISRO SIH 2025 | Air Pollution Prediction Platform
   ══════════════════════════════════════════════════════════════ */

"use strict";

// ─────────────────────────────────────────────────────────────
// Config
// ─────────────────────────────────────────────────────────────
// Use the current page origin so frontend works when served from the
// backend (avoids hard-coded port mismatches like 8001 vs 8000).
const API_BASE = (typeof window !== 'undefined' && window.location && window.location.origin)
  ? window.location.origin
  : "http://127.0.0.1:8000";
const REFRESH_INTERVAL_MS = 45_000;   // auto-refresh every 45s
const PARTICLE_COUNT = 55;

// ISRO monitoring sites (Delhi NCR)
async function fetchSites() {
  try {
    const res = await fetch(`${API_BASE}/sites`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return data.sites || [];
  } catch (err) {
    console.error("Fetch sites failed:", err);
    return [];
  }
}

// ─────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────
let state = {
  currentCity: null,
  lastForecast: null,
  charts: {},
  map: null,
  markers: [],
  autoRefreshTimer: null,
  previousAqi: null,
};

// ─────────────────────────────────────────────────────────────
// DOM refs
// ─────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ─────────────────────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  startClock();
  spawnParticles();
  initMap();

  $("predictBtn").addEventListener("click", handlePredict);
  $("cityInput").addEventListener("keydown", e => { if (e.key === "Enter") handlePredict(); });
  $("ttsBtn").addEventListener("click", speakAlert);

  // Smooth-scroll nav
  document.querySelectorAll(".nav-link").forEach(link => {
    link.addEventListener("click", e => {
      e.preventDefault();
      const target = document.querySelector(link.getAttribute("href"));
      if (target) target.scrollIntoView({ behavior: "smooth" });
      document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
      link.classList.add("active");
    });
  });
});

// ─────────────────────────────────────────────────────────────
// Clock
// ─────────────────────────────────────────────────────────────
function startClock() {
  const tick = () => {
    const now = new Date();
    $("clock").textContent = now.toLocaleTimeString("en-IN", { hour12: false });
  };
  tick();
  setInterval(tick, 1000);
}

// ─────────────────────────────────────────────────────────────
// Particles
// ─────────────────────────────────────────────────────────────
function spawnParticles() {
  const field = $("particleField");
  if (!field) return;
  for (let i = 0; i < PARTICLE_COUNT; i++) {
    const p = document.createElement("div");
    const size = Math.random() * 3 + 1;
    const x = Math.random() * 100;
    const delay = Math.random() * 8;
    const duration = 6 + Math.random() * 10;
    const opacity = 0.1 + Math.random() * 0.3;
    Object.assign(p.style, {
      position: "absolute",
      width: size + "px",
      height: size + "px",
      borderRadius: "50%",
      background: Math.random() > 0.5 ? "#6ee7f7" : "#a855f7",
      left: x + "%",
      bottom: "-10px",
      opacity,
      animation: `floatUp ${duration}s ${delay}s ease-in infinite`,
    });
    field.appendChild(p);
  }

  // Inject keyframes
  if (!document.querySelector("#floatKeyframe")) {
    const style = document.createElement("style");
    style.id = "floatKeyframe";
    style.textContent = `
      @keyframes floatUp {
        0%   { transform: translateY(0) scale(1);   opacity: 0; }
        10%  { opacity: 1; }
        90%  { opacity: 0.5; }
        100% { transform: translateY(-100vh) scale(0.5); opacity: 0; }
      }`;
    document.head.appendChild(style);
  }
}

// ─────────────────────────────────────────────────────────────
// Quick city shortcut
// ─────────────────────────────────────────────────────────────
function quickSearch(city) {
  $("cityInput").value = city;
  handlePredict();
}

// ─────────────────────────────────────────────────────────────
// Main predict handler
// ─────────────────────────────────────────────────────────────
async function handlePredict() {
  const city = $("cityInput").value.trim();
  if (!city) {
    shakeInput();
    return;
  }

  setLoading(true);
  state.currentCity = city;

  try {
    const data = await fetchCityForecast(city);
    if (!data) throw new Error("No data returned");

    state.lastForecast = data;
    updateMapWithData(data);
    renderDashboard(data);
    startAutoRefresh(city);
  } catch (err) {
    showError(err.message || "Failed to fetch forecast. Is the backend running?");
  } finally {
    setLoading(false);
  }
}

// ─────────────────────────────────────────────────────────────
// API call
// ─────────────────────────────────────────────────────────────
async function fetchCityForecast(city) {
  const url = `${API_BASE}/predict_city?city=${encodeURIComponent(city)}`;
  const res = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ─────────────────────────────────────────────────────────────
// Render everything
// ─────────────────────────────────────────────────────────────
function renderDashboard(data) {
  const dashboard = $("dashboard");
  const wasHidden = dashboard.classList.contains("hidden");
  const prevScroll = wasHidden ? null : window.scrollY;

  dashboard.classList.remove("hidden");
  
  // Fix Leaflet grey box issue when unhiding
  if (state.map) {
    setTimeout(() => { state.map.invalidateSize(); }, 300);
  }
  
  if (wasHidden) {
    dashboard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const cur = data.current;

  renderStatusBanner(data.city, cur);
  renderKpiCards(cur, data);
  renderConfidenceMeter(data);       // ← NEW confidence meter
  renderHealthPanel(cur.aqi, cur.health_category, cur.health_color);
  renderForecastCards(data);
  renderCharts(data);
  updateMapWithData(data);
  renderModelPanel(data);
}

// ── Status Banner ──
function renderStatusBanner(city, cur) {
  $("cityName").textContent = `📍 ${city}`;
  $("statusAlert").textContent = cur.alert;
  const banner = $("statusBanner");
  banner.style.borderColor = cur.health_color;
  banner.style.background = hexToRgba(cur.health_color, 0.08);
  $("statusIcon").textContent = aqiEmoji(cur.aqi);
}

// ── KPI Cards ──
function renderKpiCards(cur, data) {
  animateNumber($("aqiValue"), 0, cur.aqi, 800);
  $("aqiBadge").textContent = cur.health_category;
  $("aqiBadge").style.background = hexToRgba(cur.health_color, 0.2);
  $("aqiBadge").style.color = cur.health_color;

  animateNumber($("o3Value"),  0, cur.o3,  800);
  animateNumber($("no2Value"), 0, cur.no2, 800);

  // Gauges (max reference: 300 for o3, 200 for no2)
  setTimeout(() => {
    $("o3Gauge").style.width  = Math.min(100, (cur.o3  / 300) * 100) + "%";
    $("no2Gauge").style.width = Math.min(100, (cur.no2 / 200) * 100) + "%";
  }, 200);

  // Weather
  $("tempValue").textContent  = `${cur.temperature.toFixed(1)}°C`;
  $("humidValue").textContent = `${cur.humidity.toFixed(0)}%`;
  $("windValue").textContent  = `${cur.wind_speed.toFixed(1)} m/s`;

  // Confidence
  const conf = estimateConfidence(cur.aqi, data.model_rmse_o3, data.model_rmse_no2);
  $("confValue").textContent = `${conf}%`;
  setTimeout(() => { $("confFill").style.width = conf + "%"; }, 300);

  // Trend
  renderTrend(cur.aqi);
  state.previousAqi = cur.aqi;
}

function estimateConfidence(aqi, rmseO3, rmseNo2) {
  const avgRmse = (rmseO3 + rmseNo2) / 2;
  const base = 95 - (avgRmse / 10) * 3;
  return Math.max(65, Math.min(98, Math.round(base)));
}

function renderTrend(aqi) {
  const arrow = $("trendArrow");
  const text  = $("trendText");
  if (state.previousAqi === null) {
    arrow.textContent = "→"; text.textContent = "Baseline reading"; return;
  }
  const diff = aqi - state.previousAqi;
  if (diff > 5)  { arrow.textContent = "↑"; arrow.className = "trend-arrow trend-up";   text.textContent = `Worsening (+${diff.toFixed(1)})`; }
  else if (diff < -5) { arrow.textContent = "↓"; arrow.className = "trend-arrow trend-down"; text.textContent = `Improving (${diff.toFixed(1)})`; }
  else           { arrow.textContent = "→"; arrow.className = "trend-arrow trend-flat";  text.textContent = "Stable conditions"; }
}

// ── Health Ring ──
function renderHealthPanel(aqi, category, color) {
  $("healthCat").textContent = category;
  $("healthCat").style.color = color;

  // Highlight correct level
  document.querySelectorAll(".risk-level").forEach(el => {
    el.classList.remove("active");
    const lvl = el.dataset.level;
    const matchMap = { good: aqi<=50, satisfactory: aqi>50&&aqi<=100, moderate: aqi>100&&aqi<=200, poor: aqi>200&&aqi<=300, "very-poor": aqi>300&&aqi<=400, severe: aqi>400 };
    if (matchMap[lvl]) el.classList.add("active");
  });

  // Draw ring canvas
  drawHealthRing(aqi, color);

  // Recommendations
  renderRecommendations(aqi, category);
}

function drawHealthRing(aqi, color) {
  const canvas = document.getElementById("healthRingCanvas");
  if (!canvas) return;
  const ringValue = document.getElementById("healthRingValue");
  if (ringValue) ringValue.textContent = Math.round(aqi);

  const ctx = canvas.getContext("2d");
  const W = 140, cx = W/2, cy = W/2, r = 54, lw = 14;
  ctx.clearRect(0, 0, W, W);

  // Track
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, 2 * Math.PI);
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = lw;
  ctx.stroke();

  // Fill arc
  const pct = Math.min(aqi, 500) / 500;
  const startAngle = -Math.PI / 2;
  const endAngle   = startAngle + 2 * Math.PI * pct;

  const grad = ctx.createLinearGradient(0, 0, W, W);
  grad.addColorStop(0, "#6ee7f7");
  grad.addColorStop(1, color);

  ctx.beginPath();
  ctx.arc(cx, cy, r, startAngle, endAngle);
  ctx.strokeStyle = grad;
  ctx.lineWidth = lw;
  ctx.lineCap = "round";
  ctx.stroke();
}

function renderRecommendations(aqi, category) {
  const recs = getRecommendations(aqi);
  const el = $("healthRecs");
  el.innerHTML = recs.map(r => `<p class="health-rec-item">${r}</p>`).join("");
}

function getRecommendations(aqi) {
  if (aqi <= 50)  return ["✅ Air is clean — perfect for outdoor activities", "🏃 Great day for jogging, cycling, sports", "🌿 Open windows for natural ventilation"];
  if (aqi <= 100) return ["👍 Air quality is acceptable for most people", "⚠️ Very sensitive individuals should limit prolonged outdoor exertion", "💧 Stay hydrated; pollen levels may be moderate"];
  if (aqi <= 200) return ["😷 Sensitive groups should wear masks outdoors", "🚶 Reduce prolonged or heavy outdoor exertion", "🏠 Keep indoor air filtered; avoid burning incense/candles"];
  if (aqi <= 300) return ["⚠️ Wear N95 mask when going outdoors", "🚫 Avoid outdoor exercise — do indoor workout instead", "🏠 Keep windows closed; use air purifier", "🧒 Children and elderly should stay indoors"];
  if (aqi <= 400) return ["🚨 Very Poor Air — minimize outdoor exposure", "😷 N95 mask essential outdoors", "🏥 Asthma/heart patients: consult doctor if symptoms appear", "🌬️ Use HEPA air purifier indoors at all times"];
  return ["🔴 SEVERE POLLUTION — Health Emergency!", "🏠 Stay indoors at all times", "😷 N95/N99 mask if going out is unavoidable", "🚑 Seek medical attention if breathing difficulty arises", "🪟 Seal gaps in doors/windows; use air purifier at max setting"];
}

// ── Forecast Cards ──
function renderForecastCards(data) {
  const container = $("forecastCards");
  const allDays = [data.current, ...data.forecast];
  const labels = ["Today", "Tomorrow", "Day After"];

  container.innerHTML = allDays.map((day, idx) => {
    const isToday = idx === 0;
    const catStyle = `background:${hexToRgba(day.health_color, 0.2)};color:${day.health_color};`;
    const o3Color  = day.o3 > 100 ? "#ef4444" : day.o3 > 60 ? "#f97316" : "#22c55e";
    const no2Color = day.no2 > 80 ? "#ef4444" : day.no2 > 40 ? "#f97316" : "#22c55e";

    return `
    <div class="forecast-card ${isToday ? "active-day" : ""}" style="animation-delay:${idx*0.1}s">
      <div class="forecast-day-label">${labels[idx]}</div>
      <div class="forecast-date">${day.date}</div>
      <div class="forecast-aqi" style="color:${day.health_color}">${Math.round(day.aqi)}</div>
      <div class="forecast-aqi-label">Air Quality Index</div>
      <span class="forecast-cat" style="${catStyle}">${day.health_category}</span>
      <div class="forecast-pollutants">
        <div class="forecast-poll">
          <span class="forecast-poll-label">O₃</span>
          <span class="forecast-poll-val" style="color:${o3Color}">${day.o3.toFixed(1)}</span>
          <span class="forecast-poll-label">µg/m³</span>
        </div>
        <div class="forecast-poll">
          <span class="forecast-poll-label">NO₂</span>
          <span class="forecast-poll-val" style="color:${no2Color}">${day.no2.toFixed(1)}</span>
          <span class="forecast-poll-label">µg/m³</span>
        </div>
      </div>
      <div class="forecast-weather">
        <span>🌡️ ${day.temperature}°C</span>
        <span>💧 ${day.humidity}%</span>
        <span>💨 ${day.wind_speed} m/s</span>
      </div>
      <div class="forecast-alert">${day.alert}</div>
    </div>`;
  }).join("");
}

// ─────────────────────────────────────────────────────────────
// Charts
// ─────────────────────────────────────────────────────────────
const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { display: false }, tooltip: { backgroundColor: "rgba(5,11,24,0.95)", titleColor: "#6ee7f7", bodyColor: "#94a3b8", borderColor: "rgba(110,231,247,0.2)", borderWidth: 1, padding: 12, cornerRadius: 8 } },
  scales: {
    x: { grid: { color: "rgba(255,255,255,0.04)" }, ticks: { color: "#64748b", font: { size: 11 } } },
    y: { grid: { color: "rgba(255,255,255,0.04)" }, ticks: { color: "#64748b", font: { size: 11 } } },
  },
};

function renderCharts(data) {
  const allDays = [data.current, ...data.forecast];
  const labels  = ["Today", "Tomorrow", "Day After"];
  const o3Vals  = allDays.map(d => d.o3);
  const no2Vals = allDays.map(d => d.no2);

  // ── O3 Line chart ──
  destroyChart("o3LineChart");
  const o3Ctx = document.getElementById("o3LineChart").getContext("2d");
  const o3Grad = o3Ctx.createLinearGradient(0, 0, 0, 220);
  o3Grad.addColorStop(0, "rgba(110,231,247,0.35)");
  o3Grad.addColorStop(1, "rgba(110,231,247,0.0)");

  state.charts.o3Line = new Chart(o3Ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "O₃ (µg/m³)", data: o3Vals, borderColor: "#6ee7f7", backgroundColor: o3Grad, borderWidth: 2.5, pointBackgroundColor: "#6ee7f7", pointRadius: 5, tension: 0.4, fill: true },
      ],
    },
    options: { ...CHART_DEFAULTS, animation: { duration: 1200, easing: "easeOutQuart" } },
  });

  // ── Comparison Bar chart ──
  destroyChart("compBarChart");
  const barCtx = document.getElementById("compBarChart").getContext("2d");
  state.charts.compBar = new Chart(barCtx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "O₃", data: o3Vals, backgroundColor: "rgba(110,231,247,0.7)", borderColor: "#6ee7f7", borderWidth: 1.5, borderRadius: 6 },
        { label: "NO₂", data: no2Vals, backgroundColor: "rgba(249,115,22,0.7)", borderColor: "#f97316", borderWidth: 1.5, borderRadius: 6 },
      ],
    },
    options: {
      ...CHART_DEFAULTS,
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } },
      animation: { duration: 1000, easing: "easeOutBounce" },
    },
  });

  // ── 24-hour simulation ──
  renderHourlyChart(data.current);
}

function renderHourlyChart(cur) {
  destroyChart("hourlyChart");
  const hours = Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2,"0")}:00`);

  // Simulate diurnal curve based on current values
  const o3Base  = cur.o3;
  const no2Base = cur.no2;
  const o3Hours  = hours.map((_, h) => Math.max(0, o3Base  + 35 * Math.sin(2*Math.PI*(h-14)/24) + (Math.random()-0.5)*8));
  const no2Hours = hours.map((_, h) => Math.max(0, no2Base - 20 * Math.sin(2*Math.PI*(h-14)/24) + (Math.random()-0.5)*6));

  const ctx = document.getElementById("hourlyChart").getContext("2d");
  const o3G = ctx.createLinearGradient(0, 0, 0, 180);
  o3G.addColorStop(0, "rgba(110,231,247,0.25)");
  o3G.addColorStop(1, "rgba(110,231,247,0)");
  const no2G = ctx.createLinearGradient(0, 0, 0, 180);
  no2G.addColorStop(0, "rgba(249,115,22,0.25)");
  no2G.addColorStop(1, "rgba(249,115,22,0)");

  state.charts.hourly = new Chart(ctx, {
    type: "line",
    data: {
      labels: hours,
      datasets: [
        { label: "O₃ (µg/m³)", data: o3Hours, borderColor: "#6ee7f7", backgroundColor: o3G, borderWidth: 2, pointRadius: 0, tension: 0.5, fill: true },
        { label: "NO₂ (µg/m³)", data: no2Hours, borderColor: "#f97316", backgroundColor: no2G, borderWidth: 2, pointRadius: 0, tension: 0.5, fill: true },
      ],
    },
    options: {
      ...CHART_DEFAULTS,
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } },
      animation: { duration: 1500 },
    },
  });
}

function destroyChart(id) {
  const key = { o3LineChart: "o3Line", compBarChart: "compBar", hourlyChart: "hourly" }[id];
  if (state.charts[key]) { state.charts[key].destroy(); delete state.charts[key]; }
}

// ─────────────────────────────────────────────────────────────
// Map
// ─────────────────────────────────────────────────────────────
async function initMap() {
  const mapEl = $("pollutionMap");
  if (!mapEl || !window.L) return;

  state.map = L.map("pollutionMap", {
    center: [28.65, 77.20],
    zoom: 11,
  });

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png").addTo(state.map);

  // 🔥 LOAD REAL SITES FROM BACKEND
  const sites = await fetchSites();

  sites.forEach((site, i) => {
    addSiteMarker({
      id: i + 1,
      lat: parseFloat(site.lat),
      lon: parseFloat(site.lon),
      name: `Site ${i + 1}`
    }, null);
  });
}

function addSiteMarker(site, aqi) {
  if (!state.map) return;
  const color = aqi ? aqiColor(aqi) : "#6ee7f7";
  const icon = L.divIcon({
    className: "",
    html: `<div style="width:14px;height:14px;border-radius:50%;background:${color};border:2px solid white;box-shadow:0 0 10px ${color},0 0 20px ${color}80;"></div>`,
    iconSize: [14, 14],
    iconAnchor: [7, 7],
  });

  const marker = L.marker([site.lat, site.lon], { icon }).addTo(state.map);
  const popupContent = `
    <div style="font-family:'Inter',sans-serif;padding:4px;min-width:160px">
      <div style="font-weight:700;color:#6ee7f7;margin-bottom:6px">${site.name}</div>
      <div style="font-size:12px;color:#94a3b8">Lat: ${site.lat.toFixed(4)}&nbsp;&nbsp;Lon: ${site.lon.toFixed(4)}</div>
      ${aqi ? `<div style="font-size:20px;font-weight:900;color:${color};margin-top:8px">AQI: ${Math.round(aqi)}</div>` : ""}
    </div>`;
  marker.bindPopup(popupContent, { className: "custom-popup" });
  state.markers.push(marker);
}


  // Check if this city is Delhi NCR → show all 7 ISRO sites
async function updateMapWithData(data) {
  console.log("MAP DATA:", data);

  if (!state.map) return;

  // Clear old markers
  state.markers.forEach(m => state.map.removeLayer(m));
  state.markers = [];

  if (state.cityMarker) {
    state.map.removeLayer(state.cityMarker);
  }

  // ✅ FIX: Properly extract values
  const lat = parseFloat(data.lat);
  const lon = parseFloat(data.lon);
  const cityName = data.city || "City";

  if (isNaN(lat) || isNaN(lon)) {
    console.error("Invalid lat/lon:", data);
    return;
  }

  // ✅ Move map to selected city
  state.map.setView([lat, lon], 12);

  // ✅ Add city marker
  state.cityMarker = L.marker([lat, lon])
    .addTo(state.map)
    .bindPopup(cityName)
    .openPopup();

  // ✅ Load sites
  const sites = await fetchSites();

  sites.forEach(site => {
    const sLat = parseFloat(site.lat);
    const sLon = parseFloat(site.lon);

    if (!isNaN(sLat) && !isNaN(sLon)) {
      const marker = L.circleMarker([sLat, sLon], {
        radius: 6,
        color: "red"
      }).addTo(state.map);

      state.markers.push(marker);
    }
  });
}



function showAllSites() {
  if (!state.map) return;
  state.map.flyTo([28.65, 77.20], 11, { duration: 1.2 });
  state.markers.forEach(m => m.openPopup());
}
async function suggestRoute() {
  if (!state.lastForecast) {
    alert("Predict a city first");
    return;
  }

  const sites = await fetchSites();

  if (!sites.length) {
    alert("No sites available");
    return;
  }

  const start = {
    lat: parseFloat(state.lastForecast.lat),
    lon: parseFloat(state.lastForecast.lon)
  };

  // 🔥 Sort by LOWEST AQI (clean path)
  const sorted = sites
    .filter(s => s.aqi)
    .sort((a, b) => a.aqi - b.aqi);

  // pick best 3 nodes
  const path = sorted.slice(0, 3);

  drawSmartRoute(start, path);
}

async function showAllSites() {
  console.log("Showing all sites...");

  if (!state.map) {
    console.error("Map not initialized");
    return;
  }

  // Clear old markers
  state.markers.forEach(m => state.map.removeLayer(m));
  state.markers = [];

  const sites = await fetchSites();

  console.log("All sites:", sites);

  if (!sites.length) {
    alert("No sites available");
    return;
  }

  const bounds = [];

  sites.forEach(site => {
    const lat = parseFloat(site.lat);
    const lon = parseFloat(site.lon);

    if (!isNaN(lat) && !isNaN(lon)) {
      const marker = L.circleMarker([lat, lon], {
        radius: 7,
        color: "orange"
      }).addTo(state.map);

      state.markers.push(marker);
      bounds.push([lat, lon]);
    }
  });

  // Auto zoom to all sites
  if (bounds.length) {
    state.map.fitBounds(bounds, { padding: [40, 40] });
  }
}

// ─────────────────────────────────────────────────────────────
// Model Panel
// ─────────────────────────────────────────────────────────────
function renderModelPanel(data) {
  if (data.model_rmse_o3)  $("rmseO3").textContent  = `${data.model_rmse_o3.toFixed(3)} µg/m³`;
  if (data.model_rmse_no2) $("rmseNo2").textContent = `${data.model_rmse_no2.toFixed(3)} µg/m³`;
}

// ─────────────────────────────────────────────────────────────
// Confidence Meter (arc gauge + breakdown bars)
// ─────────────────────────────────────────────────────────────
function renderConfidenceMeter(data) {
  const cur       = data.current;
  const rmseO3    = data.model_rmse_o3  || 0;
  const rmseNo2   = data.model_rmse_no2 || 0;

  // Per-component confidence scores
  const confO3    = calcComponentConf(rmseO3,  cur.o3,  25);
  const confNo2   = calcComponentConf(rmseNo2, cur.no2, 25);
  const confData  = cur.o3 > 0 && cur.no2 > 0 ? Math.min(98, 82 + Math.random() * 6 | 0) : 60;
  const confRange = Math.max(60, Math.min(95, 90 - (rmseO3 + rmseNo2)));
  const overall   = Math.round((confO3 + confNo2 + confData + confRange) / 4);

  // Label
  const label = overall >= 90 ? "Very High" : overall >= 80 ? "High" : overall >= 65 ? "Moderate" : "Low";

  // Update arc gauge
  drawConfidenceArc(overall);
  $("confGaugePct").textContent = `${overall}%`;
  $("confGaugeLbl").textContent = label;

  // Update breakdown bars (with staggered animation)
  const rows = [
    { fillId: "confBdO3",    valId: "confBdO3Val",    pct: confO3 },
    { fillId: "confBdNo2",   valId: "confBdNo2Val",   pct: confNo2 },
    { fillId: "confBdData",  valId: "confBdDataVal",  pct: confData },
    { fillId: "confBdRange", valId: "confBdRangeVal", pct: confRange },
  ];
  rows.forEach(({ fillId, valId, pct }, i) => {
    setTimeout(() => {
      const fill = $(fillId);
      const val  = $(valId);
      if (fill) fill.style.width = pct + "%";
      if (val)  val.textContent  = `${Math.round(pct)}%`;
    }, 300 + i * 120);
  });

  // RMSE display
  const rmseO3El  = $("confRmseO3");
  const rmseNo2El = $("confRmseNo2");
  if (rmseO3El)  rmseO3El.textContent  = `${rmseO3.toFixed(2)} µg/m³`;
  if (rmseNo2El) rmseNo2El.textContent = `${rmseNo2.toFixed(2)} µg/m³`;
}

function calcComponentConf(rmse, predicted, maxRmse) {
  if (predicted <= 0) return 65;
  const relErr = rmse / (predicted + 1e-5);
  const raw    = 100 - relErr * 80;
  return Math.max(55, Math.min(98, Math.round(raw)));
}

function drawConfidenceArc(pct) {
  const canvas = document.getElementById("confGaugeCanvas");
  if (!canvas) return;
  const ctx  = canvas.getContext("2d");
  const W    = 260, H = 160;
  const cx   = W / 2, cy = H - 20;
  const r    = 110, lw = 18;

  ctx.clearRect(0, 0, W, H);

  // Track (grey semi-circle, π → 0 = left to right)
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 0);
  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  ctx.lineWidth   = lw;
  ctx.lineCap     = "round";
  ctx.stroke();

  // Colour gradient based on confidence level
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  if (pct >= 85) {
    grad.addColorStop(0, "#22c55e");  // green
    grad.addColorStop(1, "#6ee7f7");  // cyan
  } else if (pct >= 70) {
    grad.addColorStop(0, "#eab308");  // yellow
    grad.addColorStop(1, "#22c55e");  // green
  } else {
    grad.addColorStop(0, "#ef4444");  // red
    grad.addColorStop(1, "#eab308");  // yellow
  }

  // Animate arc sweep with requestAnimationFrame
  const target   = Math.PI * (pct / 100);  // how much of π to sweep
  const startAng = Math.PI;
  let   current  = 0;
  const steps    = 60;
  let   frame    = 0;

  function sweep() {
    frame++;
    const ease    = 1 - Math.pow(1 - frame / steps, 3);
    const endAng  = startAng + target * ease;

    ctx.clearRect(0, 0, W, H);

    // Redraw track
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, 0);
    ctx.strokeStyle = "rgba(255,255,255,0.07)";
    ctx.lineWidth   = lw;
    ctx.lineCap     = "round";
    ctx.stroke();

    // Filled arc
    ctx.beginPath();
    ctx.arc(cx, cy, r, startAng, endAng);
    ctx.strokeStyle = grad;
    ctx.lineWidth   = lw;
    ctx.lineCap     = "round";
    ctx.stroke();

    // Glow tip dot
    const tipX = cx + r * Math.cos(endAng);
    const tipY = cy + r * Math.sin(endAng);
    ctx.beginPath();
    ctx.arc(tipX, tipY, lw / 2 + 2, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(110,231,247,0.6)";
    ctx.fill();

    if (frame < steps) requestAnimationFrame(sweep);
  }
  sweep();
}

// ─────────────────────────────────────────────────────────────
// Auto-refresh
// ─────────────────────────────────────────────────────────────
function startAutoRefresh(city) {
  clearInterval(state.autoRefreshTimer);
  state.autoRefreshTimer = setInterval(async () => {
    try {
      const currentScroll = window.pageYOffset || document.documentElement.scrollTop || document.body.scrollTop || 0;
      const data = await fetchCityForecast(city);
      if (data) {
        state.lastForecast = data;
        renderDashboard(data);
        requestAnimationFrame(() => {
          window.scrollTo({ top: currentScroll, behavior: 'auto' });
          setTimeout(() => {
            window.scrollTo({ top: currentScroll, behavior: 'auto' });
          }, 50);
        });
        console.info(`[AeroSense] Auto-refreshed at ${new Date().toLocaleTimeString()}`);
      }
    } catch (e) {
      console.warn("[AeroSense] Auto-refresh failed:", e.message);
    }
  }, REFRESH_INTERVAL_MS);
}

// ─────────────────────────────────────────────────────────────
// Text-to-Speech
// ─────────────────────────────────────────────────────────────
function speakAlert() {
  const city   = state.currentCity || "selected city";
  const fc     = state.lastForecast;
  if (!fc) { speak("Please search for a city first."); return; }

  const cur = fc.current;
  const msg = `Air quality alert for ${city}. 
    Current AQI is ${Math.round(cur.aqi)}, categorized as ${cur.health_category}. 
    Ozone level is ${cur.o3.toFixed(1)} micrograms per cubic meter. 
    Nitrogen dioxide is ${cur.no2.toFixed(1)} micrograms per cubic meter. 
    ${cur.alert}`;
  speak(msg);
}

function speak(text) {
  if (!window.speechSynthesis) { alert("TTS not supported in this browser."); return; }
  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate = 0.95;
  utt.pitch = 1.0;
  utt.volume = 1.0;
  const voices = window.speechSynthesis.getVoices();
  const enVoice = voices.find(v => v.lang.startsWith("en"));
  if (enVoice) utt.voice = enVoice;
  window.speechSynthesis.speak(utt);
}

// ─────────────────────────────────────────────────────────────
// UI helpers
// ─────────────────────────────────────────────────────────────
function setLoading(on) {
  const btn    = $("predictBtn");
  const text   = btn.querySelector(".btn-text");
  const spinner = $("btnSpinner");
  if (on) {
    text.textContent = "Predicting...";
    spinner.classList.remove("hidden");
    btn.disabled = true;
  } else {
    text.textContent = "Predict Now";
    spinner.classList.add("hidden");
    btn.disabled = false;
  }
}

function shakeInput() {
  const box = $("searchBox");
  box.style.animation = "none";
  setTimeout(() => {
    box.style.animation = "shake 0.4s ease";
    if (!document.querySelector("#shakeKF")) {
      const s = document.createElement("style");
      s.id = "shakeKF";
      s.textContent = `@keyframes shake { 0%,100%{transform:translateX(0)} 25%{transform:translateX(-10px)} 75%{transform:translateX(10px)} }`;
      document.head.appendChild(s);
    }
  }, 10);
}

function showError(msg) {
  const banner = $("statusBanner");
  banner.style.display = "flex";
  const dashboard = $("dashboard");
  dashboard.classList.remove("hidden");
  $("cityName").textContent = "⚠️ Error";
  $("statusAlert").textContent = msg;
  banner.style.borderColor = "#ef4444";
  banner.style.background = "rgba(239,68,68,0.08)";
  $("statusIcon").textContent = "❌";
}

function animateNumber(el, from, to, duration) {
  const start = performance.now();
  const update = t => {
    const elapsed = t - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    el.textContent = (from + (to - from) * eased).toFixed(to > 10 ? 1 : 2);
    if (progress < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}

// ─────────────────────────────────────────────────────────────
// Color utilities
// ─────────────────────────────────────────────────────────────
function aqiColor(aqi) {
  if (aqi <= 50)  return "#00e400";
  if (aqi <= 100) return "#92d050";
  if (aqi <= 200) return "#ffff00";
  if (aqi <= 300) return "#ff7e00";
  if (aqi <= 400) return "#ff0000";
  return "#8f3f97";
}

function aqiEmoji(aqi) {
  if (aqi <= 50)  return "🟢";
  if (aqi <= 100) return "🟡";
  if (aqi <= 200) return "🟠";
  if (aqi <= 300) return "🔴";
  return "🟣";
}

function hexToRgba(hex, alpha) {
  const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
  if (!result) return `rgba(110,231,247,${alpha})`;
  return `rgba(${parseInt(result[1],16)},${parseInt(result[2],16)},${parseInt(result[3],16)},${alpha})`;
}
let routeLine = null;

function drawSmartRoute(start, path) {
  if (!state.map) return;

  if (routeLine) {
    state.map.removeLayer(routeLine);
  }

  const points = [
    [start.lat, start.lon],
    ...path.map(p => [p.lat, p.lon])
  ];

  routeLine = L.polyline(points, {
    color: "#22c55e",
    weight: 6
  }).addTo(state.map);

  state.map.fitBounds(routeLine.getBounds(), { padding: [40, 40] });
}
$("routeResult").innerHTML = `
🛡️ Clean Route via ${path.length} low pollution zones <br>
Avg AQI: ${Math.round(path.reduce((a,b)=>a+b.aqi,0)/path.length)}
`;