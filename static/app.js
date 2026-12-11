const form = document.getElementById("form");
const $ = (id) => document.getElementById(id);

const WAKE_UP = 7; // the clock assumes you get up at 07:00

const PRESETS = {
  healthy: { gender: "Female", age: 38, bmi: 22.5, mental_health_condition: "Healthy", chronotype: "Morning",
    sleep_duration_hrs: 7.6, sleep_latency_mins: 12, wake_episodes_per_night: 1, nap_duration_mins: 0,
    weekend_sleep_diff_hrs: 0.5, sleep_aid_used: 0, stress_score: 3.5, work_hours_that_day: 7,
    steps_that_day: 9500, exercise_day: 1, shift_work: 0, heart_rate_resting_bpm: 62,
    caffeine_mg_before_bed: 0, alcohol_units_before_bed: 0, screen_time_before_bed_mins: 20,
    room_temperature_celsius: 19 },
  mild: { gender: "Male", age: 21, bmi: 24, mental_health_condition: "Anxiety", chronotype: "Evening",
    sleep_duration_hrs: 5.8, sleep_latency_mins: 30, wake_episodes_per_night: 3, nap_duration_mins: 30,
    weekend_sleep_diff_hrs: 2.5, sleep_aid_used: 0, stress_score: 7, work_hours_that_day: 10,
    steps_that_day: 5000, exercise_day: 0, shift_work: 0, heart_rate_resting_bpm: 70,
    caffeine_mg_before_bed: 180, alcohol_units_before_bed: 0, screen_time_before_bed_mins: 120,
    room_temperature_celsius: 23 },
  severe: { gender: "Female", age: 45, bmi: 33, mental_health_condition: "Both", chronotype: "Evening",
    sleep_duration_hrs: 4.8, sleep_latency_mins: 40, wake_episodes_per_night: 5, nap_duration_mins: 45,
    weekend_sleep_diff_hrs: 2, sleep_aid_used: 1, stress_score: 8.5, work_hours_that_day: 12,
    steps_that_day: 7000, exercise_day: 0, shift_work: 1, heart_rate_resting_bpm: 76,
    caffeine_mg_before_bed: 150, alcohol_units_before_bed: 1.5, screen_time_before_bed_mins: 60,
    room_temperature_celsius: 24 },
};

const COLORS = { Healthy: "var(--ok)", Mild: "var(--mild)", Moderate: "var(--warn)", Severe: "var(--bad)" };

/* ---------- 24-hour clock ---------- */
const R = 92;
const point = (hour, r = R) => {
  const a = (hour / 24) * 2 * Math.PI - Math.PI / 2; // midnight at the top
  return [r * Math.cos(a), r * Math.sin(a)];
};

function drawTicks() {
  let svg = "";
  for (let h = 0; h < 24; h++) {
    const major = h % 6 === 0;
    const [x1, y1] = point(h, R - (major ? 10 : 5));
    const [x2, y2] = point(h, R);
    svg += `<line class="tick${major ? " major" : ""}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
    if (major) {
      const [lx, ly] = point(h, R - 20);
      svg += `<text class="tick-label" x="${lx}" y="${ly}">${String(h).padStart(2, "0")}</text>`;
    }
  }
  $("ticks").innerHTML = svg;
}

const fmt = (h) => {
  h = (h + 24) % 24;
  const m = Math.round((h % 1) * 60);
  return `${String(Math.floor(h) + (m === 60 ? 1 : 0)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
};

function drawSleep(hours) {
  const bed = WAKE_UP - hours;
  const [x1, y1] = point(bed, R - 38);
  const [x2, y2] = point(WAKE_UP, R - 38);
  const large = hours > 12 ? 1 : 0;
  $("sleepArc").setAttribute("d", `M ${x1} ${y1} A ${R - 38} ${R - 38} 0 ${large} 1 ${x2} ${y2}`);
  $("clockHours").textContent = `${hours.toFixed(1)} h`;
  $("clockTimes").textContent = `${fmt(bed)} to ${fmt(WAKE_UP)}`;
}

/* ---------- form + prediction ---------- */
function syncOutputs() {
  form.querySelectorAll(".slider").forEach((l) => {
    l.querySelector("output").textContent = l.querySelector("input").value;
  });
  drawSleep(parseFloat(form.elements["sleep_duration_hrs"].value));
}

let timer;
function schedulePredict() {
  syncOutputs();
  clearTimeout(timer);
  timer = setTimeout(predict, 150);
}

async function predict() {
  let r;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    });
    r = await res.json();
  } catch {
    tellRoom("error");
    $("risk").textContent = "Server not running";
    $("advice").textContent = "Start it with: python app.py";
    return;
  }
  if (r.error) { $("risk").textContent = r.error; tellRoom("error"); return; }

  $("risk").textContent = r.risk;
  $("risk").style.setProperty("--accent", COLORS[r.risk]);
  $("riskMark").style.setProperty("--q", r.risk_score);
  $("advice").textContent = r.advice;
  $("probs").innerHTML = Object.entries(r.probabilities)
    .map(([k, p]) => `<div class="prob"><span>${k}</span>
        <i style="--w:${p * 100}%; --c:${COLORS[k]}"></i><em>${Math.round(p * 100)}%</em></div>`)
    .join("");

  $("quality").textContent = r.quality.toFixed(1);
  $("qualityMark").style.setProperty("--q", ((r.quality - 1) / 9) * 100);

  $("whatif").innerHTML = r.what_if.length
    ? r.what_if.map((w) => {
        const bits = [];
        if (w.risk !== r.risk) bits.push(`risk becomes <b style="color:${COLORS[w.risk]}">${w.risk}</b>`);
        if (w.quality_gain >= 0.1) bits.push(`quality +${w.quality_gain.toFixed(1)}`);
        return `<li${w.combined ? ' class="combined"' : ""}>${w.change}${bits.length ? ` <span class="gain">→ ${bits.join(", ")}</span>` : ""}</li>`;
      }).join("")
    : "<li>Nothing the model can see would make a real difference. Keep it up!</li>";
  tellRoom("ready");
}

// In ?room mode the page sits inside the portfolio's 3D desk. Tell the desk
// once a real prediction has come back, so it only swaps its stand-in screen
// for this page when the model is actually answering.
const inRoom = document.documentElement.classList.contains("room") && window.parent !== window;
let roomTold = false;
function tellRoom(status) {
  if (!inRoom || roomTold) return;
  roomTold = status === "ready";
  window.parent.postMessage({ type: "portfolio-room", project: "sleepsense", status }, "*");
}

form.addEventListener("input", schedulePredict);

document.querySelectorAll("[data-preset]").forEach((b) =>
  b.addEventListener("click", () => {
    for (const [k, v] of Object.entries(PRESETS[b.dataset.preset])) form.elements[k].value = v;
    schedulePredict();
  })
);

/* ---------- tabs (with working back button) ---------- */
function showTab(id) {
  if (!$(id)) id = "predict";
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === id));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === id));
}
window.addEventListener("hashchange", () => { showTab(location.hash.slice(1)); window.scrollTo(0, 0); });

// ?preset=mild opens the page with an example person loaded
const startPreset = PRESETS[new URLSearchParams(location.search).get("preset")];
if (startPreset) for (const [k, v] of Object.entries(startPreset)) form.elements[k].value = v;

drawTicks();
showTab(location.hash.slice(1));
syncOutputs();
predict();
