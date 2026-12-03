const form = document.getElementById("form");
const $ = (id) => document.getElementById(id);

const WAKE_UP = 7; // the clock assumes you get up at 07:00

const PRESETS = {
  healthy: { Gender: "Male", Occupation: "Engineer", "BMI Category": "Normal", Age: 32,
    "Sleep Duration": 7.8, "Stress Level": 3, "Physical Activity Level": 70, "Daily Steps": 9000,
    "Heart Rate": 65, "Systolic BP": 118, "Diastolic BP": 76 },
  insomnia: { Gender: "Male", Occupation: "Salesperson", "BMI Category": "Overweight", Age: 44,
    "Sleep Duration": 5.9, "Stress Level": 8, "Physical Activity Level": 30, "Daily Steps": 4000,
    "Heart Rate": 72, "Systolic BP": 130, "Diastolic BP": 85 },
  apnea: { Gender: "Female", Occupation: "Nurse", "BMI Category": "Overweight", Age: 52,
    "Sleep Duration": 6.1, "Stress Level": 8, "Physical Activity Level": 75, "Daily Steps": 10000,
    "Heart Rate": 75, "Systolic BP": 140, "Diastolic BP": 95 },
};

const COLORS = { None: "var(--ok)", Insomnia: "var(--warn)", "Sleep Apnea": "var(--bad)" };
const NAMES = { None: "No disorder", Insomnia: "Insomnia", "Sleep Apnea": "Sleep apnea" };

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
  drawSleep(parseFloat(form.elements["Sleep Duration"].value));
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
    $("disorder").textContent = "Server not running";
    $("advice").textContent = "Start it with: python app.py";
    return;
  }
  if (r.error) { $("disorder").textContent = r.error; return; }

  $("disorder").textContent = NAMES[r.disorder];
  $("disorder").style.setProperty("--accent", COLORS[r.disorder]);
  $("advice").textContent = r.advice;
  $("probs").innerHTML = Object.entries(r.probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([k, p]) => `<div class="prob"><span>${NAMES[k]}</span>
        <i style="--w:${p * 100}%; --c:${COLORS[k]}"></i><em>${Math.round(p * 100)}%</em></div>`)
    .join("");

  $("quality").textContent = r.quality.toFixed(1);
  $("qualityMark").style.setProperty("--q", ((r.quality - 1) / 9) * 100);
  $("tips").innerHTML = r.tips.map((t) => `<li>${t}</li>`).join("");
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

drawTicks();
showTab(location.hash.slice(1));
syncOutputs();
predict();
