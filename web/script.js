const API  = API_BASE + "/predict";
const CATS = ["Healthy", "Powdery", "Rust"];

const COLORS = {
  Healthy: "#22c55e",
  Powdery: "#fbbf24",
  Rust:    "#f87171",
};

const INFO = {
  Healthy: {
    emoji: "🌱", label: "Feuille Saine",
    items: [
      { icon: "✅", lbl: "ETAT",       txt: "Aucune maladie detectee. La plante est en bonne sante." },
      { icon: "💧", lbl: "ENTRETIEN",  txt: "Maintenez un arrosage regulier et une fertilisation adaptee." },
      { icon: "🔍", lbl: "PREVENTION", txt: "Continuez les inspections regulieres pour detecter toute evolution." },
    ]
  },
  Powdery: {
    emoji: "⚠️", label: "Oidium (Powdery Mildew)",
    items: [
      { icon: "🧪", lbl: "FONGICIDE",  txt: "Appliquer un fongicide soufre ou du bicarbonate de soude dilue (5g/L)." },
      { icon: "✂️", lbl: "ACTION",     txt: "Retirer immediatement les feuilles tres infectees pour bloquer la propagation." },
      { icon: "🌬️", lbl: "PREVENTION", txt: "Ameliorer la ventilation. Eviter l humidite excessive sur le feuillage." },
    ]
  },
  Rust: {
    emoji: "🚨", label: "Rouille Fongique (Rust)",
    items: [
      { icon: "🧪", lbl: "FONGICIDE",  txt: "Appliquer un fongicide a base de triazole ou de mancozebe selon le dosage." },
      { icon: "🗑️", lbl: "ACTION",     txt: "Eliminer et detruire les feuilles atteintes — ne pas les composter." },
      { icon: "💦", lbl: "PREVENTION", txt: "Arroser uniquement au pied. Eviter tout arrosage par aspersion du feuillage." },
    ]
  },
};

// ── API CHECK ─────────────────────────────────────────────────
async function checkAPI() {
  const el = document.getElementById("api-status");
  const lb = document.getElementById("api-label");
  try {
    const r = await fetch(API_BASE + "/", { signal: AbortSignal.timeout(2500) });
    if (r.ok) { el.classList.add("connected"); lb.textContent = "API connectee"; }
    else throw new Error();
  } catch {
    el.classList.add("error"); lb.textContent = "API offline";
  }
}
checkAPI();

// ── FILE UPLOAD ───────────────────────────────────────────────
let currentFile = null;
const drop = document.getElementById("drop-zone");
const fi   = document.getElementById("file-input");
const abtn = document.getElementById("analyze-btn");

drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("dragover"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
drop.addEventListener("drop", e => {
  e.preventDefault(); drop.classList.remove("dragover");
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) setFile(f);
});
fi.addEventListener("change", e => { if (e.target.files[0]) setFile(e.target.files[0]); });

function setFile(file) {
  currentFile = file;
  const img = document.getElementById("preview-img");
  img.src = URL.createObjectURL(file);
  img.style.display = "block";
  document.getElementById("drop-content").style.display = "none";
  drop.classList.add("has-image");
  hideErr();
  abtn.disabled = false;
  abtn.classList.add("ready");
  document.getElementById("result-area").style.display = "none";
  document.getElementById("empty-state").style.display = "flex";
}

// ── CAMERA ────────────────────────────────────────────────────
let stream = null;
document.getElementById("cam-open").addEventListener("click", async e => {
  e.stopPropagation();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    document.getElementById("cam-video").srcObject = stream;
    document.getElementById("cam-modal").classList.add("open");
  } catch { alert("Impossible d'acceder a la camera."); }
});

function closeCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  document.getElementById("cam-modal").classList.remove("open");
}
["cam-close", "cam-cancel"].forEach(id =>
  document.getElementById(id).addEventListener("click", closeCamera)
);
document.getElementById("cam-capture").addEventListener("click", () => {
  const v = document.getElementById("cam-video");
  const c = document.getElementById("cam-canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(blob => {
    setFile(new File([blob], "capture.jpg", { type: "image/jpeg" }));
    closeCamera();
  }, "image/jpeg", 0.92);
});

// ── ANALYZE ───────────────────────────────────────────────────
abtn.addEventListener("click", async () => {
  if (!currentFile) return;
  abtn.disabled = true;
  abtn.classList.add("loading");
  document.getElementById("btn-label").textContent = "Analyse en cours...";
  document.getElementById("spinner").style.display = "block";
  hideErr();

  // Afficher le Grad-CAM en chargement
  document.getElementById("result-area").style.display = "flex";
  document.getElementById("empty-state").style.display = "none";
  document.getElementById("gradcam-loading").style.display = "flex";
  document.getElementById("gradcam-result").style.display  = "none";

  try {
    const fd = new FormData();
    fd.append("image", currentFile);

    const res = await fetch(API, { method: "POST", body: fd });
    if (!res.ok) {
      const e = await res.json();
      throw new Error(e.error || `HTTP ${res.status}`);
    }
    renderResult(await res.json());
  } catch (e) {
    showErr(`Erreur : ${e.message}\n\nVerifiez que server.py tourne : python server.py`);
    document.getElementById("result-area").style.display = "none";
    document.getElementById("empty-state").style.display = "flex";
  } finally {
    abtn.disabled = false;
    abtn.classList.remove("loading");
    document.getElementById("btn-label").textContent = "🔬 Analyser la feuille";
    document.getElementById("spinner").style.display = "none";
    if (currentFile) abtn.classList.add("ready");
  }
});

// ── RENDER RESULT ─────────────────────────────────────────────
function renderResult(data) {
  const { category, confidence, probabilities, gradcam_heatmap, original_image } = data;
  const info  = INFO[category];
  const color = COLORS[category];

  // Badge fichier
  document.getElementById("file-badge").textContent = currentFile.name;

  // Emoji + nom + confiance
  document.getElementById("diag-emoji").textContent = info.emoji;
  document.getElementById("diag-name").textContent  = info.label;
  document.getElementById("diag-name").style.color  = color;
  document.getElementById("diag-conf").textContent  = `Confiance : ${confidence.toFixed(1)}%`;

  // Ring
  const arc = document.getElementById("ring-arc");
  arc.style.stroke = color;
  arc.style.strokeDashoffset = 163;
  document.getElementById("ring-pct").textContent = Math.round(confidence) + "%";
  document.getElementById("ring-pct").style.color = color;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    arc.style.strokeDashoffset = 163 - (confidence / 100) * 163;
  }));

  // Barres de probabilités
  document.getElementById("prob-bars").innerHTML = CATS.map((cat, i) => {
    const pct = probabilities[cat] ?? 0;
    return `<div class="prob-row">
      <span class="prob-name" style="color:${COLORS[cat]}">${cat}</span>
      <div class="prob-track"><div class="prob-bar" id="pb${i}" style="background:${COLORS[cat]}"></div></div>
      <span class="prob-pct" style="color:${COLORS[cat]}">${pct.toFixed(1)}%</span>
    </div>`;
  }).join("");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    CATS.forEach((cat, i) => {
      document.getElementById(`pb${i}`).style.width = (probabilities[cat] ?? 0) + "%";
    });
  }));

  // Grad-CAM images
  if (original_image) {
    document.getElementById("gradcam-original").src = `data:image/jpeg;base64,${original_image}`;
  }
  if (gradcam_heatmap) {
    document.getElementById("gradcam-heatmap").src = `data:image/jpeg;base64,${gradcam_heatmap}`;
    document.getElementById("gradcam-loading").style.display = "none";
    document.getElementById("gradcam-result").style.display  = "block";
  }

  // Recommandations de traitement
  document.getElementById("treat-items").innerHTML = info.items.map((t, i) => `
    <div class="treat-item" style="animation:fadeUp .4s ease ${i * 0.1}s both">
      <div class="treat-icon-box">${t.icon}</div>
      <div><div class="treat-lbl">${t.lbl}</div><div class="treat-txt">${t.txt}</div></div>
    </div>`).join("");

  // Scroll vers les resultats
  setTimeout(() =>
    document.getElementById("result-area").scrollIntoView({ behavior: "smooth", block: "start" }),
    100
  );
}

// ── HELPERS ───────────────────────────────────────────────────
function showErr(msg) {
  const b = document.getElementById("err-box");
  b.style.whiteSpace = "pre-line";
  b.textContent = msg;
  b.style.display = "block";
}
function hideErr() {
  document.getElementById("err-box").style.display = "none";
}
