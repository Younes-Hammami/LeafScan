// LeafScan — page agriculteur : choix de la culture, photo, diagnostic.
// L'API est servie par web/server.py sur la même adresse que la page.

const $ = (id) => document.getElementById(id);
const ADVICE = [
  ["status", "🔎", "État"],
  ["treatment", "💊", "Traitement"],
  ["action", "✅", "Que faire maintenant"],
  ["prevention", "🛡️", "Prévention"],
];

const state = { crop: null, file: null };

async function loadCrops() {
  const box = $("crops");
  try {
    const res = await fetch("/api/crops");
    if (!res.ok) throw new Error();
    const data = await res.json();
    box.innerHTML = "";
    for (const c of data.crops) box.appendChild(cropButton(c, true));
    for (const c of data.coming_soon) box.appendChild(cropButton(c, false));
    $("model-name").textContent = "Modèle : " + data.model;
  } catch {
    box.innerHTML = '<p class="error">Serveur injoignable. Lancez <code>web/server.py</code> puis rechargez la page.</p>';
  }
}

function cropButton(c, available) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "crop";
  b.setAttribute("role", "radio");
  b.setAttribute("aria-checked", "false");
  b.innerHTML = `<span class="emoji">${c.emoji}</span><span>${c.label_fr}</span>` +
                (available ? "" : '<small>bientôt</small>');
  if (!available) { b.disabled = true; return b; }
  b.addEventListener("click", () => {
    document.querySelectorAll(".crop").forEach((x) => x.setAttribute("aria-checked", "false"));
    b.setAttribute("aria-checked", "true");
    state.crop = c.id;
    $("step-photo").setAttribute("aria-disabled", "false");
    refresh();
  });
  return b;
}

function onFile(input) {
  const file = input.files && input.files[0];
  input.value = "";                       // permet de reprendre la même photo
  if (!file) return;
  state.file = file;
  const img = $("preview-img");
  if (img.src) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  $("preview").hidden = false;
  hideError();
  refresh();
}

function refresh() {
  $("analyze").disabled = !(state.crop && state.file);
}

function showError(msg) { const e = $("error"); e.textContent = msg; e.hidden = false; }
function hideError() { $("error").hidden = true; }

async function analyze() {
  if (!state.crop || !state.file) return;
  hideError();
  $("loading").hidden = false;
  const fd = new FormData();
  fd.append("crop", state.crop);
  fd.append("image", state.file);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Erreur du serveur.");
    showResult(data);
  } catch (err) {
    showError(err.message === "Failed to fetch" ? "Serveur injoignable. Vérifiez la connexion." : err.message);
  } finally {
    $("loading").hidden = true;
  }
}

function showResult(r) {
  const badge = $("r-badge");
  badge.textContent = r.healthy ? "Saine" : "Maladie détectée";
  badge.className = "badge " + (r.healthy ? "ok" : "bad");
  $("verdict").style.setProperty("--tone", r.color);
  $("r-label").textContent = r.label_fr;
  $("r-crop").textContent = "Culture : " + r.crop_label_fr;
  $("r-conf").textContent = r.confidence.toFixed(1) + " %";
  $("r-meter").style.width = r.confidence + "%";
  $("r-low").hidden = !r.low_confidence;

  const adv = $("r-advice");
  adv.innerHTML = "";
  for (const [key, icon, title] of ADVICE) {
    if (!r.advice_fr[key]) continue;
    const d = document.createElement("div");
    d.className = "tip";
    d.innerHTML = `<h4>${icon} ${title}</h4><p></p>`;
    d.querySelector("p").textContent = r.advice_fr[key];
    adv.appendChild(d);
  }
  $("r-review").textContent = r.advice_review;

  $("r-image").src = r.image;
  $("r-gradcam").src = r.gradcam;

  const probs = $("r-probs");
  probs.innerHTML = "";
  for (const p of r.probabilities) {
    const row = document.createElement("div");
    row.className = "prob";
    row.innerHTML = `<span class="name"></span><span class="bar"><span></span></span><span class="pct"></span>`;
    row.querySelector(".name").textContent = p.label_fr;
    row.querySelector(".bar span").style.cssText = `width:${p.probability}%;background:${p.color}`;
    row.querySelector(".pct").textContent = p.probability.toFixed(1) + " %";
    probs.appendChild(row);
  }

  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function reset() {
  state.file = null;
  $("preview").hidden = true;
  $("result").hidden = true;
  refresh();
  $("step-photo").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("file-camera").addEventListener("change", (e) => onFile(e.target));
$("file-gallery").addEventListener("change", (e) => onFile(e.target));
$("analyze").addEventListener("click", analyze);
$("again").addEventListener("click", reset);
loadCrops();
