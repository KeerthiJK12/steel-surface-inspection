"use strict";

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const colors = [
  [249, 96, 102],
  [251, 202, 76],
  [68, 224, 171],
  [82, 162, 255],
];
const letters = ["A", "B", "C", "D"];
const formats = new Set(["image/jpeg", "image/png", "image/webp"]);
const integer = new Intl.NumberFormat();
let selected = null;
let current = null;
let selectionVersion = 0;
let displayedClasses = 15;
let busy = false;

function setStatus(title, detail = "", error = false) {
  $("status").textContent = title;
  $("detail").textContent = detail;
  $("progress").classList.toggle("error", error);
}

function setBusy(state) {
  busy = state;
  for (const id of ["browse", "replace", "remove", "another", "file"])
    $(id).disabled = state;
  $("analyze").disabled = state || !selected;
  $("spinner").hidden = !state;
  if (!state) $("elapsed").hidden = true;
}

function clearSelection() {
  selectionVersion++;
  if (selected) URL.revokeObjectURL(selected.url);
  selected = current = null;
  fileInput.value = "";
  $("selected").hidden = $("results").hidden = true;
  $("drop").hidden = false;
  for (const id of ["preview", "original", "base"])
    $(id).removeAttribute("src");
  $("analyze").disabled = true;
  setStatus("Choose an image to begin.");
}

async function selectFile(file) {
  if (busy || !file) return;
  clearSelection();
  const version = selectionVersion;
  if (
    !(
      formats.has(file.type) ||
      (!file.type && /\.(jpe?g|png|webp)$/i.test(file.name))
    ) ||
    file.size > 10_000_000
  ) {
    setStatus("Choose a JPEG, PNG or WebP image up to 10 MB.", "", true);
    return;
  }
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    if (version !== selectionVersion) return;
    if (image.naturalWidth * image.naturalHeight > 12_000_000) {
      setStatus("Choose an image with up to 12 megapixels.", "", true);
      return;
    }
    selected = { file, url };
    $("filename").textContent = file.name;
    const size =
      file.size >= 1_000_000
        ? (file.size / 1_000_000).toFixed(2) + " MB"
        : (file.size / 1000).toFixed(1) + " KB";
    $("metadata").textContent =
      image.naturalWidth + " × " + image.naturalHeight + " px · " + size;
    $("preview").src = url;
    $("selected").hidden = false;
    $("drop").hidden = true;
    $("analyze").disabled = false;
    setStatus("Image ready for analysis.");
  } catch {
    if (version === selectionVersion)
      setStatus("This image could not be opened.", "", true);
  } finally {
    if (selected?.url !== url) URL.revokeObjectURL(url);
  }
}

for (const id of ["browse", "replace"])
  $(id).addEventListener("click", () => fileInput.click());
$("remove").addEventListener("click", clearSelection);
$("another").addEventListener("click", () => {
  clearSelection();
  $("browse").focus();
});
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) drop.classList.add("drag");
});
drop.addEventListener("dragleave", (event) => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("drag");
});
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  selectFile(event.dataTransfer.files[0]);
});

function seconds(ms) {
  return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(1) + " s";
}
function percent(count, total) {
  const p = (100 * count) / total;
  return count > 0 && p < 0.01 ? "<0.01%" : p.toFixed(2) + "%";
}

async function readMask(encoded) {
  const image = new Image();
  image.src = "data:image/png;base64," + encoded;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d");
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const bits = new Uint8Array(rgba.length / 4);
  for (let i = 0; i < bits.length; i++) bits[i] = rgba[i * 4];
  return { bits, width: canvas.width, height: canvas.height };
}

function drawOverlay() {
  if (!current) return;
  const canvas = $("overlay");
  const { bits, width, height } = current.grid;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(width, height);
  const palettes = Array.from({ length: 16 }, (_, combination) => {
    const chosen = colors.filter((_, i) => combination & (1 << i));
    return chosen.length
      ? [0, 1, 2].map((channel) =>
          Math.round(
            chosen.reduce((sum, c) => sum + c[channel], 0) / chosen.length,
          ),
        )
      : [0, 0, 0];
  });
  const alpha = Math.round(Number($("opacity").value) * 2.55);
  for (let i = 0; i < bits.length; i++) {
    const visible = bits[i] & displayedClasses;
    if (!visible) continue;
    const offset = i * 4;
    const [r, g, b] = palettes[visible];
    pixels.data[offset] = r;
    pixels.data[offset + 1] = g;
    pixels.data[offset + 2] = b;
    pixels.data[offset + 3] = alpha;
  }
  context.putImageData(pixels, 0, 0);
}
$("opacity").addEventListener("input", () => {
  $("opacity-value").textContent = $("opacity").value + "%";
  drawOverlay();
});

function composite() {
  const canvas = document.createElement("canvas");
  canvas.width = current.width;
  canvas.height = current.height;
  const context = canvas.getContext("2d");
  context.imageSmoothingEnabled = false;
  context.drawImage($("base"), 0, 0, current.width, current.height);
  context.drawImage($("overlay"), 0, 0, current.width, current.height);
  return canvas;
}
function downloadOverlay() {
  if (!current) return;
  const stem = selected.file.name.replace(/\.[^.]+$/, "");
  composite().toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = stem + "-steelguard-overlay.png";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }, "image/png");
}
$("download").addEventListener("click", downloadOverlay);
for (const button of document.querySelectorAll(".zoom")) {
  button.addEventListener("click", () => {
    const isOriginal = button.dataset.view === "original";
    $("viewer-title").textContent = isOriginal
      ? "Original surface"
      : "Segmentation overlay";
    $("enlarged").src = isOriginal
      ? selected.url
      : composite().toDataURL("image/png");
    $("viewer").showModal();
  });
}
$("close-viewer").addEventListener("click", () => $("viewer").close());
$("viewer").addEventListener("close", () =>
  $("enlarged").removeAttribute("src"),
);

function showResults(result) {
  const total = result.width * result.height;
  displayedClasses = 15;
  $("original").src = $("base").src = selected.url;
  $("detected-count").textContent =
    result.counts.filter(Boolean).length + " / 4";
  $("affected").textContent = percent(result.affected, total);
  $("inference-time").textContent = seconds(result.timing.inference_ms);
  $("mode-used").textContent = result.mode;
  const cards = letters.map((letter, i) => {
    const card = document.createElement("article");
    card.className = "defect";
    card.style.setProperty("--class", "rgb(" + colors[i].join(",") + ")");
    card.innerHTML =
      '<div class="class"><span class="dot" aria-hidden="true"></span>Defect ' +
      letter +
      '</div><p></p><strong></strong><label><input type="checkbox" checked>Show on overlay</label>';
    card.querySelector("p").textContent = result.counts[i]
      ? "Detected"
      : "No defect detected";
    card.querySelector("strong").textContent =
      integer.format(result.counts[i]) +
      " px · " +
      percent(result.counts[i], total);
    card
      .querySelector("input")
      .setAttribute("aria-label", "Show Defect " + letter + " on overlay");
    card.querySelector("input").addEventListener("change", (event) => {
      if (event.target.checked) displayedClasses |= 1 << i;
      else displayedClasses &= ~(1 << i);
      drawOverlay();
    });
    return card;
  });
  $("defects").replaceChildren(...cards);
  const timing = result.timing;
  const list = [
    ["Image preprocessing", timing.preprocessing_ms],
    [
      "Model loading, total",
      Object.values(timing.models).reduce((sum, m) => sum + m.load_ms, 0),
    ],
    ...letters.map((key) => [
      "Model " + key + " inference",
      timing.models[key].inference_ms,
    ]),
    ["Ensemble calculation", timing.ensemble_ms],
    ["Post-processing", timing.postprocessing_ms],
    ["Server processing", timing.total_ms],
    ["Total time in browser", result.browser_ms],
  ];
  $("timings").replaceChildren(
    ...list.flatMap(([label, time]) => {
      const term = document.createElement("dt");
      const value = document.createElement("dd");
      term.textContent = label;
      value.textContent = seconds(time);
      return [term, value];
    }),
  );
  drawOverlay();
  $("results").hidden = false;
}

function requestPrediction(form, onUploaded) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/predict");
    xhr.responseType = "json";
    xhr.timeout = 160000;
    xhr.upload.addEventListener("load", onUploaded);
    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.mask_bits)
        resolve(xhr.response);
      else
        reject(
          new Error(
            xhr.response?.error ||
              "The service could not complete the analysis. If it was waking up, try again shortly.",
          ),
        );
    });
    xhr.addEventListener("error", () =>
      reject(
        new Error("Could not reach the inspection service. Please try again."),
      ),
    );
    xhr.addEventListener("timeout", () =>
      reject(new Error("The request timed out. Please try again.")),
    );
    xhr.send(form);
  });
}

$("analyze").addEventListener("click", async () => {
  if (!selected || busy) return;
  const start = performance.now();
  setBusy(true);
  $("results").hidden = true;
  $("elapsed").hidden = false;
  $("elapsed").textContent = "0.0 s";
  let stage = "upload";
  setStatus("Uploading image", "Render may need to wake after inactivity.");
  const timer = setInterval(() => {
    const ms = performance.now() - start;
    $("elapsed").textContent = (ms / 1000).toFixed(1) + " s";
    if (stage === "inference" && ms > 20000)
      $("detail").textContent =
        "The models run sequentially. If the service was idle, Render may still be waking.";
  }, 200);
  try {
    const form = new FormData();
    form.append("image", selected.file);
    form.append("format", "mask-bits");
    const result = await requestPrediction(form, () => {
      stage = "inference";
      setStatus(
        "Waiting for ensemble results",
        "Four models, four views per model.",
      );
    });
    const grid = await readMask(result.mask_bits);
    current = { ...result, grid, browser_ms: performance.now() - start };
    showResults(current);
    setStatus(
      "Analysis complete.",
      "The overlay and defect statistics are ready.",
    );
    $("results").scrollIntoView({ block: "start", behavior: "instant" });
  } catch (error) {
    setStatus(
      error.name === "TimeoutError"
        ? "The request timed out. Please try again."
        : error.message,
      "",
      true,
    );
  } finally {
    clearInterval(timer);
    setBusy(false);
  }
});

fetch("/configuration")
  .then((response) => {
    if (!response.ok) throw new Error("Configuration unavailable");
    return response.json();
  })
  .then(({ settings }) => {
    $("calibration").replaceChildren(
      ...settings.map(([weights, cutoff, area, gap], i) => {
        const row = document.createElement("tr");
        const label = document.createElement("th");
        label.scope = "row";
        label.textContent = letters[i];
        row.append(label);
        for (const value of [
          ...weights,
          cutoff.toFixed(2),
          area + " px",
          gap.toFixed(2),
        ]) {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.append(cell);
        }
        return row;
      }),
    );
  })
  .catch(() => {
    $("calibration").closest("table").caption.textContent =
      "Calibration table is temporarily unavailable.";
  });
