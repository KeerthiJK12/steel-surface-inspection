"use strict";
const width = 800;
const height = 128;
const colors = [[255, 121, 107], [255, 210, 85], [63, 229, 178], [124, 168, 255]];
const element = (id) => document.getElementById(id);
const input = element("image");
const run = element("run");
const status = element("status");
const original = element("original");
let imageUrl;

input.addEventListener("change", async () => {
  run.disabled = true;
  element("results").hidden = true;
  element("prediction").hidden = true;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = undefined;
  const file = input.files[0];
  if (!file || !["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10_000_000) {
    status.textContent = "Choose a JPEG, PNG or WebP image up to 10 MB.";
    return;
  }
  imageUrl = URL.createObjectURL(file);
  const selectedUrl = imageUrl;
  original.src = imageUrl;
  try {
    await original.decode();
    if (selectedUrl !== imageUrl) return;
    element("base").src = imageUrl;
    element("results").hidden = false;
    run.disabled = false;
    status.textContent = "Image ready for analysis.";
  } catch {
    if (selectedUrl === imageUrl) status.textContent = "This image could not be opened.";
  }
});

async function predict(file) {
  const form = new FormData();
  form.append("image", file);
  const response = await fetch("/predict", { method: "POST", body: form });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Analysis failed.");
  return result;
}

async function drawOverlay({mask, counts}) {
  const context = element("mask").getContext("2d");
  const image = new Image();
  image.src = "data:image/png;base64," + mask;
  await image.decode();
  context.clearRect(0, 0, width, height);
  context.drawImage(image, 0, 0, width, height);
  element("legend").replaceChildren(...counts.map((count, channel) => {
    const item = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = "rgb(" + colors[channel].join(",") + ")";
    item.append(swatch, "Defect " + "ABCD"[channel] + " · " + (count ? "Detected" : "None detected"));
    return item;
  }));
  element("prediction").hidden = false;
  return counts.some(Boolean);
}

run.addEventListener("click", async () => {
  run.disabled = true;
  input.disabled = true;
  element("prediction").hidden = true;
  status.textContent = "Analyzing image…";
  try {
    const detected = await drawOverlay(await predict(input.files[0]));
    status.textContent = detected ? "Analysis complete." : "No regions met the calibrated defect criteria.";
  } catch (error) {
    console.error(error);
    status.textContent = error.message || "Analysis failed. Please try again.";
  } finally {
    input.disabled = false;
    run.disabled = false;
  }
});
