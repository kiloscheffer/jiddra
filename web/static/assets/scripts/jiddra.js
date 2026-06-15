const langSelect = document.getElementById("lang");
const input = document.getElementById("input");
const output = document.getElementById("output");
const status = document.getElementById("status");

let debounceTimer = null;
let abortController = null;

const savedLang = document.cookie.match(/(?:^|; )lang=([^;]*)/)?.[1];

fetch("/api/languages")
  .then((r) => r.json())
  .then((langs) => {
    langs.forEach((l) => {
      const opt = document.createElement("option");
      opt.value = l.code;
      opt.textContent = l.name;
      langSelect.appendChild(opt);
    });
    if (savedLang && langs.some((l) => l.code === savedLang)) {
      langSelect.value = savedLang;
    }
  });

const copyBtn = document.getElementById("copy-btn");
const iconCopy = document.getElementById("icon-copy");
const iconCheck = document.getElementById("icon-check");

copyBtn.addEventListener("click", () => {
  if (!output.value) return;
  navigator.clipboard.writeText(output.value).then(() => {
    iconCopy.style.display = "none";
    iconCheck.style.display = "block";
    setTimeout(() => {
      iconCopy.style.display = "block";
      iconCheck.style.display = "none";
    }, 1500);
  });
});

document.getElementById("swap-btn").addEventListener("click", () => {
  input.value = output.value;
  output.value = "";
  transform();
});

langSelect.addEventListener("change", () => {
  document.cookie = `lang=${langSelect.value};path=/;max-age=31536000;SameSite=Lax`;
  transform();
});

input.addEventListener("input", () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(transform, 300);
});

async function transform() {
  const text = input.value.trim();
  if (!text) {
    output.value = "";
    status.textContent = "";
    return;
  }

  if (abortController) abortController.abort();
  abortController = new AbortController();

  status.textContent = "Ciphering...";

  try {
    const res = await fetch("/api/cipher", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: input.value,
        lang: langSelect.value,
        mode: "encrypt",
      }),
      signal: abortController.signal,
    });
    const data = await res.json();

    if (data.error) {
      output.value = "";
      status.textContent = data.error;
    } else {
      output.value = data.result;
      status.textContent = "";
    }
  } catch (e) {
    if (e.name === "AbortError") return;
    status.textContent = "Connection error";
  }
}
