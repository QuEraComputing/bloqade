const dialog = document.querySelector("dialog");
for (const button of document.querySelectorAll("[data-scoring]")) {
  button.onclick = () => dialog.showModal();
}

const search = document.querySelector("input[type=search]");
if (search) {
  // A projected board updates as students publish, without interrupting search.
  setInterval(async () => {
    if (document.hidden || dialog.open || search.value || search.form.matches(":focus-within")) return;
    try {
      const response = await fetch("/count");
      const {published} = await response.json();
      if (published !== Number(search.form.dataset.published)) location.reload();
    } catch {
      // Keep the last standings on screen during a network interruption.
    }
  }, 8000);
  search.oninput = () => {
    const query = search.value.trim().toLowerCase();
    for (const row of document.querySelectorAll("[data-entry]")) {
      row.hidden = !row.dataset.entry.toLowerCase().includes(query);
    }
    document.querySelector("[data-empty]").hidden = !!document.querySelector("tbody tr:not([hidden])");
  };
  document.querySelector("select").onchange = () => search.form.requestSubmit();
  for (const row of document.querySelectorAll("[data-entry]")) {
    row.onclick = event => {
      if (!event.target.closest("a") && !window.getSelection().toString()) row.querySelector("a").click();
    };
  }
}

const file = document.querySelector("input[type=file]");
if (file) {
  file.onchange = () => {
    file.parentElement.querySelector("strong").textContent = file.files[0]?.name || "Choose a file or drop it here";
  };
}

const status = document.querySelector("[data-status]");
async function poll() {
  try {
    const response = await fetch(status.dataset.status);
    const {stage} = await response.json();
    if (["Ready", "Failed"].includes(stage)) return location.reload();
    status.textContent = stage;
  } catch {
    status.textContent = "Reconnecting…";
  }
  setTimeout(poll, 1200);
}
if (status) poll();
if (document.querySelector("[data-refresh]")) setTimeout(() => location.reload(), 4000);
