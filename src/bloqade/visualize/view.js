const payload = JSON.parse(document.getElementById("bloqade-data").textContent);
document.querySelector("h1").textContent = payload.name;
document.title = payload.name + " · Bloqade";

const views = [];
function addView(name, init, data) {
  const root = document.createElement("section");
  const button = document.createElement("button");
  button.textContent = name;
  root.setAttribute("aria-label", name);
  document.querySelector("nav").append(button);
  document.querySelector("main").append(root);
  views.push({ root, button });
  button.onclick = () => {
    for (const view of views) {
      view.root.hidden = view.root !== root;
      view.button.setAttribute("aria-pressed", String(view.root === root));
    }
    if (!root.hasChildNodes()) init(root, data);
  };
}
if (payload.circuit) addView("Circuit", renderCircuit, payload.circuit);
if (payload.ir) addView("IR", renderIR, payload.ir);
views[0].button.click();
