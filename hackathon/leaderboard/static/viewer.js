// Diagram wires, allocation labels and lane paths all use Bloqade's atom order.
const get = id => document.getElementById(id);
const {blocks, gadgets} = JSON.parse(get("visuals").textContent);
const palette = ["#bf9aff", "#7deafd", "#fd7ad5", "#ffad70", "#80dfbd"];

function draw(parent, tag, attrs, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

function plot(svg, points) {
  svg.replaceChildren();
  const width = 1100;
  const maxX = Math.max(10, ...points.map(p => p[0]));
  const maxY = Math.max(0, ...points.map(p => p[1]));
  const height = Math.max(90, Math.min(320, maxY * 12));
  const x = value => 64 + value * (width - 116) / maxX;
  const y = value => maxY ? 36 + height * (1 - value / maxY) : 36 + height / 2;
  svg.setAttribute("viewBox", `0 0 ${width} ${height + 100}`);
  const grid = draw(svg, "g", {stroke: "#40375c"});
  const axis = draw(svg, "g", {fill: "#c6bfdc", "text-anchor": "middle"});
  for (let i = 0; i <= maxX; i += Math.max(1, Math.ceil(maxX / 160)) * 10) {
    draw(grid, "line", {x1: x(i), x2: x(i), y1: 20, y2: height + 62});
    draw(axis, "text", {x: x(i), y: height + 84}, i);
  }
  for (let i = 0; i <= maxY; i += Math.max(1, Math.ceil(maxY / 30)) * 5) {
    draw(grid, "line", {x1: 46, x2: width - 30, y1: y(i), y2: y(i)});
    draw(axis, "text", {x: 25, y: y(i) + 4}, i);
  }
  draw(axis, "text", {x: 25, y: height + 84}, "µm");
  return ([a, b]) => [x(a), y(b)];
}

function atom(svg, [x, y], label, color, active = false) {
  const node = draw(svg, "g", {transform: `translate(${x},${y})`, fill: color});
  if (active) draw(node, "circle", {r: 12, opacity: .24, stroke: color});
  draw(node, "circle", {r: 5.5, stroke: "#f1eaff", "stroke-width": .8});
  draw(node, "text", {y: 23, "text-anchor": "middle"}, label);
  return node;
}

function layout() {
  const selection = get("block").value;
  const svg = get("layout");
  const project = plot(svg, blocks.flat());
  blocks.forEach((block, i) => {
    const selected = selection === "" || +selection === i;
    block.forEach((point, q) => {
      const label = `B${i + 1}·q${q}`;
      const node = atom(svg, project(point), selected ? label : "", palette[i % palette.length]);
      if (!selected) node.setAttribute("opacity", .2);
      draw(node, "title", {}, `Block ${i + 1}, q${q} at (${point.join(", ")}) µm`);
    });
  });
}
get("block").onchange = layout;
layout();

function circuit({labels, gates}) {
  const svg = get("circuit");
  svg.replaceChildren();
  // Gates can share a column if the full spans of their wires are disjoint.
  const next = labels.map(() => 0);
  const columns = gates.map(({qubits}) => {
    const first = Math.min(...qubits), end = Math.max(...qubits) + 1;
    const column = Math.max(...next.slice(first, end));
    next.fill(column + 1, first, end);
    return 84 + column * 50;
  });
  const width = Math.max(300, 110 + 50 * Math.max(...next));
  const y = i => 28 + 42 * i;
  svg.setAttribute("width", width);
  svg.setAttribute("height", y(labels.length));
  get("gate-count").textContent = `${gates.length} gates · ${labels.length} wires`;
  labels.forEach((label, i) => {
    draw(svg, "text", {x: 14, y: y(i) + 4, fill: "var(--ink)"}, label);
    draw(svg, "line", {x1: 46, x2: width - 20, y1: y(i), y2: y(i), stroke: "var(--border)"});
  });
  gates.forEach(({name, qubits, parameters}, index) => {
    const x = columns[index];
    const gate = draw(svg, "g", {fill: "var(--brand)", "text-anchor": "middle"});
    const args = parameters.length ? `(${parameters.join(", ")})` : "";
    draw(gate, "title", {}, `${name}${args} on ${qubits.map(i => labels[i]).join(", ")}`);
    if (qubits.length > 1) {
      draw(gate, "line", {x1: x, x2: x, y1: y(Math.min(...qubits)), y2: y(Math.max(...qubits)),
                           stroke: "var(--brand)", "stroke-width": 2});
    }
    qubits.forEach((q, i) => {
      if (name === "CZ" || (name === "CX" && i === 0)) {
        draw(gate, "circle", {cx: x, cy: y(q), r: 5});
      } else if (name === "CX") {
        draw(gate, "circle", {cx: x, cy: y(q), r: 12});
        draw(gate, "path", {d: `M${x - 7} ${y(q)}h14m-7 -7v14`, stroke: "white", "stroke-width": 2});
      } else {
        draw(gate, "rect", {x: x-18, y: y(q)-15, width: 36, height: 30, rx: 6,
                             stroke: "var(--brand)", fill: "var(--tint)"});
        draw(gate, "text", {x, y: y(q) + 5}, name);
      }
    });
  });
}

const screen = get("motion"), slider = get("frame"), play = get("play");
let gadget, project, animation;

// A Move frame contains the lanes from the preceding state to this state.
// SVG path lengths let us animate through every turn instead of cutting corners.
function frame(index) {
  const step = gadget.frames[index];
  slider.value = index;
  document.querySelector("output").value = `${index + 1} / ${gadget.frames.length} · ${step.name}`;
  screen.querySelector("[data-frame]")?.remove();
  const group = draw(screen, "g", {"data-frame": index});
  const moving = [];
  const targets = step.positions.map(project);
  targets.forEach(([x, y], i) => {
    const label = gadget.labels[i];
    const color = label.startsWith("a") ? "var(--orange)" : palette[Math.floor(i / blocks[0].length) % palette.length];
    const node = atom(group, [x, y], label, color, step.active.includes(i));
    if (targets.some(([a, b], j) => i !== j && x > a && x - a < 26 && Math.abs(y - b) < 15)) {
      node.querySelector("text").setAttribute("y", -15);
    }
    draw(node, "title", {}, `${label} → (${step.positions[i].join(", ")}) µm`);
    if (step.paths?.[i]) {
      const points = step.paths[i].map(project);
      const path = draw(group, "polyline", {points: points.join(" "), fill: "none",
                        stroke: color, "stroke-width": 2, "stroke-dasharray": "5 4"});
      group.prepend(path);
      moving.push({node, path, length: path.getTotalLength()});
    }
  });
  return fraction => {
    for (const {node, path, length} of moving) {
      const {x, y} = path.getPointAtLength(length * fraction);
      node.setAttribute("transform", `translate(${x},${y})`);
    }
  };
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  play.setAttribute("aria-label", "Play");
}

function jump(index) {
  pause();
  frame(index);
}

function advance() {
  const index = Number(slider.value) + 1;
  if (index >= gadget.frames.length) return pause();
  const move = frame(index);
  const start = performance.now();
  const duration = (gadget.frames[index].paths ? 850 : 320) / Number(get("speed").value);
  function tick(time) {
    const t = Math.max(0, Math.min(1, (time - start) / duration));
    move(t * t * (3 - 2 * t));
    if (t < 1) animation = requestAnimationFrame(tick);
    else advance();
  }
  tick(start);
}

play.onclick = () => {
  if (animation) {
    pause();
    frame(+slider.value);
  } else {
    if (slider.value === slider.max) frame(0);
    play.setAttribute("aria-label", "Pause");
    advance();
  }
};
get("reset").onclick = () => jump(0);
get("step").onclick = () => jump((+slider.value + 1) % gadget.frames.length);
slider.oninput = () => jump(+slider.value);
function selectGadget() {
  gadget = gadgets[get("gadget").value];
  slider.max = gadget.frames.length - 1;
  const points = gadget.frames.flatMap(step => step.positions.concat(Object.values(step.paths || {}).flat()));
  project = plot(screen, points);
  jump(0);
  circuit(gadget);
}
get("gadget").onchange = selectGadget;
selectGadget();
