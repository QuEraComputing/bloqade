// The ownership outline stays mounted while the inspector follows cross-links.
function renderIR(root, data) {
  const { nodes, values } = data;
  const owners = new Map();
  const rows = new Map();
  const definitions = new Map();
  const predecessors = new Map();
  for (const [id, node] of Object.entries(nodes)) {
    for (const child of node.children) owners.set(child, id);
    for (const value of node.outputs || []) definitions.set(value, id);
    for (const block of node.successors || []) {
      if (!predecessors.has(block)) predecessors.set(block, []);
      predecessors.get(block).push(id);
    }
  }

  function element(tag, cls, text) {
    const el = document.createElement(tag);
    el.className = cls;
    if (text != null) el.textContent = text;
    return el;
  }
  function button(cls, text, onClick) {
    const el = element("button", cls, text);
    el.type = "button";
    el.onclick = onClick;
    return el;
  }
  function reference(id, label) {
    if (!id) return element("span", "ir-muted", "Outside method");
    const link = button("ir-ref", label || nodes[id].name, () => inspect(id, true));
    link.title = "Inspect " + id;
    return link;
  }
  const outputLinks = new Map();
  function valueLink(index, role, slot) {
    if (index == null) return element("span", "ir-muted", "Outside snapshot");
    const value = values[index];
    if (value.deleted) return element("span", "ir-warning", "Deleted SSA value");
    const owner = definitions.get(index);
    const link = button("ir-use", value.name, () => {
      if (role) select(selected === index ? null : index);
      else inspect(owner, true);
    });
    link.disabled = !owner;
    if (role) {
      link.dataset.value = index;
      link.setAttribute("aria-pressed", "false");
      link.setAttribute("aria-label", value.name + " · " + role + " " + slot);
      if (role !== "operand") outputLinks.set(index, link);
    } else if (owner) link.setAttribute("aria-label", "Find definition of " + value.name);
    link.title = value.type + " · " + (owner ? nodes[owner].name : "Outside method");
    if (role && owner) link.title += " · Trace " + value.name;
    return link;
  }

  const inspector = element("div", "ir-inspector");
  let current;
  function close() {
    if (!current) return;
    current.name.setAttribute("aria-expanded", "false");
    inspector.remove();
    current = undefined;
  }
  function inspect(id, follow = false) {
    const target = rows.get(id);
    const same = current === target;
    close();
    if (same && !follow) return;
    current = target;
    current.name.setAttribute("aria-expanded", "true");
    for (let parent = owners.get(id); parent; parent = owners.get(parent)) {
      rows.get(parent).expand(true);
    }
    inspector.replaceChildren();
    current.row.after(inspector);
    const node = nodes[id];
    function field(key, ...parts) {
      const content = element("div", "ir-detail");
      for (const part of parts) {
        content.append(typeof part === "string" ? element("span", "", part) : part);
      }
      inspector.append(element("div", "ir-key", key), content);
    }
    field(node.kind, node.name, element("span", "ir-muted", id));
    const ancestry = [];
    for (let parent = owners.get(id); parent; parent = owners.get(parent)) {
      ancestry.unshift("›", reference(parent));
    }
    const owner = owners.get(id);
    const detached = node.kind === "Statement" && !owner && id !== "s0";
    if (node.kind === "Statement") {
      field("State", id === "s0" ? "Method root" : detached ? "Detached" : "Attached");
    }
    if (!detached) field("Owner", "Method " + data.name, ...ancestry);
    if (node.kind === "Statement") {
      field("Parent block", owner ? reference(owner) : "None");
    }
    if (node.line) field("Source", "Line " + node.line);
    if (node.previous) field("Previous", reference(node.previous));
    if (node.next) field("Next", reference(node.next));
    for (const source of predecessors.get(id) || []) field("Incoming", reference(source));
    node.successors?.forEach((b, i) => field("Target " + i, reference(b)));
    node.args?.forEach((v, i) => field("Operand " + i, valueLink(v), values[v]?.type || ""));
    node.outputs?.forEach((v, i) => {
      const { name, type, users, detachedUsers = [], outsideUses = 0 } = values[v];
      field((node.kind === "Block" ? "Argument " : "Result ") + i, name, type);
      const links = slots => slots.map(([user, slot]) =>
        reference(user, user + " · " + nodes[user].name + " · operand " + slot));
      field("Uses", users.length + " in method", ...links(users));
      if (detachedUsers.length) {
        field("Detached uses", String(detachedUsers.length), ...links(detachedUsers));
      }
      if (outsideUses) field("Other uses", outsideUses + " outside snapshot");
      if (detachedUsers.length || outsideUses) {
        field("SSA deletion", element("span", "ir-warning", "Blocked by recorded uses of " + name));
      }
    });
    for (const [key, value] of Object.entries(node.attributes || {})) field(key, value);
    if (follow) {
      target.name.focus({ preventScroll: true });
      target.row.scrollIntoView({ block: "nearest" });
    }
    paint();
  }

  function branch(id) {
    const node = nodes[id];
    const item = element("li", "ir-item");
    item.dataset.node = id;
    item.dataset.kind = node.kind;
    const row = element("div", "ir-row");
    const name = button("ir-name", node.name, () => inspect(id));
    row.onclick = (event) => {
      if (event.target === row && !window.getSelection()?.toString()) inspect(id);
    };
    name.setAttribute("aria-expanded", "false");
    const nested = element("ul", "ir-children");
    const expand = (open) => {
      nested.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute("aria-label", (open ? "Fold " : "Expand ") + node.name);
    };
    const toggle = button("ir-fold", "", () => {
      expand(nested.hidden);
      paint();
    });
    if (node.children.length) expand(true);
    else toggle.hidden = true;
    const inputs = (node.args || []).map((v, i) => valueLink(v, "operand", i));
    const outputs = (node.outputs || []).map((v, i) =>
      valueLink(v, node.kind === "Block" ? "argument" : "result", i));
    rows.set(id, { name, row, expand, inputs });
    item.append(row);
    row.append(toggle);
    if (node.kind === "Statement" && node.outputs.length) {
      row.append(...outputs, "=");
    }
    row.append(name);
    if (node.kind === "Block") row.append(...outputs);
    row.append(...inputs);
    const hint = node.attributes?.callee || node.attributes?.value;
    if (hint) row.append(element("span", "ir-hint", hint));
    for (const target of node.successors || []) row.append("→", reference(target));
    if (node.children.length) {
      item.append(nested);
      for (const child of node.children) nested.append(branch(child));
    }
    return item;
  }

  const controls = element("div", "ir-controls");
  const tree = element("ul", "ir-tree");
  const method = button("ir-fold", "", () => {
    expandMethod(tree.hidden);
    paint();
  });
  function expandMethod(open) {
    tree.hidden = !open;
    method.setAttribute("aria-expanded", String(open));
    method.setAttribute("aria-label", (open ? "Fold " : "Expand ") + "method");
  }
  function expandAll(open) {
    close();
    expandMethod(true);
    for (const row of rows.values()) row.expand(open);
    paint();
  }
  expandMethod(true);
  controls.append(
    method, element("strong", "ir-method", "Method · " + data.name),
    button("ir-action", "Fold all", () => expandAll(false)),
    button("ir-action", "Expand all", () => expandAll(true)),
  );
  tree.append(branch("s0"));
  if (data.detached?.length) {
    tree.append(element("li", "ir-detached", "Detached statements · " + data.detached.length));
    for (const id of data.detached) tree.append(branch(id));
  }
  // A binding forwards a particular operand into a new SSA definition.
  // Keep it distinct from the operand use, including repeated operands.
  const board = element("div", "ir-board");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ir-edges");
  svg.setAttribute("aria-hidden", "true");
  board.append(tree, svg);
  const summary = element("div", "ir-summary");
  summary.setAttribute("aria-live", "polite");
  const label = element("label", "ir-toggle");
  const arrows = element("input", "");
  arrows.type = "checkbox";
  arrows.checked = true;
  arrows.onchange = paint;
  label.append(arrows, "Arrows");
  controls.insertBefore(label, controls.querySelector(".ir-action"));
  let selected = null;
  const edges = [];
  function paint() {
    const show = arrows.checked && edges.length > 0 && !tree.hidden;
    board.classList.toggle("ir-tracing", show);
    svg.replaceChildren();
    if (show) drawValueArrows(svg, tree, edges);
  }
  function reveal(link) {
    expandMethod(true);
    const id = link.closest(".ir-item").dataset.node;
    for (let parent = owners.get(id); parent; parent = owners.get(parent)) {
      rows.get(parent).expand(true);
    }
    paint();
    link.focus({ preventScroll: true });
    link.scrollIntoView({ block: "center" });
  }
  function select(index) {
    selected = index;
    edges.length = 0;
    for (const link of tree.querySelectorAll("[data-trace]")) {
      delete link.dataset.trace;
      link.setAttribute("aria-pressed", "false");
    }
    summary.replaceChildren();
    if (index == null) {
      summary.textContent = "Select a %value to trace its uses.";
      paint();
      return;
    }
    const value = values[index], def = outputLinks.get(index);
    const uses = [], incoming = [], outgoing = [];
    let outside = value.outsideUses || 0;
    function mark(link, role) {
      link.dataset.trace = role;
      link.setAttribute("aria-pressed", String(Number(link.dataset.value) === index));
    }
    mark(def, "definition");
    for (const [id, slot] of [...value.users, ...(value.detachedUsers || [])]) {
      // A rewrite in progress can leave a stale recorded operand slot.
      if (nodes[id].args[slot] !== index) {
        outside++;
        continue;
      }
      const link = rows.get(id).inputs[slot];
      mark(link, "use");
      uses.push(link);
      edges.push([def, link, "use"]);
    }
    for (const [id, slot, dest] of data.bindings || []) {
      const source = nodes[id].args[slot];
      if (dest !== index && source !== index) continue;
      const link = rows.get(id).inputs[slot], target = outputLinks.get(dest);
      if (dest === index) {
        incoming.push(link);
        if (source !== index) {
          mark(link, "binding");
          const producer = outputLinks.get(source);
          if (producer) {
            mark(producer, "binding");
            edges.push([producer, link, "use"]);
          }
        }
      } else {
        outgoing.push(target);
        mark(target, "binding");
      }
      edges.push([link, target, "bind"]);
    }
    const jump = button("ir-definition", value.name, () => reveal(def));
    jump.title = "Go to definition of " + value.name;
    summary.append(jump, element("span", "ir-muted", value.type));
    function step(kind, text, links) {
      let next = 0;
      const control = button(kind, links.length + " " + text, () => {
        reveal(links[next]);
        next = (next + 1) % links.length;
      });
      control.disabled = !links.length;
      control.title = "Jump to next " + (kind === "ir-direct" ? "use" : text + " value");
      summary.append(control);
    }
    step("ir-direct", uses.length === 1 ? "use" : "uses", uses);
    if (incoming.length) step("ir-binding", "incoming", incoming);
    if (outgoing.length) step("ir-binding", "outgoing", outgoing);
    if (outside) summary.append("+" + outside + " untraced");
    summary.append(button("ir-clear", "Clear", () => select(null)));
    paint();
  }
  root.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (selected != null) select(null);
    else if (current) {
      current.name.focus();
      close();
    }
  });
  root.replaceChildren(controls, summary, board);
  select(null);
  new ResizeObserver(paint).observe(board);
}

// Draw in a dedicated gutter so arrows never obscure the instructions.
function drawValueArrows(svg, tree, edges) {
  const bounds = svg.getBoundingClientRect();
  if (!bounds.width) return;
  const x = tree.getBoundingClientRect().right - bounds.left + 2;
  const paths = [], ports = new Map();
  const center = rect => rect.top + rect.height / 2 - bounds.top;
  for (const [a, b, kind] of edges) {
    const from = a.getBoundingClientRect(), to = b.getBoundingClientRect();
    if (!from.height || !to.height) continue; // Folded subtree.
    paths.push({ from: center(from), to: center(to), kind });
  }
  // Nest short hops inside longer ones. At a shared row route upward
  // edges from the top down and downward edges from the bottom up.
  const span = edge => Math.abs(edge.from - edge.to);
  paths.sort((a, b) => span(a) - span(b));
  for (const { from, to } of paths) {
    for (const y of [from, to]) {
      if (!ports.has(y)) ports.set(y, { count: 0, top: 0, bottom: 0 });
      ports.get(y).count++;
    }
  }
  function offset(y, up) {
    const p = ports.get(y);
    const n = up ? p.top++ : p.count - 1 - p.bottom++;
    return y + (n - (p.count - 1) / 2) * Math.min(10, 22 / p.count);
  }
  const space = bounds.width - x - 24;
  const gap = Math.min(12, space / Math.max(1, paths.length - 1));
  paths.forEach(({ from, to, kind }, i) => {
    const start = offset(from, from > to), end = offset(to, from <= to);
    const side = end > start ? 1 : -1, r = Math.min(6, Math.abs(end - start) / 3);
    const right = x + 18 + i * gap;
    const dot = document.createElementNS(svg.namespaceURI, "circle");
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", start);
    dot.setAttribute("r", 2.5);
    dot.dataset.kind = kind;
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("class", "ir-edge");
    path.dataset.kind = kind;
    path.setAttribute("d", `M${x} ${start} H${right-r} q${r} 0 ${r} ${side*r}
      V${end-side*r} q0 ${side*r} ${-r} ${side*r} H${x+2}`);
    const tip = document.createElementNS(svg.namespaceURI, "path");
    tip.setAttribute("d", `M${x} ${end} l7 -4 v8 z`);
    tip.dataset.kind = kind;
    svg.append(dot, path, tip);
  });
}
