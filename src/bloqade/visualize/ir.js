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
  function valueLink(index) {
    if (index == null) return element("span", "ir-muted", "Outside snapshot");
    const value = values[index];
    if (value.deleted) return element("span", "ir-warning", "Deleted SSA value");
    const owner = definitions.get(index);
    const link = button("ir-use", value.name, () => inspect(owner, true));
    link.disabled = !owner;
    if (owner) link.setAttribute("aria-label", "Find definition of " + value.name);
    link.title = value.type + " · " + (owner ? nodes[owner].name : "Outside method");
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
    const toggle = button("ir-fold", "", () => expand(nested.hidden));
    if (node.children.length) expand(true);
    else toggle.hidden = true;
    rows.set(id, { name, row, expand });
    item.append(row);
    row.append(toggle);
    if (node.kind === "Statement" && node.outputs.length) {
      row.append(...node.outputs.map(valueLink), "=");
    }
    row.append(name);
    if (node.kind === "Block") row.append(...node.outputs.map(valueLink));
    if (node.args) row.append(...node.args.map(valueLink));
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
  const method = button("ir-fold", "", () => expandMethod(tree.hidden));
  function expandMethod(open) {
    tree.hidden = !open;
    method.setAttribute("aria-expanded", String(open));
    method.setAttribute("aria-label", (open ? "Fold " : "Expand ") + "method");
  }
  function expandAll(open) {
    close();
    expandMethod(true);
    for (const row of rows.values()) row.expand(open);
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
  tree.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && current) {
      current.name.focus();
      close();
    }
  });
  root.replaceChildren(controls, tree);
}
