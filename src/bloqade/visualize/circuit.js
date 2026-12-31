// Count alternatives without constructing their Cartesian product. A sequence
// multiplies counts and a branch adds them. Indexing uses the same arithmetic.
function circuitPaths(nodes) {
  const counts = new Map();
  function count(seq) {
    if (!counts.has(seq)) {
      let size = 1n;
      for (const node of seq) {
        let n = 1n;
        if (node.kind === "if") n = count(node.then) + count(node.else);
        if (node.kind === "call") n = count(node.body);
        if (node.kind === "loop") {
          if (node.iterations) {
            for (const body of node.iterations) n *= count(body);
          } else n = count(node.body) ** BigInt(node.count ?? 1);
        }
        counts.set(node, n);
        size *= n;
      }
      counts.set(seq, size);
    }
    return counts.get(seq);
  }

  function select(index) {
    const choices = [];
    let call = 0;
    // stride counts suffixes outside this sequence. Changing a decision
    // keeps the prefix and independent choices after its join unchanged.
    function visit(seq, rank, stride) {
      const result = [];
      let rest = count(seq);
      for (const node of seq) {
        rest /= counts.get(node);
        let local = rank / rest;
        rank %= rest;
        const step = rest * stride;
        if (node.kind === "if") {
          const split = count(node.then), yes = local < split;
          choices.push({
            label: node.label, yes, other: index + ((yes ? split : 0n) - local) * step,
          });
          result.push({
            kind: "branch", name: (yes ? "If " : "Else ") + node.label,
            body: visit(yes ? node.then : node.else, yes ? local : local - split, step),
          });
        } else if (node.kind === "call") {
          result.push({ ...node, callId: call++, body: visit(node.body, local, step) });
        } else if (node.kind === "loop") {
          let tail = counts.get(node);
          const times = node.iterations?.length ?? node.count ?? 1;
          for (let i = 0; i < times; i++) {
            const body = node.iterations?.[i] ?? node.body;
            tail /= count(body);
            result.push({
              kind: "loop", name: node.count == null ? "Loop × ?" : `Loop ${i+1}/${node.count}`,
              body: visit(body, local / tail, step * tail),
            });
            local %= tail;
          }
        } else result.push(node);
      }
      return result;
    }
    return { items: visit(nodes, index, 1n), choices };
  }
  return { count: count(nodes), select };
}

function renderCircuit(root, data) {
  const paths = circuitPaths(data.nodes);
  const { wires } = data;
  let current = 0n, compare = false, expanded = false;
  const overrides = new Set();
  function add(parent, tag, cls, text) {
    const el = document.createElement(tag);
    el.className = cls;
    if (text != null) el.textContent = text;
    parent.append(el);
    return el;
  }
  function button(parent, cls, title, action) {
    const el = add(parent, "button", cls, title);
    el.onclick = action;
    return el;
  }
  const tools = add(root, "div", "vc-toolbar");
  const stepper = add(tools, "div", "vc-stepper");
  const page = () => compare ? 4n : 1n;
  const prev = button(stepper, "", "←", () => go(current - page()));
  prev.setAttribute("aria-label", "Previous path");
  const label = add(stepper, "label", "", "Path ");
  const field = add(label, "input", "");
  field.inputMode = "numeric";
  field.setAttribute("aria-label", "Path number");
  field.onchange = () => go(/^\d+$/.test(field.value) ? BigInt(field.value) - 1n : current);
  field.onkeydown = e => { if (e.key === "Enter") field.blur(); };
  field.maxLength = String(paths.count).length;
  add(stepper, "span", "", "of " + paths.count);
  const next = button(stepper, "", "→", () => go(current + page()));
  next.setAttribute("aria-label", "Next path");
  const multi = button(tools, "", "Compare paths", () => {
    compare = !compare;
    go(current);
  });
  if (paths.count === 1n) {
    multi.hidden = stepper.hidden = true;
  } else {
    add(root, "div", "vc-info", "Structural alternatives. Conditions may rule out some paths.");
  }
  const calls = button(tools, "", "Expand calls", () => {
    expanded = !expanded;
    overrides.clear();
    go(current);
  });
  const panel = add(root, "div", "vc-panel");
  if (data.warnings.length) {
    const notes = add(root, data.warnings.length > 1 ? "details" : "div", "vc-notes");
    add(notes, data.warnings.length > 1 ? "summary" : "span", "", "Partial circuit · " + data.warnings[0]);
    if (data.warnings.length > 1) {
      const list = add(notes, "ul", "");
      for (const warning of data.warnings.slice(1)) add(list, "li", "", warning);
    }
  }

  function go(n) {
    current = n < 0n ? 0n : n >= paths.count ? paths.count - 1n : n;
    field.value = String(current + 1n);
    prev.disabled = current === 0n;
    next.disabled = current + page() >= paths.count;
    multi.setAttribute("aria-pressed", String(compare));
    calls.textContent = expanded ? "Collapse calls" : "Expand calls";
    calls.hidden = true;
    panel.replaceChildren();
    for (let i = current; i < paths.count && i < current + page(); i++) draw(i);
  }

  function draw(index) {
    const { choices, items } = paths.select(index);
    const row = add(panel, "article", "vc-path");
    if (choices.length) {
      const conditions = add(row, "div", "vc-decisions");
      add(conditions, "strong", "", "Path " + (index + 1n));
      for (const { label, yes, other } of choices) {
        const b = button(conditions, "vc-decision", label + (yes ? " · then" : " · else"), () => go(other));
        b.dataset.arm = yes ? "then" : "else";
        b.title = "Switch branch";
      }
    }
    const notes = new Set();
    const columns = [], groups = [];
    let depth = 0, barrier = true;
    // Adjacent gates can share a layer only when their complete drawing
    // spans are disjoint. Never reorder through a measurement or a call.
    function layout(seq, level) {
      for (const node of seq) {
        if (node.kind === "note") {
          notes.add(node.label);
          barrier = true;
          continue;
        }
        const call = node.kind === "call";
        let key, toggle;
        if (call) {
          calls.hidden = false;
          key = index + ":" + node.callId;
          toggle = () => {
            if (overrides.has(key)) overrides.delete(key);
            else overrides.add(key);
            const left = row.querySelector(".vc-scroll").scrollLeft;
            go(current);
            panel.children[Number(index-current)].querySelector(".vc-scroll").scrollLeft = left;
          };
        }
        if (node.kind === "loop" || node.kind === "branch" || (call && (expanded !== overrides.has(key)))) {
          barrier = true;
          const start = columns.length;
          depth = Math.max(depth, level + 1);
          layout(node.body, level + 1);
          if (start < columns.length) {
            if (columns.length === start + 1)
              columns[start].width = Math.max(columns[start].width, Math.min(174, 26 + 7 * node.name.length));
            groups.push({ start, end: columns.length, level, name: node.name, toggle });
          }
          barrier = true;
          continue;
        }
        if (!node.wires.length) continue;
        const low = Math.min(...node.wires), high = Math.max(...node.wires);
        const span = Array.from({ length: high - low + 1 }, (_, i) => low + i);
        let column = columns.at(-1);
        if (barrier || call || span.some(i => column.used.has(i))) {
          column = { used: new Set(), gates: [], width: 70 };
          columns.push(column);
        }
        span.forEach(i => column.used.add(i));
        const param = node.result || node.params?.join(", ") || "";
        const length = Math.max(node.name.length + (call ? 3 : 0), param.length);
        const width = Math.min(158, Math.max(36, length * 8 + 14));
        column.width = Math.max(column.width, width + 24);
        column.gates.push({ node, width, param, low, high, toggle });
        barrier = call;
      }
    }
    layout(items, 0);
    const scroll = add(row, "div", "vc-scroll");
    const board = add(scroll, "div", "vc-board");
    const details = add(row, "div", "vc-info");
    details.setAttribute("aria-live", "polite");
    const pitch = 54, top = 38 + depth * 24;
    const y = i => top + i * pitch;
    const offset = Math.max(56, ...wires.map(w => Math.min(w.length, 24) * 8 + 26));
    const x = [offset];
    for (const c of columns) x.push(x.at(-1) + c.width);
    board.style.width = x.at(-1) + 20 + "px";
    board.style.height = y(Math.max(0, wires.length - 1)) + 38 + "px";
    wires.forEach((w,i) => {
      const line = add(board, "div", "vc-wire");
      line.style.top = y(i) + "px";
      const text = add(line, "span", "", w.length > 24 ? w.slice(0, 22) + "…" : w);
      text.title = w;
    });
    if (!columns.length) {
      add(row, "div", "vc-info", "No resolved gates on this path.");
      if (!wires.length) scroll.hidden = true;
    }
    for (const {start, end, level, name, toggle} of groups.reverse()) {
      const box = add(board, "div", "vc-group");
      const pad = 3 + Math.min(level * 2, 7);
      box.style.cssText = `left:${x[start]+pad}px;width:${x[end]-x[start]-2*pad}px;top:${8+level*24}px;bottom:${6+level*2}px`;
      const title = toggle ? button(box, "", "− " + name, toggle) : add(box, "span", "", name);
      title.title = name;
    }
    const short = s => s.length > 17 ? s.slice(0, 16) + "…" : s;
    columns.forEach(({gates,width}, i) => {
      const mid = x[i] + width / 2;
      for (const {node, width, param, low, high, toggle} of gates) {
        const {name, wires: operands} = node;
        const info = name + (param ? " (" + param + ")" : "") + " · " + operands.map(j => wires[j]).join(", ");
        const swap = name === "Swap";
        const target = operands.at(-1);
        if (!toggle && operands.length > 1) {
          const line = add(board, "div", "vc-connection");
          line.style.cssText = `left:${mid-1}px;top:${y(low)}px;height:${y(high)-y(low)}px`;
          for (const wire of operands.slice(0, -1)) {
            const dot = add(board, "span", swap ? "vc-cross" : "vc-dot", swap ? "×" : "");
            dot.style.cssText = `left:${mid}px;top:${y(wire)}px`;
          }
        }
        const gate = button(board, "vc-gate", "", toggle || (() => {
          board.querySelector(".chosen")?.classList.remove("chosen");
          gate.classList.add("chosen");
          details.textContent = info;
        }));
        gate.title = info;
        gate.setAttribute("aria-label", info);
        gate.dataset.gate = name;
        gate.classList.toggle("call", !!toggle);
        gate.classList.toggle("readout", name === "Measure" || name === "Reset");
        const height = toggle ? y(high) - y(low) + 36 : 36;
        gate.style.cssText = `left:${mid-width/2}px;top:${y(toggle ? low : target)-18}px;width:${width}px;height:${height}px`;
        add(gate, "span", "", swap ? "×" : short(name.replace(/^C+(?=[XYZ]$)/, "")));
        if (param) add(gate, "small", "", short(param));
      }
    });
    if (paths.count > 1n && notes.size) add(row, "div", "vc-notes", Array.from(notes).join(" · "));
  }
  go(0n);
}
