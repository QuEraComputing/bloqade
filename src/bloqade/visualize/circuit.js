// Count alternatives without constructing their Cartesian product. A sequence
// multiplies counts and a branch adds them. Indexing uses the same arithmetic.
function circuitPaths(nodes) {
  const counts = new Map();
  const condition = label => label.replace(/^IsOne\((m\d+)\)$/, "$1 = 1");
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

  function select(index, allBranches) {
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
        if (allBranches && node.kind === "if") {
          // Walk each arm once. The shared continuation stays in this sequence.
          result.push({
            ...node, label: condition(node.label),
            then: visit(node.then, 0n, 1n), else: visit(node.else, 0n, 1n),
          });
        } else if (node.kind === "if") {
          const split = count(node.then), yes = local < split;
          choices.push({
            label: condition(node.label), yes, other: index + ((yes ? split : 0n) - local) * step,
          });
          result.push({
            kind: "branch", name: (yes ? "If " : "Else ") + condition(node.label),
            body: visit(yes ? node.then : node.else, yes ? local : local - split, step),
          });
        } else if (node.kind === "call") {
          result.push({
            ...node, callId: call++, conditional: counts.get(node) > 1n,
            body: visit(node.body, local, step),
          });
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
  let current = 0n, compare = false, expanded = null;
  let allBranches = paths.count > 1n;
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
  const summary = wires.length + (wires.length === 1 ? " wire" : " wires");
  const hint = add(tools, "span", "vc-info", summary);
  if (paths.count > 1n) {
    const count = paths.count.toLocaleString("en-US");
    hint.textContent += " · " + (count.length > 16 ? "Many" : count) + " paths";
    hint.title = count + " structural paths. Conditions may rule out some paths.";
  }
  const mode = button(tools, "vc-mode", "", () => {
    allBranches = !allBranches;
    go(current);
  });
  mode.hidden = paths.count === 1n;
  const stepper = add(tools, "div", "vc-stepper");
  const page = () => compare && !allBranches ? 4n : 1n;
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
  const multi = button(tools, "vc-compare", "Compare paths", () => {
    compare = !compare;
    go(current);
  });
  const caveat = add(root, "div", "vc-info", "Structural alternatives. Conditions may rule out some paths.");
  let canExpand;
  const calls = button(tools, "vc-calls", "Expand calls", () => {
    expanded = canExpand;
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
    mode.textContent = allBranches ? "Explore paths" : "All branches";
    hint.hidden = !allBranches && paths.count > 1n;
    caveat.hidden = multi.hidden = stepper.hidden = allBranches || paths.count === 1n;
    field.value = String(current + 1n);
    prev.disabled = current === 0n;
    next.disabled = current + page() >= paths.count;
    multi.setAttribute("aria-pressed", String(compare));
    canExpand = false;
    calls.hidden = true;
    panel.replaceChildren();
    if (allBranches) draw(0n);
    else for (let i = current; i < paths.count && i < current + page(); i++) draw(i);
    calls.textContent = canExpand ? "Expand calls" : "Collapse calls";
  }

  function draw(index) {
    const { choices, items } = paths.select(index, allBranches);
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
    function arm(body, label, level) {
      const start = columns.length;
      barrier = true;
      layout(body, level + 1);
      if (!body.length) label += " · idle";
      else if (columns.length === start || body.some(n => n.kind === "note")) label += " · partial";
      if (columns.length === start) columns.push({ gates: [], width: 70 });
      // Reserve header space even for an empty arm or a long condition.
      const width = columns.slice(start).reduce((sum, c) => sum + c.width, 0);
      columns[start].width += Math.max(0, Math.min(260, 30 + 7 * label.length) - width);
      barrier = true;
      return { start, label };
    }
    // Adjacent gates can share a layer only when their complete drawing
    // spans are disjoint. Never reorder through a measurement or a call.
    function layout(seq, level) {
      for (const node of seq) {
        if (node.kind === "note") {
          notes.add(node.label);
          barrier = true;
          continue;
        }
        if (node.kind === "if") {
          depth = Math.max(depth, level + 1);
          const yes = arm(node.then, "If " + node.label, level);
          const no = arm(node.else, "Else", level);
          groups.push({ start: yes.start, end: columns.length, level, yes, no });
          continue;
        }
        const call = node.kind === "call";
        let open, toggle;
        if (call && node.wires.length) {
          calls.hidden = false;
          const key = (allBranches ? "all" : index) + ":" + node.callId;
          open = (expanded ?? (allBranches && node.conditional)) !== overrides.has(key);
          if (!open) canExpand = true;
          toggle = () => {
            if (overrides.has(key)) overrides.delete(key);
            else overrides.add(key);
            const left = row.querySelector(".vc-scroll").scrollLeft;
            go(current);
            panel.children[allBranches ? 0 : Number(index-current)].querySelector(".vc-scroll").scrollLeft = left;
          };
        }
        if (node.kind === "loop" || node.kind === "branch" || (call && (open || !node.wires.length))) {
          barrier = true;
          const start = columns.length;
          depth = Math.max(depth, level + 1);
          layout(node.body, level + 1);
          if (start < columns.length) {
            if (columns.length === start + 1)
              columns[start].width = Math.max(columns[start].width, Math.min(174, 26 + 7 * node.name.length));
            groups.push({ start, end: columns.length, level, name: node.name, toggle, kind: node.kind });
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
        const width = node.result ? 38 + param.length * 7 :
          Math.min(158, Math.max(36, length * 8 + 16));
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
    const pitch = 56, top = 38 + depth * 26;
    const y = i => top + i * pitch;
    const offset = Math.max(60, ...wires.map(w => Math.min(w.length, 24) * 8 + 40));
    const x = [offset];
    for (const c of columns) x.push(x.at(-1) + c.width);
    board.style.width = x.at(-1) + 20 + "px";
    board.style.height = y(Math.max(0, wires.length - 1)) + 38 + "px";
    const lines = wires.map((w,i) => {
      const line = add(board, "div", "vc-wire");
      line.style.top = y(i) + "px";
      line.style.setProperty("--position", i / Math.max(1, wires.length - 1));
      const text = add(line, "span", "", w.length > 24 ? w.slice(0, 22) + "…" : w);
      text.title = w;
      return line;
    });
    if (!columns.length) {
      add(row, "div", "vc-info", "No resolved gates on this path.");
      if (!wires.length) scroll.hidden = true;
    }
    // Read left to right, with each frame before any frames inside it.
    groups.sort((a, b) => a.start - b.start || a.level - b.level);
    for (const {start, end, level, name, toggle, yes, no, kind} of groups) {
      const box = add(board, "div", "vc-group");
      const pad = 3 + Math.min(level * 2, 7);
      box.style.cssText = `left:${x[start]+pad}px;width:${x[end]-x[start]-2*pad}px;top:${10+level*26}px;bottom:${6+pad}px`;
      if (yes) {
        box.classList.add("vc-conditional");
        box.setAttribute("role", "group");
        box.setAttribute("aria-label", yes.label + " or " + no.label);
        box.style.gridTemplateColumns = `${x[no.start]-x[start]-pad-1}px 1fr`;
        for (const {label} of [yes, no]) {
          const side = add(box, "div", "vc-arm");
          add(side, "span", "", label).title = label;
        }
        continue;
      }
      box.dataset.kind = kind;
      const title = toggle ? button(box, "", "− " + name, toggle) : add(box, "span", "", name);
      title.title = name;
    }
    const short = s => s.length > 17 ? s.slice(0, 16) + "…" : s;
    let pinned, selected;
    function highlight(gate) {
      for (const line of lines) line.classList.remove("active");
      if (gate) for (const wire of gate.wires) lines[wire].classList.add("active");
    }
    columns.forEach(({gates,width}, i) => {
      const mid = x[i] + width / 2;
      for (const {node, width, param, low, high, toggle} of gates) {
        const {name, wires: operands} = node;
        const info = name + (param ? " (" + param + ")" : "") + " · " + operands.map(j => wires[j]).join(", ");
        const swap = !toggle && name === "Swap";
        const target = operands.at(-1);
        if (!toggle && operands.length > 1) {
          const line = add(board, "div", "vc-connection");
          line.style.cssText = `left:${mid-1}px;top:${y(low)}px;height:${y(high)-y(low)}px`;
        }
        const gate = button(board, "vc-gate", "", toggle || (() => {
          // Repeated loop iterations can share an IR node, but not a button.
          selected?.setAttribute("aria-pressed", "false");
          selected = selected === gate ? null : gate;
          pinned = selected && node;
          gate.setAttribute("aria-pressed", String(!!pinned));
          details.textContent = pinned ? info : "";
          highlight(pinned);
        }));
        gate.onmouseenter = gate.onfocus = () => highlight(node);
        gate.onmouseleave = gate.onblur = () => highlight(pinned);
        gate.title = toggle ? "Expand " + info : info;
        if (!toggle) gate.setAttribute("aria-pressed", "false");
        gate.setAttribute("aria-label", gate.title);
        gate.dataset.gate = name;
        gate.classList.toggle("call", !!toggle);
        gate.classList.toggle("readout", !!node.result);
        const height = toggle ? y(high) - y(low) + 36 : 36;
        gate.style.cssText = `left:${mid-width/2}px;top:${y(toggle ? low : target)-18}px;width:${width}px;height:${height}px`;
        if (!toggle) {
          // Both ends of a multi-wire gate share one click and focus target.
          for (const wire of operands.slice(0, -1)) {
            const dot = add(gate, "span", swap ? "vc-cross" : "vc-dot");
            dot.style.top = `calc(50% + ${y(wire)-y(target)}px)`;
          }
        }
        if (toggle) {
          // Leave untouched wires visible when a call skips a register.
          gate.classList.toggle("sparse", operands.length < high - low + 1);
          for (const wire of operands) {
            const pin = add(gate, "span", "vc-pin");
            pin.style.top = 17 + (wire - low) * pitch + "px";
          }
          add(gate, "span", "vc-call-name", short(name));
        } else if (node.result) {
          const meter = document.createElementNS("http://www.w3.org/2000/svg", "svg");
          meter.setAttribute("viewBox", "0 0 24 24");
          meter.setAttribute("aria-hidden", "true");
          for (const d of ["M3 17a9 9 0 0 1 18 0", "M12 17l6-12"]) {
            const path = document.createElementNS(meter.namespaceURI, "path");
            path.setAttribute("d", d);
            meter.append(path);
          }
          gate.append(meter);
          add(gate, "small", "", param);
        } else if (swap || name === "CX" || name === "CZ" || name === "CCZ") {
          add(gate, "span", swap ? "vc-cross" : name === "CX" ? "vc-target" : "vc-phase");
        } else {
          const label = add(gate, "span", "vc-symbol");
          if (/^R[xyz]$/.test(name)) {
            label.textContent = "R";
            add(label, "sub", "", name[1]);
          } else label.textContent = name === "CY" ? "Y" : short(name.replace(/^Sqrt([XY])/, "√$1"));
          if (param) add(gate, "small", "", short(param));
        }
      }
    });
    if (!allBranches && paths.count > 1n && notes.size) add(row, "div", "vc-notes", Array.from(notes).join(" · "));
  }
  go(0n);
}
