// Execute the packaged controller with a minimal DOM/Plotly event fixture.
// Browser rendering remains a separate integration check.
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');

const source = readFileSync(path.join(
  __dirname, '../../../src/bloqade/gemini/visualize/_arch_interactive.js'
), 'utf8');

function fixture(occupied, debuggerOptions = {}) {
  const {
    frameNames = ['step-0'],
    hasSlider = false,
    activeStep = 0
  } = debuggerOptions;
  class Element {
    constructor() {
      this.style = {};
      this.attributes = {};
      this.children = [];
      this.isConnected = true;
      this.offsetWidth = 100;
      this.offsetHeight = 40;
    }
    setAttribute(name, value) { this.attributes[name] = value; }
    addEventListener(name, handler) { this[name] = handler; }
    appendChild(child) { this.children.push(child); }
    remove() { this.isConnected = false; }
  }
  const overlay = new Element();
  const hover = new Element();
  const events = {};
  const domEvents = {};
  const siteData = [0, 0, 0, 0, 0];
  const atomData = [7, ...siteData, ''];
  const plot = new Element();
  plot.focus = () => { plot.focused = true; };
  plot.clientWidth = 600;
  plot.clientHeight = 400;
  plot.layout = {font: {color: 'black'}, meta: {
    archVisualizerSiteTraceIndex: 0,
    archVisualizerSiteLanePreviewMode: 'hover',
    archVisualizerSiteLanePathRefs: {'0,0,0': [[0, false]]},
    archVisualizerSiteLanePaths: [{
      exactX: [0, 1], exactY: [0, 0], color: 'red', dash: 'dash'
    }],
    bloqadePlotlyDebugger: {frameNames}
  }};
  if (hasSlider) {
    plot.layout.sliders = [{active: activeStep}];
  }
  plot.data = [{x: [0], y: [0], customdata: [siteData]}];
  if (occupied) {
    plot.data.push({meta: {bloqadeTraceKind: 'atom'}, customdata: [atomData], x: [0], y: [0]});
  }
  plot._fullLayout = {
    xaxis: {_offset: 10, _length: 500, l2p: (x) => 100 * x},
    yaxis: {_offset: 20, _length: 300, l2p: (y) => 100 * y}
  };
  if (debuggerOptions.denseCircuit) {
    plot.data.push({
      meta: {bloqadeTraceKind: 'circuitGate'},
      marker: {symbol: ['square', 'circle', 'diamond'], size: [22, 11, 26]},
      mode: 'markers+text', text: ['Rz', '', 'R']
    });
    plot.layout.yaxis2 = {
      tickvals: [0, -1, -2, -3, -4, -5],
      ticktext: ['q0', 'q2', 'q4', 'q6', 'q8', 'q10']
    };
    plot._fullLayout.xaxis2 = {_length: 600, range: [0, 12]};
    plot._fullLayout.yaxis2 = {_length: 36, range: [-5.5, 0.5]};
  }
  plot.querySelector = (selector) => {
    if (selector === '[data-arch-visualizer-path-overlays]') return overlay;
    if (selector === '.hoverlayer') return hover;
    if (selector === '.slider-rail-rect' && hasSlider) {
      return {getBoundingClientRect: () => ({left: 110, right: 490, top: 340, height: 5})};
    }
    // Bus panel construction is unrelated to the hover event under test.
    if (selector === '[data-arch-visualizer-bus-selectors]') return new Element();
    return null;
  };
  plot.on = (name, handler) => { (events[name] ??= []).push(handler); };
  const domOptions = {};
  plot.addEventListener = (name, handler, options) => {
    (domEvents[name] ??= []).push(handler);
    (domOptions[name] ??= []).push(options);
  };
  plot.getBoundingClientRect = () => ({left: 0, top: 0});
  const animateCalls = [];
  const relayoutCalls = [];
  const updateCalls = [];
  vm.runInNewContext(source, {
    document: {
      getElementById: () => plot,
      createElement: () => new Element(),
      createElementNS: () => new Element()
    },
    window: {
      setTimeout: (callback) => callback(),
      Plotly: {
        update: (_plot, data, layout, indices) => {
          updateCalls.push(plain({data, layout, indices}));
          return Promise.resolve();
        },
        animate: (_plot, frames, options) => {
          animateCalls.push({frames, options});
          return Promise.resolve();
        },
        relayout: (_plot, update) => {
          relayoutCalls.push(update);
          if (plot.layout.sliders && 'sliders[0].active' in update) {
            plot.layout.sliders[0].active = update['sliders[0].active'];
          }
          return Promise.resolve();
        }
      }
    }
  });
  return {
    plot, overlay, siteData, atomData, domEvents, domOptions, animateCalls, relayoutCalls,
    updateCalls,
    emit: (name, event) => events[name].forEach((handler) => handler(event)),
    move: (event) => domEvents.mousemove.forEach((handler) => handler(event)),
    leave: () => domEvents.mouseleave.forEach((handler) => handler()),
    click: (target) => domEvents.click.forEach((handler) => handler({target})),
    keydown: (event) => domEvents.keydown.forEach((handler) => handler(event)),
    stepButtons: plot.children.filter((child) => 'aria-label' in child.attributes),
    lanes: () => overlay.children.filter((element) =>
      element.isConnected && 'data-arch-visualizer-site-lane' in element.attributes
    )
  };
}

function keyEvent(key, target) {
  return {
    key,
    target,
    prevented: false,
    preventDefault() { this.prevented = true; }
  };
}

test('interactive multi-frame debugger makes only the plot focusable', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });

  assert.equal(f.plot.attributes.tabindex, '0');
  assert.equal(f.domEvents.keydown.length, 1);
});

test('clicking the debugger plot gives arrow keys figure focus', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });
  f.click({closest: () => null});

  assert.equal(f.plot.focused, true);
});

test('clicking a nested bus control does not take its keyboard focus', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });
  f.click({closest: (selector) => selector.includes('input') ? {} : null});

  assert.equal(f.plot.focused, undefined);
});

test('step buttons follow clicks, playback and keyboard navigation', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true, activeStep: 1
  });
  const [previous, next] = f.stepButtons;
  assert.ok(parseFloat(previous.style.left) < 110);
  assert.ok(parseFloat(next.style.left) > 490);
  assert.equal(previous.attributes['aria-label'], 'Previous step');
  assert.equal(next.attributes['aria-label'], 'Next step');
  assert.equal(previous.disabled, false);
  assert.equal(next.disabled, false);

  next.click();
  assert.deepEqual(plain(f.animateCalls.at(-1).frames), ['step-2']);
  assert.equal(f.plot.layout.sliders[0].active, 2);
  assert.equal(next.disabled, true);

  previous.click();
  assert.deepEqual(plain(f.animateCalls.at(-1).frames), ['step-1']);
  assert.equal(f.plot.layout.sliders[0].active, 1);
  assert.equal(next.disabled, false);

  f.emit('plotly_animatingframe', {name: 'step-0'});
  assert.equal(previous.disabled, true);
  f.keydown(keyEvent('ArrowRight', f.plot));
  assert.equal(previous.disabled, false);
});

test('left and right step once when a navigation button has keyboard focus', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true, activeStep: 1
  });
  const [previous, next] = f.stepButtons;
  const right = keyEvent('ArrowRight', next);
  f.keydown(right);
  assert.equal(right.prevented, true);
  assert.equal(f.plot.layout.sliders[0].active, 2);
  assert.equal(next.disabled, true);
  assert.equal(f.plot.focused, true);

  const left = keyEvent('ArrowLeft', previous);
  f.keydown(left);
  assert.equal(left.prevented, true);
  assert.equal(f.plot.layout.sliders[0].active, 1);
  assert.equal(next.disabled, false);
  assert.deepEqual(f.animateCalls.map((call) => plain(call.frames)),
    [['step-2'], ['step-1']]);
});

test('Home and End jump to the first and last frame of the focused plot', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true, activeStep: 1
  });
  f.keydown(keyEvent('End', {tagName: 'INPUT'}));
  f.keydown({...keyEvent('Home', f.plot), ctrlKey: true});
  assert.equal(f.animateCalls.length, 0);
  for (const [key, index] of [['End', 2], ['Home', 0]]) {
    const event = keyEvent(key, f.plot);
    f.keydown(event);
    assert.equal(event.prevented, true);
    assert.equal(f.plot.layout.sliders[0].active, index);
    assert.deepEqual(plain(f.animateCalls.at(-1).frames), [`step-${index}`]);
  }
});

test('horizontal arrow keys leave browser shortcuts alone', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });
  for (const modifier of ['altKey', 'ctrlKey', 'metaKey', 'shiftKey']) {
    const event = keyEvent('ArrowRight', f.plot);
    event[modifier] = true;
    f.keydown(event);
    assert.equal(event.prevented, false);
  }
  assert.equal(f.animateCalls.length, 0);
});

test('debugger arrow keys navigate every previous and next mapping', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true, activeStep: 1
  });
  const expectedFrameForKey = {
    ArrowLeft: 'step-0', ArrowUp: 'step-0',
    ArrowRight: 'step-2', ArrowDown: 'step-2'
  };

  for (const [key, frameName] of Object.entries(expectedFrameForKey)) {
    f.animateCalls.length = 0;
    f.plot.layout.sliders[0].active = 1;
    f.emit('plotly_animatingframe', {name: 'step-1'});
    const event = keyEvent(key, f.plot);
    f.keydown(event);
    assert.equal(f.animateCalls.length, 1, key);
    assert.deepEqual(plain(f.animateCalls[0].frames), [frameName], key);
    assert.equal(event.prevented, true, key);
  }
});

test('debugger arrow navigation starts at the active slider step', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true, activeStep: 1
  });
  const event = keyEvent('ArrowRight', f.plot);

  f.keydown(event);

  assert.deepEqual(plain(f.animateCalls[0].frames), ['step-2']);
  assert.deepEqual(plain(f.relayoutCalls), [{'sliders[0].active': 2}]);
});

test('debugger arrow navigation clamps at both ends and prevents scrolling', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });

  const first = keyEvent('ArrowLeft', f.plot);
  f.keydown(first);
  const last = keyEvent('ArrowRight', f.plot);
  f.keydown(last);
  const beyondLast = keyEvent('ArrowDown', f.plot);
  f.keydown(beyondLast);

  assert.deepEqual(
    f.animateCalls.map((call) => plain(call.frames)),
    [['step-0'], ['step-1'], ['step-1']]
  );
  assert.equal(first.prevented, true);
  assert.equal(last.prevented, true);
  assert.equal(beyondLast.prevented, true);
});

test('debugger arrow navigation ignores nested controls without preventing default', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1'], hasSlider: true
  });
  const event = keyEvent('ArrowRight', {});

  f.keydown(event);

  assert.equal(f.animateCalls.length, 0);
  assert.equal(event.prevented, false);
});

test('single-frame and autoplay debuggers remain unfocusable and inactive', () => {
  const singleFrame = fixture(false, {
    frameNames: ['step-0'], hasSlider: true
  });
  const autoplay = fixture(false, {
    frameNames: ['step-0', 'step-1']
  });

  for (const f of [singleFrame, autoplay]) {
    assert.equal(f.plot.attributes.tabindex, undefined);
    assert.equal(f.domEvents.keydown, undefined);
    assert.equal(f.stepButtons.length, 0);
  }
});

test('direct frame animation synchronizes the debugger arrow navigation state', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true
  });
  f.emit('plotly_animatingframe', {name: 'step-2'});
  const event = keyEvent('ArrowUp', f.plot);

  f.keydown(event);

  assert.deepEqual(plain(f.animateCalls[0].frames), ['step-1']);
  assert.deepEqual(plain(f.relayoutCalls[0]), {'sliders[0].active': 2});
});

test('Play steps refreshes the slider after Plotly updates its active value', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true
  });

  // Plotly can update the layout value before the external frame listener runs.
  // The visible slider still needs the relayout request for this frame.
  f.plot.layout.sliders[0].active = 1;
  f.emit('plotly_animatingframe', {name: 'step-1'});

  assert.deepEqual(plain(f.relayoutCalls), [{'sliders[0].active': 1}]);
});

test('Play steps refreshes after a jump whose frame event did not arrive', async () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2'], hasSlider: true
  });
  f.keydown(keyEvent('ArrowRight', f.plot));
  await Promise.resolve();
  await Promise.resolve();

  f.plot.layout.sliders[0].active = 0;
  f.emit('plotly_animatingframe', {name: 'step-1'});

  assert.deepEqual(plain(f.relayoutCalls), [
    {'sliders[0].active': 1},
    {'sliders[0].active': 1}
  ]);
});

test('click-to-jump updates the debugger arrow navigation state', () => {
  const f = fixture(false, {
    frameNames: ['step-0', 'step-1', 'step-2', 'step-3'], hasSlider: true
  });
  f.plot.data.push({meta: {bloqadeTraceKind: 'circuitGate'}});
  f.emit('plotly_click', {points: [{curveNumber: 1, customdata: [2]}]});
  const event = keyEvent('ArrowRight', f.plot);

  f.keydown(event);

  assert.deepEqual(
    f.animateCalls.map((call) => plain(call.frames)),
    [['step-2'], ['step-3']]
  );
});

test('pointer proximity previews a site even when another overlay captures hover', () => {
  const f = fixture(true);
  f.move({clientX: 10, clientY: 20});
  assert.equal(f.lanes().length, 1);
  const tooltip = f.plot.children.find((child) =>
    'data-arch-visualizer-lane-tooltip' in child.attributes
  );
  assert.match(tooltip.innerHTML, /atom 7/);
  f.emit('plotly_hover', {points: [], event: {clientX: 10, clientY: 20}});
  assert.equal(tooltip.style.display, 'block');
  f.move({clientX: 300, clientY: 300});
  assert.equal(f.lanes().length, 0);
  assert.equal(tooltip.style.display, 'none');
});

test('dense circuits thin labels and resize gates until zoomed in', () => {
  const f = fixture(false, {denseCircuit: true});
  assert.equal(f.updateCalls.length, 1);
  const {data, layout, indices} = f.updateCalls[0];
  assert.deepEqual(indices, [1]);
  assert.equal(data.mode, 'markers');
  assert.ok(data['marker.size'][0].every((size) => size > 0 && size < 6));
  assert.deepEqual(layout['yaxis2.tickvals'], [0, -3]);
  assert.deepEqual(layout['yaxis2.ticktext'], ['q0', 'q6']);
  // Plotly.update and subsequent animation frames trigger afterplot too.
  f.emit('plotly_afterplot');
  assert.equal(f.updateCalls.length, 1);

  f.plot._fullLayout.yaxis2.range = [-1, 0];
  f.emit('plotly_afterplot');
  const zoomed = f.updateCalls.at(-1);
  assert.equal(zoomed.data.mode, 'markers+text');
  assert.deepEqual(zoomed.data['marker.size'], [[22, 11, 26]]);
  assert.deepEqual(zoomed.layout['yaxis2.ticktext'], f.plot.layout.yaxis2.ticktext);

  // Resizing a narrow notebook can crowd columns even with enough row space.
  f.plot._fullLayout.xaxis2._length = 96;
  f.emit('plotly_afterplot');
  assert.equal(f.updateCalls.at(-1).data.mode, 'markers');
  assert.ok(f.updateCalls.at(-1).data['marker.size'][0].every((size) => size < 8));
});

test('previews follow the selected endpoint in either direction', () => {
  const f = fixture(false);
  const meta = f.plot.layout.meta;
  Object.assign(meta.archVisualizerSiteLanePaths[0], {
    source: '(0, 0, 0)', destination: '(0, 0, 1)', previewLabel: 'Site bus 0'
  });
  meta.archVisualizerSiteLanePathRefs['0,0,1'] = [[0, true]];
  f.plot.data[0].x.push(1);
  f.plot.data[0].y.push(0);
  f.plot.data[0].customdata.push([0, 0, 1, 1, 0]);
  for (const [from, to] of [[1, 0], [0, 1]]) {
    f.move({clientX: 10 + 100 * from, clientY: 20});
    const target = f.overlay.children.find((node) =>
      node.isConnected && 'data-arch-visualizer-site-lane-hit-target' in node.attributes
    );
    target.mouseenter({clientX: 60, clientY: 20});
    const tooltip = f.plot.children.find((child) =>
      'data-arch-visualizer-lane-tooltip' in child.attributes
    );
    assert.equal(tooltip.textContent,
      `Site bus 0\nsource: (0, 0, ${from})\ndestination: (0, 0, ${to})`);
  }
});

test('zoomed lane previews and hit targets stay within the architecture axes', () => {
  const f = fixture(false);
  const {xaxis, yaxis} = f.plot._fullLayout;
  xaxis._length = 60;
  yaxis._length = 70;
  f.move({clientX: 10, clientY: 20});
  assert.equal(f.lanes().length, 1);
  assert.equal(f.overlay.style.clipPath, 'polygon(10px 20px, 70px 20px, 70px 90px, 10px 90px) view-box');

  // After a resize the SVG can survive with a different axis extent.
  xaxis._length = 80;
  f.emit('plotly_relayout', {});
  assert.equal(f.overlay.style.clipPath, 'polygon(10px 20px, 90px 20px, 90px 90px, 10px 90px) view-box');
  f.move({clientX: 9, clientY: 20});
  assert.equal(f.lanes().length, 0, 'pointer in a margin');
  xaxis.l2p = () => -4;
  f.move({clientX: 10, clientY: 20});
  assert.equal(f.lanes().length, 0, 'site just outside the zoomed area');
});

test('only pinch (ctrl+wheel) reaches Plotly wheel zoom', () => {
  const f = fixture(false);
  // Plotly's wheel handler sits on a descendant drag layer. Only a capture
  // listener on the plot runs before it; a bubbling one would run too late.
  assert.deepEqual(f.domOptions.wheel, [true]);
  const wheel = (ctrlKey) => {
    const event = {ctrlKey, stopped: false,
      stopPropagation() { this.stopped = true; }};
    f.domEvents.wheel.forEach((handler) => handler(event));
    return event.stopped;
  };
  assert.equal(wheel(false), true);
  assert.equal(wheel(true), false);
});

test('changing steps dismisses a tooltip for the previous atom state', () => {
  const f = fixture(true, {frameNames: ['load', 'move'], hasSlider: true});
  f.emit('plotly_hover', {points: [{
    curveNumber: 1, customdata: f.atomData, x: 0, y: 0
  }]});
  const tooltip = f.plot.children.find((child) =>
    'data-arch-visualizer-lane-tooltip' in child.attributes
  );
  assert.equal(tooltip.style.display, 'block');
  f.emit('plotly_animatingframe', {name: 'move'});
  assert.equal(tooltip.style.display, 'none');
});

for (const kind of ['empty site', 'occupied site', 'atom']) {
  test(`debugger previews lanes when Plotly hovers an ${kind}`, () => {
    const f = fixture(kind !== 'empty site');
    f.emit('plotly_hover', {points: [{
      curveNumber: kind === 'atom' ? 1 : 0,
      customdata: kind === 'atom' ? f.atomData : f.siteData,
      x: 0, y: 0
    }]});
    assert.equal(f.lanes().length, 1);
    assert.equal(f.lanes()[0].attributes.d, 'M10,20L110,20');
    assert.equal(f.lanes()[0].attributes['stroke-dasharray'], '9,6');
    f.leave();
    assert.equal(f.lanes().length, 0);
  });
}

// ── Bus multiselector panel ──
//
// The fixture above stubs the panel selector out, so `installBusMultiselectors`
// returns before building anything and the checkboxes, undo/redo and the
// update-menu label dispatch never run. This fixture lets it build, so those
// paths are exercised rather than assumed.

// Arguments the controller hands back come from the `vm` realm, so their
// prototypes are not this file's. `deepStrictEqual` compares prototypes and
// would reject them as "same structure but not reference-equal"; a JSON round
// trip rebuilds them here.
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

function panelFixture(previewMode) {
  class Element {
    constructor(tag) {
      this.tag = tag;
      this.style = {};
      this.attributes = {};
      this.children = [];
      this.listeners = {};
      this.isConnected = true;
      this.offsetWidth = 100;
      this.offsetHeight = 40;
    }
    setAttribute(name, value) { this.attributes[name] = value; }
    addEventListener(name, handler) {
      (this.listeners[name] ??= []).push(handler);
    }
    appendChild(child) { this.children.push(child); return child; }
    remove() { this.isConnected = false; }
    dispatch(name, event) {
      (this.listeners[name] || []).forEach((handler) => handler(event));
    }
    // Depth-first walk, so a test can find a control without a real DOM query.
    descendants() {
      return this.children.flatMap((child) => [child, ...child.descendants()]);
    }
  }

  const overlay = new Element('g');
  const events = {};
  const domEvents = {};
  const restyleCalls = [];
  const plot = new Element('div');
  plot.clientWidth = 600;
  plot.clientHeight = 400;
  plot.data = [
    {visible: 'legendonly'},
    {visible: true},
    {visible: 'legendonly'},
    {x: [0], y: [0], customdata: [[0, 0, 0, 0, 0]]}
  ];
  plot.layout = {
    font: {color: 'black'},
    paper_bgcolor: 'white',
    meta: {
      archVisualizerSiteTraceIndex: 3,
      archVisualizerSiteLanePreviewMode: previewMode,
      archVisualizerSiteLanePathRefs: {},
      archVisualizerSiteLanePaths: [],
      archVisualizerBusTraceIndices: [0, 1, 2],
      archVisualizerBusControls: [
        {traceIndex: 0, kind: 'site', busId: 0, label: 'zone 0 · site bus 0',
         color: 'hsl(0, 68%, 40%)'},
        {traceIndex: 1, kind: 'word', busId: 1, label: 'zone 0 · word bus 1',
         color: 'hsl(138, 68%, 40%)'},
        {traceIndex: 2, kind: 'zone', busId: 2, label: 'zone bus 2',
         color: 'hsl(275, 68%, 40%)'}
      ]
    }
  };
  plot._fullLayout = {
    xaxis: {_offset: 10, l2p: (x) => 100 * x},
    yaxis: {_offset: 20, l2p: (y) => 100 * y}
  };
  plot.querySelector = (selector) => {
    if (selector === '[data-arch-visualizer-path-overlays]') return overlay;
    // Null, unlike the fixture above: let the panel actually be built.
    return null;
  };
  plot.querySelectorAll = () => [];
  plot.on = (name, handler) => { (events[name] ??= []).push(handler); };
  plot.addEventListener = (name, handler) => {
    (domEvents[name] ??= []).push(handler);
  };
  plot.getBoundingClientRect = () => ({left: 0, top: 0, width: 600, height: 400});

  vm.runInNewContext(source, {
    document: {
      getElementById: () => plot,
      createElement: (tag) => new Element(tag),
      createElementNS: (ns, tag) => new Element(tag)
    },
    window: {
      setTimeout: (callback) => callback(),
      Plotly: {
        restyle: (_plot, update, indices) => {
          restyleCalls.push({update, indices});
          return Promise.resolve();
        },
        relayout: () => Promise.resolve()
      }
    }
  });

  const panel = plot.children.find(
    (child) => 'data-arch-visualizer-bus-selectors' in child.attributes
  );
  const nodes = panel === undefined ? [] : panel.descendants();
  return {
    plot, panel, restyleCalls,
    restyled: () => events.plotly_restyle.forEach((handler) => handler()),
    checkboxes: nodes.filter((node) => node.type === 'checkbox'),
    buttons: nodes.filter((node) => node.tag === 'button' && ['Undo', 'Redo'].includes(node.textContent)),
    counts: nodes.filter((node) => node.tag === 'summary').map((summary) => summary.children[0]),
    swatches: nodes.filter(
      (node) => 'data-arch-visualizer-bus-color' in node.attributes
    ),
    clickMenuButton: (label) => nodes.find((node) => node.title === label).dispatch('click')
  };
}

test('the panel lists every bus with its colour and current visibility', () => {
  const f = panelFixture('hover');

  assert.notEqual(f.panel, undefined, 'the panel should be built');
  assert.equal(f.checkboxes.length, 3, 'one checkbox per bus');
  // Initial state is read off the traces: only trace 1 starts visible.
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [false, true, false]);
  assert.deepEqual(
    f.swatches.map((swatch) => swatch.attributes['data-arch-visualizer-bus-color']),
    ['hsl(0, 68%, 40%)', 'hsl(138, 68%, 40%)', 'hsl(275, 68%, 40%)']
  );
  assert.deepEqual(f.counts.map((count) => count.textContent), ['0 / 1', '1 / 1', '0 / 1']);
  assert.equal(f.buttons.length, 2);
  assert.deepEqual(f.buttons.map((button) => button.textContent), ['Undo', 'Redo']);
  // Nothing to undo yet from the initial state.
  assert.equal(f.buttons[0].disabled, true);
  assert.equal(f.buttons[1].disabled, true);
});

test('toggling a checkbox restyles only that bus', () => {
  const f = panelFixture('hover');

  f.checkboxes[0].checked = true;
  f.checkboxes[0].dispatch('change');

  assert.deepEqual(plain(f.restyleCalls), [{update: {visible: true}, indices: [0]}]);
  // The change is now undoable.
  assert.equal(f.buttons[0].disabled, false);
});

test('undo and redo walk the visibility history', () => {
  const f = panelFixture('hover');
  const [undo, redo] = f.buttons;

  f.checkboxes[0].checked = true;
  f.checkboxes[0].dispatch('change');
  assert.equal(undo.disabled, false);
  assert.equal(redo.disabled, true);

  undo.dispatch('click');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [false, true, false]);
  assert.equal(undo.disabled, true, 'back at the initial state');
  assert.equal(redo.disabled, false);

  redo.dispatch('click');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [true, true, false]);
  assert.equal(redo.disabled, true);
});

test('legend changes update checkboxes and share history with the panel', () => {
  const f = panelFixture('hover');
  const [undo, redo] = f.buttons;
  f.plot.data[0].visible = true;
  f.plot.data[1].visible = 'legendonly';
  f.restyled();
  f.restyled(); // Redrawing unchanged traces should not insert an undo step.
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [true, false, false]);
  assert.equal(undo.disabled, false);
  undo.dispatch('click');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [false, true, false]);
  assert.equal(undo.disabled, true);
  redo.dispatch('click');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [true, false, false]);
});

test('the clear and show-all menu buttons drive every bus', () => {
  const f = panelFixture('hover');

  f.clickMenuButton('Show all buses');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [true, true, true]);
  assert.deepEqual(plain(f.restyleCalls.at(-1)), {
    update: {visible: [true, true, true]}, indices: [0, 1, 2]
  });

  f.clickMenuButton('Clear all buses');
  assert.deepEqual(f.checkboxes.map((box) => box.checked), [false, false, false]);
  assert.deepEqual(plain(f.restyleCalls.at(-1)), {
    update: {visible: ['legendonly', 'legendonly', 'legendonly']}, indices: [0, 1, 2]
  });

  assert.deepEqual(f.counts.map((count) => count.textContent), ['0 / 1', '0 / 1', '0 / 1']);
});
