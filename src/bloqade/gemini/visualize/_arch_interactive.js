(function () {
  const plot = document.getElementById('{plot_id}');
  if (!plot || plot.__archVisualizerHoverInstalled) return;
  plot.__archVisualizerHoverInstalled = true;

  const busIndices = (plot.layout.meta || {}).archVisualizerBusTraceIndices || [];
  const busIndexSet = new Set(busIndices);
  const siteTraceIndex = (plot.layout.meta || {}).archVisualizerSiteTraceIndex;
  const siteLabels = (plot.layout.meta || {}).archVisualizerSiteLabels || [];
  const siteLanePaths = (plot.layout.meta || {}).archVisualizerSiteLanePaths || [];
  const siteLanePathRefs =
    (plot.layout.meta || {}).archVisualizerSiteLanePathRefs || {};
  const busControls = (plot.layout.meta || {}).archVisualizerBusControls || [];
  const siteLanePreviewMode =
    (plot.layout.meta || {}).archVisualizerSiteLanePreviewMode || 'hover';
  const debuggerMeta = (plot.layout.meta || {}).bloqadePlotlyDebugger || {};
  const debuggerFrameNames = debuggerMeta.frameNames || [];
  const debuggerSlider = (plot.layout.sliders || [])[0];
  const interactiveDebugger =
    debuggerSlider !== undefined && debuggerFrameNames.length >= 2;
  let currentDebuggerStep = interactiveDebugger &&
    Number.isInteger(debuggerSlider.active)
    ? Math.min(Math.max(debuggerSlider.active, 0), debuggerFrameNames.length - 1)
    : 0;
  // A jump updates the slider directly; its matching frame event is redundant.
  let pendingDebuggerJump = null;
  let previousStepButton = null;
  let nextStepButton = null;
  let highlightPath = null;
  let siteLaneOverlays = [];
  let movePathHoverOverlays = [];
  let activeSiteKey = null;
  const selectedSites = new Map();
  const busCheckboxes = new Map();
  const busCounts = new Map();
  const busVisibility = busControls.map(
    (control) => plot.data[control.traceIndex].visible === true
  );
  let previewHistory = [];
  let previewHistoryIndex = -1;
  let previewMutationVersion = 0;
  let undoPreviewButton = null;
  let redoPreviewButton = null;
  let lanePreviewTooltip = null;
  let lanePreviewConnector = null;
  let atomTooltipActive = false;
  let customPathTooltipActive = false;

  function createPathOverlayLayer() {
    // Plotly owns and replaces ``.hoverlayer`` as the pointer moves between
    // points. Keep our paths in the stable upper SVG instead so drawing one
    // site's lanes cannot make subsequent atom/site hover targets disappear.
    const upperSvg = [...plot.querySelectorAll('.main-svg')].find(
      (svg) => svg.querySelector('.infolayer') !== null
    );
    if (upperSvg === undefined) return null;

    const layer = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    layer.setAttribute('data-arch-visualizer-path-overlays', '');
    const infoLayer = upperSvg.querySelector('.infolayer');
    upperSvg.insertBefore(layer, infoLayer);
    return layer;
  }

  function getPathOverlayLayer() {
    let layer = plot.querySelector('[data-arch-visualizer-path-overlays]');
    if (!layer || !layer.isConnected) layer = createPathOverlayLayer();
    if (!layer) return null;

    // Unlike the traces, this SVG group spans the entire figure. Clip both
    // the paths and their hit targets to the current architecture subplot.
    const {xaxis: x, yaxis: y} = plot._fullLayout;
    if (!x || !y) return null;
    const left = x._offset, right = left + x._length;
    const top = y._offset, bottom = top + y._length;
    layer.style.clipPath = `polygon(${left}px ${top}px, ${right}px ${top}px, ` +
      `${right}px ${bottom}px, ${left}px ${bottom}px) view-box`;
    return layer;
  }

  function clearHighlight() {
    if (highlightPath !== null) highlightPath.remove();
    highlightPath = null;
  }

  function clearSiteLaneOverlays() {
    siteLaneOverlays.forEach((element) => element.remove());
    siteLaneOverlays = [];
    if (!atomTooltipActive) hideLanePreviewTooltip();
  }

  function clearMovePathHoverOverlays() {
    movePathHoverOverlays.forEach((element) => element.remove());
    movePathHoverOverlays = [];
  }

  function getLanePreviewTooltip() {
    if (lanePreviewTooltip !== null && lanePreviewTooltip.isConnected) {
      return lanePreviewTooltip;
    }

    lanePreviewTooltip = document.createElement('div');
    lanePreviewTooltip.setAttribute('data-arch-visualizer-lane-tooltip', '');
    lanePreviewTooltip.style.position = 'absolute';
    lanePreviewTooltip.style.display = 'none';
    lanePreviewTooltip.style.pointerEvents = 'none';
    lanePreviewTooltip.style.zIndex = '1002';
    lanePreviewTooltip.style.padding = '7px 9px';
    lanePreviewTooltip.style.borderRadius = '4px';
    lanePreviewTooltip.style.border = '1px solid rgba(100, 116, 139, 0.45)';
    lanePreviewTooltip.style.background = plot.layout.paper_bgcolor;
    lanePreviewTooltip.style.color = plot.layout.font.color;
    lanePreviewTooltip.style.fontFamily =
      plot.layout.font.family || 'Arial, sans-serif';
    lanePreviewTooltip.style.fontSize = '12px';
    lanePreviewTooltip.style.lineHeight = '1.35';
    lanePreviewTooltip.style.whiteSpace = 'pre-line';
    plot.appendChild(lanePreviewTooltip);
    return lanePreviewTooltip;
  }

  function getLanePreviewConnector() {
    if (lanePreviewConnector !== null && lanePreviewConnector.isConnected) {
      return lanePreviewConnector;
    }
    lanePreviewConnector = document.createElement('div');
    lanePreviewConnector.setAttribute(
      'data-arch-visualizer-lane-tooltip-connector',
      ''
    );
    lanePreviewConnector.style.position = 'absolute';
    lanePreviewConnector.style.display = 'none';
    lanePreviewConnector.style.pointerEvents = 'none';
    lanePreviewConnector.style.zIndex = '1001';
    lanePreviewConnector.style.width = '2px';
    plot.appendChild(lanePreviewConnector);
    return lanePreviewConnector;
  }

  function showLanePreviewTooltip(event, lanePath, reverse) {
    atomTooltipActive = false;
    customPathTooltipActive = true;
    getLanePreviewConnector().style.display = 'none';
    const tooltip = getLanePreviewTooltip();
    tooltip.style.borderColor = 'rgba(100, 116, 139, 0.45)';
    tooltip.textContent =
      `${lanePath.previewLabel}\n` +
      `source: ${reverse ? lanePath.destination : lanePath.source}\n` +
      `destination: ${reverse ? lanePath.source : lanePath.destination}`;
    tooltip.style.display = 'block';

    const plotRect = plot.getBoundingClientRect();
    const left = Math.min(event.clientX - plotRect.left + 12, plotRect.width - 250);
    const top = Math.min(event.clientY - plotRect.top + 12, plotRect.height - 120);
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${Math.max(0, top)}px`;
  }

  function showMovePathTooltip(segment) {
    atomTooltipActive = false;
    customPathTooltipActive = true;
    const tooltip = getLanePreviewTooltip();
    const connector = getLanePreviewConnector();
    tooltip.textContent =
      `Atom ${segment.atomId} move path\n` +
      `${segment.busLabel}\n` +
      `source: ${segment.source}\n` +
      `destination: ${segment.destination}`;
    tooltip.style.borderColor = segment.color;
    tooltip.style.display = 'block';

    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;
    if (!xAxis || !yAxis) return;
    const centerX = xAxis._offset + xAxis.l2p(
      (segment.start[0] + segment.end[0]) / 2
    );
    const centerY = yAxis._offset + yAxis.l2p(
      (segment.start[1] + segment.end[1]) / 2
    );
    const connectorHeight = 14;
    const left = Math.min(centerX - tooltip.offsetWidth / 2, plot.clientWidth - tooltip.offsetWidth - 8);
    const top = centerY - tooltip.offsetHeight - connectorHeight;
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${Math.max(0, top)}px`;
    connector.style.display = 'block';
    connector.style.background = segment.color;
    connector.style.height = `${connectorHeight}px`;
    connector.style.left = `${centerX - 1}px`;
    connector.style.top = `${centerY - connectorHeight}px`;
  }

  function showAtomTooltip(atomData, x, y) {
    atomTooltipActive = true;
    customPathTooltipActive = false;
    getLanePreviewConnector().style.display = 'none';
    const tooltip = getLanePreviewTooltip();
    tooltip.style.borderColor = 'rgba(100, 116, 139, 0.45)';
    tooltip.innerHTML =
      `<b>atom ${atomData[0]}</b><br>` +
      `(zone, word, site): (${atomData[1]}, ${atomData[2]}, ${atomData[3]})<br>` +
      `grid (x, y): (${atomData[4]}, ${atomData[5]})<br>` +
      `position (x, y): (${Number(x).toFixed(3)}, ${Number(y).toFixed(3)}) ` +
      `µm${atomData[6] || ''}`;
    tooltip.style.display = 'block';

    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;
    if (!xAxis || !yAxis) return;
    const markerX = xAxis._offset + xAxis.l2p(x);
    const markerY = yAxis._offset + yAxis.l2p(y);
    const left = Math.min(markerX + 14, plot.clientWidth - tooltip.offsetWidth - 8);
    const top = Math.min(markerY + 14, plot.clientHeight - tooltip.offsetHeight - 8);
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${Math.max(0, top)}px`;
  }

  function hideLanePreviewTooltip() {
    customPathTooltipActive = false;
    if (lanePreviewTooltip !== null) {
      lanePreviewTooltip.style.display = 'none';
    }
    if (lanePreviewConnector !== null) {
      lanePreviewConnector.style.display = 'none';
    }
  }

  function coordinatePath(xValues, yValues, reverse) {
    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;
    if (!xAxis || !yAxis) return {pathData: '', pixels: []};

    const pixels = [];
    const start = reverse ? xValues.length - 1 : 0;
    const stop = reverse ? -1 : xValues.length;
    const step = reverse ? -1 : 1;
    let pathData = '';
    for (let index = start; index !== stop; index += step) {
      const x = xValues[index];
      const y = yValues[index];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const pixel = [
        xAxis._offset + xAxis.l2p(x),
        yAxis._offset + yAxis.l2p(y)
      ];
      pathData += `${pixels.length ? 'L' : 'M'}${pixel[0]},${pixel[1]}`;
      pixels.push(pixel);
    }
    return {pathData, pixels};
  }

  function pathDataFromPixels(pixels) {
    return pixels.map(
      (point, index) => `${index ? 'L' : 'M'}${point[0]},${point[1]}`
    ).join('');
  }

  function insetPathEndpoints(pixels, inset) {
    const trimmed = pixels.map((point) => [...point]);
    const totalLength = trimmed.slice(1).reduce((length, point, index) => {
      const previous = trimmed[index];
      return length + Math.hypot(
        point[0] - previous[0],
        point[1] - previous[1]
      );
    }, 0);
    const boundedInset = Math.min(inset, totalLength * 0.2);

    function trimStart(points) {
      let remaining = boundedInset;
      while (points.length >= 2 && remaining > 0) {
        const first = points[0];
        const second = points[1];
        const dx = second[0] - first[0];
        const dy = second[1] - first[1];
        const length = Math.hypot(dx, dy);
        if (length > remaining) {
          first[0] += dx * remaining / length;
          first[1] += dy * remaining / length;
          return;
        }
        remaining -= length;
        points.shift();
      }
    }

    trimStart(trimmed);
    trimmed.reverse();
    trimStart(trimmed);
    trimmed.reverse();
    return trimmed;
  }

  function dashPattern(dash) {
    return {
      dot: '2,5',
      dash: '9,6',
      longdash: '14,7',
      dashdot: '9,5,2,5',
      longdashdot: '14,6,2,6'
    }[dash] || null;
  }

  function drawHighlight(index) {
    clearHighlight();

    const trace = plot.data[index];
    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;
    const overlayLayer = getPathOverlayLayer();
    if (!trace || !xAxis || !yAxis || !overlayLayer) return;

    let pathData = '';
    let drawing = false;
    for (let pointIndex = 0; pointIndex < trace.x.length; pointIndex++) {
      const x = trace.x[pointIndex];
      const y = trace.y[pointIndex];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        drawing = false;
        continue;
      }

      const pixelX = xAxis._offset + xAxis.l2p(x);
      const pixelY = yAxis._offset + yAxis.l2p(y);
      pathData += `${drawing ? 'L' : 'M'}${pixelX},${pixelY}`;
      drawing = true;
    }
    if (!pathData) return;

    const line = trace.line || {};
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', pathData);
    path.setAttribute('data-arch-visualizer-bus-highlight', '');
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', line.color || '#f59e0b');
    path.setAttribute(
      'stroke-width',
      String(Math.max(6, Number(line.width || 2.25) * 2.6))
    );
    path.setAttribute('stroke-opacity', '1');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-linejoin', 'round');
    path.setAttribute('pointer-events', 'none');
    const strokeDasharray = dashPattern(line.dash);
    if (strokeDasharray !== null) {
      path.setAttribute('stroke-dasharray', strokeDasharray);
    }

    // Keep the highlight above every WebGL trace, including exactly
    // overlapping buses, but below Plotly's labels and tooltip text.
    overlayLayer.appendChild(path);
    highlightPath = path;
  }

  function drawSiteLaneOverlays(customdataValues) {
    clearSiteLaneOverlays();
    const overlayLayer = getPathOverlayLayer();
    if (!overlayLayer) return;
    const drawnPathIndices = new Set();
    const currentPathStyle = (plot.layout.meta || {}).archVisualizerPathStyle;

    customdataValues.forEach((customdata) => {
      if (!customdata || customdata.length < 3) return;
      const key = `${customdata[0]},${customdata[1]},${customdata[2]}`;
      const refs = siteLanePathRefs[key] || [];

      refs.forEach(([pathIndex, reverse]) => {
        // The same lane can touch two selected sites. Draw it once so its
        // opacity does not depend on how many selected atoms share it.
        if (drawnPathIndices.has(pathIndex)) return;
        drawnPathIndices.add(pathIndex);

        const lanePath = siteLanePaths[pathIndex];
        if (!lanePath) return;
        const xValues = currentPathStyle === 'cartoon'
          ? lanePath.cartoonX
          : lanePath.exactX;
        const yValues = currentPathStyle === 'cartoon'
          ? lanePath.cartoonY
          : lanePath.exactY;
        const {pathData, pixels} = coordinatePath(
          xValues,
          yValues,
          reverse
        );
        if (!pathData || pixels.length < 2) return;

        const path = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'path'
        );
        path.setAttribute('d', pathData);
        path.setAttribute('data-arch-visualizer-site-lane', '');
        path.setAttribute('data-arch-visualizer-lane-path-index', pathIndex);
        path.setAttribute('fill', 'none');
        path.setAttribute('stroke', lanePath.color);
        path.setAttribute('stroke-width', '4');
        path.setAttribute('stroke-opacity', '0.42');
        path.setAttribute('stroke-linecap', 'round');
        path.setAttribute('stroke-linejoin', 'round');
        path.setAttribute('pointer-events', 'none');

        // Keep the colored preview visually connected to its sites, but trim
        // its transparent hover target away from the markers so atom/site
        // hover remains unambiguous at either endpoint.
        const hitPixels = insetPathEndpoints(pixels, 12);
        const hitPath = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'path'
        );
        hitPath.setAttribute('d', pathDataFromPixels(hitPixels));
        hitPath.setAttribute('data-arch-visualizer-site-lane-hit-target', '');
        hitPath.setAttribute('fill', 'none');
        hitPath.setAttribute('stroke', 'transparent');
        hitPath.setAttribute('stroke-width', '14');
        hitPath.setAttribute('pointer-events', 'stroke');
        hitPath.style.cursor = 'default';
        hitPath.addEventListener('mouseenter', (event) => {
          showLanePreviewTooltip(event, lanePath, reverse);
        });
        hitPath.addEventListener('mousemove', (event) => {
          showLanePreviewTooltip(event, lanePath, reverse);
        });
        hitPath.addEventListener('mouseleave', hideLanePreviewTooltip);
        const strokeDasharray = dashPattern(lanePath.dash);
        if (strokeDasharray !== null) {
          path.setAttribute('stroke-dasharray', strokeDasharray);
        }
        overlayLayer.appendChild(path);
        overlayLayer.appendChild(hitPath);
        siteLaneOverlays.push(path, hitPath);
      });
    });
  }

  function drawMovePathHoverOverlays() {
    clearMovePathHoverOverlays();
    const overlayLayer = getPathOverlayLayer();
    if (!overlayLayer) return;

    plot.data.forEach((trace) => {
      const meta = trace.meta || {};
      if (
        meta.bloqadeTraceKind !== 'movePath' ||
        trace.visible === false ||
        trace.visible === 'legendonly'
      ) return;

      (meta.segments || []).forEach((segment) => {
        const {pixels} = coordinatePath(
          [segment.start[0], segment.end[0]],
          [segment.start[1], segment.end[1]],
          false
        );
        if (pixels.length < 2) return;

        const hitPath = document.createElementNS(
          'http://www.w3.org/2000/svg',
          'path'
        );
        hitPath.setAttribute(
          'd',
          pathDataFromPixels(insetPathEndpoints(pixels, 12))
        );
        hitPath.setAttribute('data-bloqade-move-path-hover-target', '');
        hitPath.setAttribute('fill', 'none');
        hitPath.setAttribute('stroke', 'rgba(0, 0, 0, 0.001)');
        hitPath.setAttribute('stroke-width', '16');
        hitPath.setAttribute('stroke-linecap', 'round');
        hitPath.setAttribute('pointer-events', 'stroke');
        hitPath.style.cursor = 'default';
        hitPath.addEventListener('mouseenter', () => {
          showMovePathTooltip(segment);
        });
        hitPath.addEventListener('mousemove', () => {
          showMovePathTooltip(segment);
        });
        hitPath.addEventListener('mouseleave', hideLanePreviewTooltip);
        overlayLayer.appendChild(hitPath);
        movePathHoverOverlays.push(hitPath);
      });
    });
  }

  function siteCustomdataAt(x, y) {
    const siteTrace = plot.data[siteTraceIndex];
    if (!siteTrace || !Number.isFinite(x) || !Number.isFinite(y)) return null;

    const coordinateTolerance = 1e-9;
    for (let pointIndex = 0; pointIndex < siteTrace.x.length; pointIndex++) {
      if (
        Math.abs(siteTrace.x[pointIndex] - x) <= coordinateTolerance &&
        Math.abs(siteTrace.y[pointIndex] - y) <= coordinateTolerance
      ) {
        return siteTrace.customdata[pointIndex];
      }
    }
    return null;
  }

  function siteCustomdataNearPointer(event, radius = 14) {
    if (event.target?.closest?.('.bq-controls')) return null;
    const siteTrace = plot.data[siteTraceIndex];
    const xAxis = plot._fullLayout.xaxis;
    const yAxis = plot._fullLayout.yaxis;
    if (!siteTrace || !xAxis || !yAxis) return null;

    const plotRect = plot.getBoundingClientRect();
    const pointerX = event.clientX - plotRect.left;
    const pointerY = event.clientY - plotRect.top;
    const inBounds = (x, y) =>
      x >= xAxis._offset && x <= xAxis._offset + xAxis._length &&
      y >= yAxis._offset && y <= yAxis._offset + yAxis._length;
    if (!inBounds(pointerX, pointerY)) return null;
    let nearestCustomdata = null;
    let nearestDistanceSquared = radius * radius;

    for (let pointIndex = 0; pointIndex < siteTrace.x.length; pointIndex++) {
      const x = siteTrace.x[pointIndex];
      const y = siteTrace.y[pointIndex];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;

      const siteX = xAxis._offset + xAxis.l2p(x);
      const siteY = yAxis._offset + yAxis.l2p(y);
      if (!inBounds(siteX, siteY)) continue;
      const dx = siteX - pointerX;
      const dy = siteY - pointerY;
      const distanceSquared = dx * dx + dy * dy;
      if (distanceSquared <= nearestDistanceSquared) {
        nearestDistanceSquared = distanceSquared;
        nearestCustomdata = siteTrace.customdata[pointIndex];
      }
    }
    return nearestCustomdata;
  }

  function siteCustomdataFromPlotlyEvent(event) {
    const points = event.points || [];
    const sitePoint = points.find(
      (item) => item.curveNumber === siteTraceIndex
    );
    if (sitePoint) return sitePoint.customdata;

    const atomPoint = points.find((item) => {
      const trace = plot.data[item.curveNumber];
      return trace && trace.meta && trace.meta.bloqadeTraceKind === 'atom';
    });
    if (atomPoint && atomPoint.customdata && atomPoint.customdata.length >= 6) {
      // Atom data starts with the atom ID; the remaining values match the
      // architecture site's (zone, word, site, grid-x, grid-y) data.
      return atomPoint.customdata.slice(1);
    }

    // Animation can leave a gate region or move-path point as Plotly's click
    // winner even when the pointer is visibly over an atom/site. Resolve the
    // physical pointer position before relying on that winning trace's data.
    const pointerEvent = event.event;
    if (pointerEvent) {
      const nearbySite = siteCustomdataNearPointer(pointerEvent);
      if (nearbySite) return nearbySite;
    }

    return points
      .filter((item) => !isCircuitPoint(item))
      .map((item) => siteCustomdataAt(item.x, item.y))
      .find((customdata) => customdata !== null);
  }

  // Executed-circuit traces live on their own axis pair above the
  // architecture. Their integer column/row coordinates can coincide with
  // site positions, so never resolve them as architecture sites.
  function isCircuitPoint(point) {
    const trace = plot.data[point.curveNumber];
    return Boolean(trace && trace.xaxis && trace.xaxis !== 'x');
  }

  function installCircuitSizing() {
    const index = plot.data.findIndex((trace) =>
      trace.meta && trace.meta.bloqadeTraceKind === 'circuitGate'
    );
    if (index < 0) return;
    // Keep the unscaled data so zooming in can restore every label and glyph.
    const {size, symbol} = plot.data[index].marker;
    const {tickvals, ticktext} = plot.layout.yaxis2;
    const pitch = (axis) => axis._length / Math.abs(axis.range[1] - axis.range[0]);
    // A 26px global-pulse diamond is the tallest glyph at native size.
    const maxHeight = Math.ceil(26 * 1.3);
    let lastLimit = maxHeight;
    let lastStride = 1;
    function resizeCircuit() {
      const {xaxis2, yaxis2} = plot._fullLayout;
      if (!xaxis2 || !yaxis2 || !xaxis2._length || !yaxis2._length) return;
      const row = pitch(yaxis2);
      const gap = Math.min(row, pitch(xaxis2));
      // Leave room for a marker outline and at least 14px between wire labels.
      const limit = Math.max(2, Math.min(maxHeight, Math.floor(gap) - 1));
      const stride = Math.max(1, Math.ceil(14 / row));
      // Plotly.update itself emits afterplot, as does every playback frame.
      if (limit === lastLimit && stride === lastStride) return;
      lastLimit = limit;
      lastStride = stride;
      const keep = (_, i) => i % stride === 0;
      // Plotly diamonds are about 1.3 times taller than their marker size.
      const sizes = size.map((original, i) =>
        Math.min(original, symbol[i] === 'diamond' ? limit / 1.3 : limit)
      );
      window.Plotly.update(plot, {
        'marker.size': [sizes], mode: limit < 18 ? 'markers' : 'markers+text'
      }, {
        'yaxis2.tickvals': tickvals.filter(keep),
        'yaxis2.ticktext': ticktext.filter(keep)
      }, [index]);
    }
    plot.on('plotly_afterplot', () => window.setTimeout(resizeCircuit, 0));
    window.setTimeout(resizeCircuit, 0);
  }

  installCircuitSizing();

  function setCurrentDebuggerStep(index) {
    if (index !== currentDebuggerStep && (atomTooltipActive || customPathTooltipActive)) {
      clearCustomTooltip();
    }
    currentDebuggerStep = index;
    if (!interactiveDebugger) return;
    previousStepButton.disabled = index === 0;
    nextStepButton.disabled = index === debuggerFrameNames.length - 1;
    for (const button of [previousStepButton, nextStepButton]) {
      button.style.opacity = button.disabled ? '0.4' : '1';
      button.style.cursor = button.disabled ? 'default' : 'pointer';
    }
  }

  function stepButton(arrow, label, delta) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = arrow;
    button.title = label;
    button.setAttribute('aria-label', label);
    Object.assign(button.style, {
      position: 'absolute', width: '32px', height: '32px', padding: '0',
      fontSize: '20px', color: plot.layout.font.color,
      background: plot.layout.paper_bgcolor,
      border: '1px solid rgba(100, 116, 139, 0.45)', borderRadius: '4px',
      transform: 'translate(-50%, -50%)'
    });
    button.addEventListener('click', function () {
      jumpToDebuggerStep(currentDebuggerStep + delta);
      plot.focus({preventScroll: true});
    });
    plot.appendChild(button);
    return button;
  }

  function positionStepButtons() {
    // Plotly can replace the slider rail when resizing or animating.
    const rail = plot.querySelector('.slider-rail-rect');
    if (!rail) return;
    const bounds = rail.getBoundingClientRect();
    const origin = plot.getBoundingClientRect();
    const top = (bounds.top + bounds.height / 2 - origin.top) + 'px';
    previousStepButton.style.top = nextStepButton.style.top = top;
    previousStepButton.style.left = (bounds.left - origin.left - 30) + 'px';
    nextStepButton.style.left = (bounds.right - origin.left + 30) + 'px';
  }

  function jumpToDebuggerStep(stepIndex) {
    const frameName = debuggerFrameNames[stepIndex];
    if (frameName === undefined) return;
    setCurrentDebuggerStep(stepIndex);
    pendingDebuggerJump = frameName;
    setDebuggerSlider(stepIndex);
    // Plotly rejects the previous animation's promise when a new immediate
    // animation interrupts it; that is expected when clicking quickly.
    window.Plotly.animate(plot, [frameName], {
      mode: 'immediate',
      frame: {duration: 0, redraw: true},
      transition: {duration: 0}
    }).catch(function () {}).finally(function () {
      if (pendingDebuggerJump === frameName) pendingDebuggerJump = null;
    });
  }

  function atomHoverTargetForSite(siteCustomdata) {
    if (!siteCustomdata) return null;
    for (let traceIndex = 0; traceIndex < plot.data.length; traceIndex++) {
      const trace = plot.data[traceIndex];
      if (!trace.meta || trace.meta.bloqadeTraceKind !== 'atom') continue;
      const customdataValues = trace.customdata || [];
      for (let pointIndex = 0; pointIndex < customdataValues.length; pointIndex++) {
        const atomData = customdataValues[pointIndex];
        if (
          atomData &&
          atomData[1] === siteCustomdata[0] &&
          atomData[2] === siteCustomdata[1] &&
          atomData[3] === siteCustomdata[2]
        ) {
          return {
            curveNumber: traceIndex,
            pointNumber: pointIndex,
            customdata: atomData
          };
        }
      }
    }
    return null;
  }

  function activateSiteLaneOverlays(customdata) {
    const key = customdata
      ? `${customdata[0]},${customdata[1]},${customdata[2]}`
      : null;
    const overlaysAreConnected = siteLaneOverlays.some(
      (element) => element.isConnected
    );
    if (key === activeSiteKey && (key === null || overlaysAreConnected)) return;

    activeSiteKey = key;
    if (customdata) {
      drawSiteLaneOverlays([customdata]);
    } else {
      clearSiteLaneOverlays();
    }
  }

  function redrawSelectedSiteLaneOverlays() {
    drawSiteLaneOverlays([...selectedSites.values()]);
    // Executed move paths are more specific than available-lane previews.
    // Reappend their transparent hit targets above coincident preview lanes.
    drawMovePathHoverOverlays();
  }

  function toggleSelectedSite(customdata) {
    previewMutationVersion += 1;
    const key = `${customdata[0]},${customdata[1]},${customdata[2]}`;
    if (selectedSites.has(key)) {
      selectedSites.delete(key);
    } else {
      selectedSites.set(key, customdata);
    }
    redrawSelectedSiteLaneOverlays();
    commitPreviewState();
  }

  function capturePreviewState() {
    return {
      buses: [...busVisibility],
      sites: [...selectedSites.values()].map((customdata) => [...customdata])
    };
  }

  function previewStatesMatch(left, right) {
    return JSON.stringify(left) === JSON.stringify(right);
  }

  function updatePreviewHistoryButtons() {
    if (undoPreviewButton !== null) {
      undoPreviewButton.disabled = previewHistoryIndex <= 0;
    }
    if (redoPreviewButton !== null) {
      redoPreviewButton.disabled =
        previewHistoryIndex < 0 ||
        previewHistoryIndex >= previewHistory.length - 1;
    }
  }

  function commitPreviewState(state = capturePreviewState()) {
    const currentState = previewHistory[previewHistoryIndex];
    if (currentState && previewStatesMatch(state, currentState)) return;

    previewHistory.splice(previewHistoryIndex + 1);
    previewHistory.push(state);
    previewHistoryIndex = previewHistory.length - 1;
    updatePreviewHistoryButtons();
  }

  function syncBusCheckboxes() {
    busControls.forEach((control, index) => {
      const checkbox = busCheckboxes.get(control.traceIndex);
      if (checkbox) checkbox.checked = busVisibility[index];
    });
    busCounts.forEach(({count, controls}) => {
      const active = controls.filter((item) => busCheckboxes.get(item.traceIndex).checked);
      count.textContent = `${active.length} / ${controls.length}`;
    });
  }

  function setDebuggerSlider(frameIndex, force = false) {
    if (!plot.layout.sliders || !plot.layout.sliders.length) {
      return Promise.resolve();
    }
    // During Play, Plotly can change the layout value before this event runs.
    // Still request the slider redraw for that frame.
    if (!force && plot.layout.sliders[0].active === frameIndex) {
      return Promise.resolve();
    }
    return window.Plotly.relayout(
      plot,
      {'sliders[0].active': frameIndex}
    );
  }

  function restorePreviewState(historyIndex) {
    if (historyIndex < 0 || historyIndex >= previewHistory.length) return;
    const state = previewHistory[historyIndex];
    const mutationVersion = ++previewMutationVersion;
    previewHistoryIndex = historyIndex;

    selectedSites.clear();
    state.sites.forEach((customdata) => {
      const key = `${customdata[0]},${customdata[1]},${customdata[2]}`;
      selectedSites.set(key, customdata);
    });
    busVisibility.splice(0, busVisibility.length, ...state.buses);

    const traceIndices = busControls.map((control) => control.traceIndex);
    const visible = busVisibility.map((isVisible) =>
      isVisible ? true : 'legendonly'
    );
    syncBusCheckboxes();
    redrawSelectedSiteLaneOverlays();
    updatePreviewHistoryButtons();
    const restyle = traceIndices.length
      ? window.Plotly.restyle(plot, {visible}, traceIndices)
      : Promise.resolve();
    restyle.then(() => {
      if (mutationVersion !== previewMutationVersion) return;
      syncBusCheckboxes();
      redrawSelectedSiteLaneOverlays();
      updatePreviewHistoryButtons();
    });
  }

  function setAllBusPreviews(visible, clearSites) {
    const mutationVersion = ++previewMutationVersion;
    if (clearSites) {
      selectedSites.clear();
      activeSiteKey = null;
      clearSiteLaneOverlays();
      clearHighlight();
    }

    busVisibility.fill(visible);
    const traceIndices = busControls.map((control) => control.traceIndex);
    const visibility = traceIndices.map(() =>
      visible ? true : 'legendonly'
    );
    syncBusCheckboxes();
    commitPreviewState();
    const restyle = traceIndices.length
      ? window.Plotly.restyle(
          plot,
          {visible: visibility},
          traceIndices
        )
      : Promise.resolve();
    restyle.then(() => {
      if (mutationVersion !== previewMutationVersion) return;
      syncBusCheckboxes();
      redrawSelectedSiteLaneOverlays();
    });
  }

  // The SVG menu row has fixed anchors, so labels collide in narrow cells.
  // Use the figure's own commands in a wrapping, keyboard-accessible toolbar.
  // Keep the SVG menus in the figure for renderers without this controller.
  function installToolbar(panel) {
    const menus = new Map();
    const layout = {};
    (plot.layout.updatemenus || []).forEach((menu, index) => {
      if (!['siteLabels', 'busVisibility', 'pathStyle', 'playback'].includes(menu.name)) return;
      menus.set(menu.name, menu.buttons);
      layout[`updatemenus[${index}].visible`] = false;
    });
    if (!menus.has('siteLabels')) return;
    const hint = (plot.layout.annotations || []).findIndex((item) => item.name === 'laneHint');
    if (hint >= 0) layout[`annotations[${hint}].visible`] = false;

    const style = document.createElement('style');
    style.textContent = `/* controls.css */`;
    plot.appendChild(style);
    plot.setAttribute('data-bloqade-view', plot.layout.meta.archVisualizerTheme);
    plot.style.setProperty('--bq-paper', plot.layout.paper_bgcolor);
    plot.style.setProperty('--bq-text', plot.layout.font.color);
    const toolbar = document.createElement('div');
    toolbar.className = 'bq-controls bq-toolbar';
    toolbar.setAttribute('role', 'group');
    toolbar.setAttribute('aria-label', 'View controls');
    plot.appendChild(toolbar);
    const group = () => {
      const row = document.createElement('div');
      row.className = 'bq-group';
      toolbar.appendChild(row);
      return row;
    };

    if (menus.has('playback')) {
      const playback = group();
      for (const command of menus.get('playback')) {
        const button = controlButton(playback, command.label, command.label, (event) => {
          window.Plotly.animate(plot, ...command.args).catch(() => {});
          // Resume arrow navigation after a pointer click. Keyboard activation
          // keeps focus on the control so Tab and Space still work as expected.
          if (event.detail > 0) plot.focus({preventScroll: true});
        });
        if (command === menus.get('playback')[0]) button.className = 'bq-play';
      }
    }

    const paths = group();
    const pathButtons = (menus.get('pathStyle') || []).map((command) => {
      const button = controlButton(paths, command.label, command.label, () => {
        window.Plotly.update(plot, ...command.args);
      });
      button.disabled = !busControls.length;
      return button;
    });
    const labelButton = controlButton(toolbar, 'Site labels', 'Show site labels', () => {
      const command = menus.get('siteLabels')[labelsVisible() ? 0 : 1];
      window.Plotly.restyle(plot, ...command.args);
    });
    function labelsVisible() {
      return (plot.data[siteTraceIndex].text || []).some(Boolean);
    }
    function syncViewControls() {
      labelButton.setAttribute('aria-pressed', String(labelsVisible()));
      const cartoon = plot.layout.meta.archVisualizerPathStyle === 'cartoon';
      pathButtons.forEach((button, index) => {
        button.setAttribute('aria-pressed', String(index === (cartoon ? 1 : 0)));
      });
    }
    syncViewControls();
    plot.on('plotly_afterplot', syncViewControls);

    const toggle = controlButton(toolbar, 'Buses', 'Transport buses', () => {
      showPanel(panel.hidden);
      if (!panel.hidden) panel.focus({preventScroll: true});
    });
    panel.tabIndex = -1;
    // WebKit doesn't focus clicked buttons. Keep Escape scoped to this plot.
    panel.addEventListener('click', () => {
      if (!toggle.hidden && !panel.contains(document.activeElement)) {
        panel.focus({preventScroll: true});
      }
    });
    function showPanel(open) {
      panel.hidden = !open;
      toggle.setAttribute('aria-expanded', String(open));
      if (open && !toggle.hidden) {
        document.addEventListener('pointerdown', dismissPanel, true);
      } else {
        document.removeEventListener('pointerdown', dismissPanel, true);
      }
      if (!open) clearHighlight();
    }
    function dismissPanel(event) {
      if (!panel.contains(event.target) && !toggle.contains(event.target)) showPanel(false);
    }
    plot.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !toggle.hidden && !panel.hidden) {
        showPanel(false);
        toggle.focus({preventScroll: true});
      }
    });
    const help = document.createElement('span');
    help.className = 'bq-hint';
    help.textContent = interactiveDebugger
      ? '← → Step   ·   Home / End Jump'
      : siteLanePreviewMode === 'click' ? 'Click sites to pin paths' : 'Hover over a site to preview paths';
    toolbar.appendChild(help);

    const responsive = plot._context.responsive;
    if (responsive && plot.layout.width) {
      // Plotly.py wraps its 100%-wide graph div in a fixed-width export div.
      // Older versions set the pixel width directly on the graph div.
      const container = plot.style.width === '100%' ? plot.parentElement : plot;
      container.style.maxWidth = '100%';
    }
    const legend = plot._fullLayout.showlegend;
    let lastWidth, lastTop, lastCompact;
    function fitFigure() {
      const width = plot.clientWidth;
      if (!width || !plot.isConnected) return;
      const compact = width < 940 || legend;
      if (compact !== lastCompact) {
        lastCompact = compact;
        toggle.hidden = !compact;
        showPanel(!compact);
      }
      help.hidden = width < 780;
      plot.toggleAttribute('data-bq-stacked', width < 880 && !!plot.querySelector('.modebar'));
      toolbar.style.right = compact ? '16px' : '260px';
      const top = toolbar.offsetTop + toolbar.offsetHeight + 16;
      if (width === lastWidth && top === lastTop) return;
      lastWidth = width;
      lastTop = top;
      panel.style.top = (compact ? top - 12 : toolbar.offsetTop) + 'px';
      panel.style.maxHeight = Math.max(100, plot.clientHeight - top - 8) + 'px';
      Object.assign(layout, {
        width, 'margin.t': top, 'margin.r': compact ? 22 : 262,
        // With equal physical scales, expanding alternating axis ranges on
        // each resize progressively zooms out. Fit the drawing area instead.
        'xaxis.constrain': 'domain', 'yaxis.constrain': 'domain',
        'margin.l': width < 550 ? 48 : 64,
        'title.y': 1 - 10 / plot.clientHeight, 'title.yanchor': 'top', 'title.x': 16 / width,
        'title.font.size': Math.min(18, Math.max(11, Math.floor(width * 0.032)))
      });
      window.Plotly.relayout(plot, layout);
    }
    fitFigure();
    if (window.ResizeObserver) {
      const observer = new window.ResizeObserver(fitFigure);
      observer.observe(plot);
      observer.observe(toolbar);
    }
  }

  function controlButton(parent, label, title, onClick) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.title = title;
    button.setAttribute('aria-label', title);
    button.addEventListener('click', onClick);
    parent.appendChild(button);
    return button;
  }

  function installBusMultiselectors() {
    if (plot.querySelector('[data-arch-visualizer-bus-selectors]')) return;

    plot.style.position = 'relative';
    const panel = document.createElement('div');
    panel.setAttribute('data-arch-visualizer-bus-selectors', '');
    panel.className = 'bq-controls';
    const heading = document.createElement('strong');
    heading.textContent = 'Transport buses';
    panel.appendChild(heading);

    const groups = [
      ['site', 'Site Buses'],
      ['word', 'Word Buses'],
      ['zone', 'Zone Buses']
    ];

    const historyControls = document.createElement('div');
    historyControls.className = 'bq-actions';
    controlButton(historyControls, 'Show all', 'Show all buses',
      () => setAllBusPreviews(true, true)).disabled = !busControls.length;
    controlButton(historyControls, 'Clear', 'Clear all buses',
      () => setAllBusPreviews(false, true));
    undoPreviewButton = controlButton(
      historyControls, 'Undo', 'Undo bus or lane visibility change',
      () => restorePreviewState(previewHistoryIndex - 1)
    );
    redoPreviewButton = controlButton(
      historyControls, 'Redo', 'Redo bus or lane visibility change',
      () => restorePreviewState(previewHistoryIndex + 1)
    );
    panel.appendChild(historyControls);

    groups.forEach(([kind, heading]) => {
      const controls = busControls.filter((control) => control.kind === kind);
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = heading;
      const count = document.createElement('span');
      summary.appendChild(count);
      busCounts.set(kind, {count, controls});
      details.appendChild(summary);

      const options = document.createElement('div');
      if (!controls.length) {
        const empty = document.createElement('div');
        empty.textContent = `No ${heading.toLowerCase()}`;
        empty.style.opacity = '0.72';
        empty.style.padding = '4px';
        options.appendChild(empty);
      }

      controls.forEach((control) => {
        const label = document.createElement('label');
        label.title = control.label;
        label.addEventListener('mouseenter', () => drawHighlight(control.traceIndex));
        label.addEventListener('mouseleave', clearHighlight);

        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        const controlIndex = busControls.findIndex(
          (candidate) => candidate.traceIndex === control.traceIndex
        );
        checkbox.checked = busVisibility[controlIndex];
        checkbox.setAttribute('aria-label', control.label);
        checkbox.addEventListener('change', () => {
          const mutationVersion = ++previewMutationVersion;
          if (controlIndex >= 0) {
            busVisibility[controlIndex] = checkbox.checked;
          }
          commitPreviewState();
          window.Plotly.restyle(
            plot,
            {visible: checkbox.checked ? true : 'legendonly'},
            [control.traceIndex]
          ).then(() => {
            if (mutationVersion !== previewMutationVersion) return;
            syncBusCheckboxes();
            if (siteLanePreviewMode === 'click' && selectedSites.size) {
              redrawSelectedSiteLaneOverlays();
            }
          });
        });
        busCheckboxes.set(control.traceIndex, checkbox);

        const swatch = document.createElement('span');
        swatch.setAttribute('data-arch-visualizer-bus-color', control.color);
        swatch.style.background = control.color;

        const text = document.createElement('span');
        text.textContent = control.label;

        label.appendChild(checkbox);
        label.appendChild(swatch);
        label.appendChild(text);
        options.appendChild(label);
      });

      details.appendChild(options);
      panel.appendChild(details);
    });

    installToolbar(panel);
    plot.appendChild(panel);
    syncBusCheckboxes();
    plot.on('plotly_restyle', function () {
      const mutationVersion = previewMutationVersion;
      window.setTimeout(() => {
        if (mutationVersion !== previewMutationVersion) return;
        // The optional Plotly legend can change several traces at once.
        // Record the final state once, including changes made outside the panel.
        busControls.forEach((control, index) => {
          busVisibility[index] = plot.data[control.traceIndex].visible === true;
        });
        commitPreviewState();
        syncBusCheckboxes();
        if (siteLanePreviewMode === 'click' && selectedSites.size) {
          redrawSelectedSiteLaneOverlays();
        }
      }, 0);
    });
  }

  installBusMultiselectors();
  previewHistory = [capturePreviewState()];
  previewHistoryIndex = 0;
  updatePreviewHistoryButtons();
  window.setTimeout(drawMovePathHoverOverlays, 0);

  // Each frame specifies a scrolling circuit window. Preserve a narrower
  // user zoom, panning only when the cursor leaves the visible range.
  function keepCircuitZoom(frame) {
    const axis = frame?.layout?.xaxis2;
    if (!axis?.range || !plot._fullLayout.xaxis2) return;
    const [left, right] = plot._fullLayout.xaxis2.range;
    const width = right - left;
    const [low, high] = axis.range;
    if (width >= high - low - 1e-8) return;
    const highlight = frame.data?.find(t => t.meta?.bloqadeTraceKind === 'circuitHighlight');
    if (!highlight) return;
    // The highlight is a vertical line or a band centered on the column.
    const cursor = (highlight.x[0] + highlight.x[1]) / 2;
    const start = Math.max(low, Math.min(cursor - width / 2, high - width));
    axis.range = cursor < left || cursor > right ? [start, start + width] : [left, right];
  }

  // Keep direct Plotly animation calls synchronized too (for example, a
  // caller using ``Plotly.animate`` outside the built-in controls).
  if (debuggerFrameNames.length) {
    plot.on('plotly_animatingframe', function (event) {
      keepCircuitZoom(event.frame);
      const frameName = event.name || (event.frame && event.frame.name);
      const frameIndex = debuggerFrameNames.indexOf(frameName);
      if (frameIndex >= 0) {
        setCurrentDebuggerStep(frameIndex);
        if (frameName !== pendingDebuggerJump) {
          setDebuggerSlider(frameIndex, true);
        }
        pendingDebuggerJump = null;
      }
    });
    // Clicking a gate in the executed-circuit panel jumps the debugger to
    // the step that applies it and updates the slider directly.
    plot.on('plotly_click', function (event) {
      const gatePoint = (event.points || []).find((item) => {
        const trace = plot.data[item.curveNumber];
        return trace && trace.meta && trace.meta.bloqadeTraceKind === 'circuitGate';
      });
      if (!gatePoint || !gatePoint.customdata) return;
      jumpToDebuggerStep(gatePoint.customdata[0]);
    });
  }

  if (interactiveDebugger) {
    previousStepButton = stepButton('←', 'Previous step', -1);
    nextStepButton = stepButton('→', 'Next step', 1);
    setCurrentDebuggerStep(currentDebuggerStep);
    positionStepButtons();
    plot.on('plotly_afterplot', positionStepButtons);
    plot.setAttribute('tabindex', '0');
    plot.addEventListener('click', function (event) {
      const target = event.target;
      if (target && target.closest && target.closest(
        'input, button, select, textarea, [contenteditable], ' +
        '[data-arch-visualizer-bus-selectors]'
      )) return;
      plot.focus({preventScroll: true});
    });
    plot.addEventListener('keydown', function (event) {
      const onStepButton = event.target === previousStepButton ||
        event.target === nextStepButton;
      if (event.target !== plot && !onStepButton) return;
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      let nextStep;
      switch (event.key) {
        case 'Home': nextStep = 0; break;
        case 'End': nextStep = debuggerFrameNames.length - 1; break;
        case 'ArrowLeft':
        case 'ArrowUp': nextStep = Math.max(0, currentDebuggerStep - 1); break;
        case 'ArrowRight':
        case 'ArrowDown':
          nextStep = Math.min(debuggerFrameNames.length - 1, currentDebuggerStep + 1);
          break;
        default: return;
      }

      event.preventDefault();
      // At an endpoint the focused button may disable itself during the jump.
      if (onStepButton) plot.focus({preventScroll: true});
      jumpToDebuggerStep(nextStep);
    });
  }

  // Reserve wheel zoom for trackpad pinch, which browsers report as a wheel
  // event with ``ctrlKey`` set. A plain scroll wheel or two-finger scroll
  // would otherwise zoom the plot as a notebook or page scrolls past it.
  // Stopping propagation in the capture phase keeps the event away from
  // Plotly's drag-layer handler without preventing the page scroll.
  plot.addEventListener('wheel', function (event) {
    if (!event.ctrlKey) event.stopPropagation();
  }, true);

  // Resolve site previews from pointer position instead of relying solely on
  // Plotly's hover winner. A visible or recently restyled WebGL bus can win
  // hover arbitration over a coincident SVG site marker, even after that bus
  // is hidden again. Direct proximity keeps site previews independent of bus
  // selection state and also lets them coexist with selected buses.
  if (siteLanePreviewMode === 'hover') {
    plot.addEventListener('mousemove', function (event) {
      activateSiteLaneOverlays(siteCustomdataNearPointer(event));
    });
    plot.addEventListener('mouseleave', function () {
      activateSiteLaneOverlays(null);
    });
  }

  // Plotly synthesizes a click at (0, 0) after a tap. On hybrid devices the
  // browser may also send a native click. Resolve the original site once,
  // before a double tap can reset the axes and move it under the pointer.
  let press = null;
  plot.addEventListener('pointerdown', (event) => {
    press = event.isPrimary && event.button === 0 ? {
      x: event.clientX, y: event.clientY, touch: event.pointerType === 'touch',
      site: siteCustomdataNearPointer(event)
    } : null;
  }, true);
  plot.addEventListener('pointercancel', () => { press = null; }, true);
  plot.addEventListener('pointermove', (event) => {
    if (press && Math.hypot(event.clientX - press.x, event.clientY - press.y) > 5) {
      press = null;
    }
  }, true);
  plot.addEventListener('click', () => {
    const start = press;
    press = null;
    if (!start) return;
    if (siteLanePreviewMode === 'click') {
      if (start.site) toggleSelectedSite(start.site);
    } else if (start.touch) {
      activateSiteLaneOverlays(start.site);
    }
  }, true);

  function clearCustomTooltip() {
    atomTooltipActive = false;
    hideLanePreviewTooltip();
    const plotlyHoverLayer = plot.querySelector('.hoverlayer');
    if (plotlyHoverLayer) plotlyHoverLayer.style.display = '';
  }
  // A transport path or WebGL bus can capture the hover at the center of
  // an atom. Give the 18px atom marker precedence inside its own radius.
  function showAtomUnderPointer(event) {
    if (!event || !debuggerFrameNames.length) return false;
    const atom = atomHoverTargetForSite(siteCustomdataNearPointer(event, 9));
    if (!atom) return false;
    const trace = plot.data[atom.curveNumber];
    const layer = plot.querySelector('.hoverlayer');
    if (layer) layer.style.display = 'none';
    showAtomTooltip(atom.customdata, trace.x[atom.pointNumber], trace.y[atom.pointNumber]);
    return true;
  }
  plot.addEventListener('mousemove', function (event) {
    if (!showAtomUnderPointer(event) && atomTooltipActive) clearCustomTooltip();
  });
  plot.addEventListener('mouseleave', clearCustomTooltip);

  plot.on('plotly_afterplot', function () {
    window.setTimeout(() => {
      if (siteLanePreviewMode === 'click' && selectedSites.size) {
        redrawSelectedSiteLaneOverlays();
      } else {
        drawMovePathHoverOverlays();
      }
    }, 0);
  });

  plot.on('plotly_hover', function (event) {
    clearHighlight();
    if (showAtomUnderPointer(event.event)) return;
    const plotlyHoverLayer = plot.querySelector('.hoverlayer');
    if (customPathTooltipActive) {
      if (plotlyHoverLayer) plotlyHoverLayer.style.display = 'none';
      return;
    }
    if (plotlyHoverLayer) plotlyHoverLayer.style.display = '';
    hideLanePreviewTooltip();
    // Resolve previews before the atom-tooltip branches return. In the
    // debugger, either the atom or its coincident SLM site can win the hover;
    // both must expose the site's available lanes as well as the atom label.
    const siteCustomdata = siteCustomdataFromPlotlyEvent(event);
    if (siteLanePreviewMode === 'hover' && siteCustomdata) {
      activateSiteLaneOverlays(siteCustomdata);
    }
    const directSitePoint = event.points.find(
      (item) => item.curveNumber === siteTraceIndex
    );
    const directAtomPoint = event.points.find((item) => {
      const trace = plot.data[item.curveNumber];
      return trace && trace.meta && trace.meta.bloqadeTraceKind === 'atom';
    });
    if (directAtomPoint) {
      // Plotly can return both the animated atom and the static SLM site for
      // coincident points, rendering one native label for each. Replace that
      // whole native hover layer with the atom-only tooltip.
      if (plotlyHoverLayer) plotlyHoverLayer.style.display = 'none';
      showAtomTooltip(
        directAtomPoint.customdata,
        directAtomPoint.x,
        directAtomPoint.y
      );
      return;
    }
    if (directSitePoint) {
      const atomTarget = atomHoverTargetForSite(directSitePoint.customdata);
      if (atomTarget) {
        // Plotly breaks coincident-point hover ties in favor of the static
        // site trace. Hide that tooltip and show the animated atom's data
        // directly so an occupied site has exactly one tooltip: the atom's.
        if (plotlyHoverLayer) plotlyHoverLayer.style.display = 'none';
        showAtomTooltip(
          atomTarget.customdata,
          directSitePoint.x,
          directSitePoint.y
        );
        return;
      }
    }
    const busPoint = event.points.find(
      (item) => busIndexSet.has(item.curveNumber)
    );
    // Once a bus is visible, Plotly may report its endpoint instead of the
    // coincident site marker. Treat an endpoint at a site coordinate as a site
    // hover so lane previews are independent of bus visibility.
    if (!(siteLanePreviewMode === 'hover' && siteCustomdata) && busPoint) {
      drawHighlight(busPoint.curveNumber);
    }
    if (
      siteLanePreviewMode === 'click' &&
      selectedSites.size &&
      siteLaneOverlays.some((element) => !element.isConnected)
    ) {
      redrawSelectedSiteLaneOverlays();
    }
  });

  plot.on('plotly_unhover', function () {
    clearHighlight();
    const plotlyHoverLayer = plot.querySelector('.hoverlayer');
    if (!atomTooltipActive) {
      if (plotlyHoverLayer) plotlyHoverLayer.style.display = '';
      hideLanePreviewTooltip();
    }
    if (siteLanePreviewMode === 'click' && selectedSites.size) {
      window.setTimeout(redrawSelectedSiteLaneOverlays, 0);
    }
  });
  plot.on('plotly_relayout', function () {
    clearHighlight();
    clearSiteLaneOverlays();
    clearMovePathHoverOverlays();
    if (siteLanePreviewMode === 'hover') {
      activeSiteKey = null;
    } else if (selectedSites.size) {
      window.setTimeout(redrawSelectedSiteLaneOverlays, 0);
    }
    window.setTimeout(drawMovePathHoverOverlays, 0);
  });
  plot.on('plotly_animated', function () {
    window.setTimeout(() => {
      if (siteLanePreviewMode === 'click' && selectedSites.size) {
        redrawSelectedSiteLaneOverlays();
      } else {
        drawMovePathHoverOverlays();
      }
    }, 0);
  });
})();
