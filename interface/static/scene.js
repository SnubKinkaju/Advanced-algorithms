// Use metres for the floor plan and a fixed SVG width for markers and text.
const orange = "var(--orange)", green = "var(--green)", grey = "var(--dot)";
const width = 900;

function svgElement(tag, attributes, title) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (title) {
    const tooltip = svgElement("title", {});
    tooltip.textContent = title;
    node.append(tooltip);
  }
  return node;
}

function drawFields(svg, hall, visible, highlighted) {
  const clip = svgElement("clipPath", {id: "floor-boundary"});
  clip.append(svgElement("rect", {width: hall.width, height: hall.height}));
  const scale = width / hall.width;
  const fields = svgElement("g", {
    transform: `translate(0 ${hall.height * scale}) scale(${scale} -${scale})`,
    "clip-path": "url(#floor-boundary)",
  });
  svg.append(clip, fields);
  // Cap the opacity of each layer so dense overlaps never obscure the points.
  for (const active of [false, true]) {
    const color = active ? orange : green;
    const layer = svgElement("g", {fill: color, stroke: color, opacity: active ? .85 : .65,
      "fill-opacity": active ? .22 : .21, "stroke-width": (active ? 1.8 : 1.3) / scale});
    for (const camera of visible) {
      if (highlighted.has(camera) !== active) continue;
      const [cx, cy] = camera.position;
      const field = camera.radius
        ? svgElement("circle", {cx, cy, r: camera.radius})
        : svgElement("polygon", {points: camera.outline.join(" ")});
      field.setAttribute("data-camera", camera.label);
      layer.append(field);
    }
    fields.append(layer);
  }
}

function drawMounts(svg, visible, highlighted, sx, sy, points) {
  const targets = new Set(points.map(point => point.join(",")));
  const mounts = new Map();
  for (const camera of visible) {
    const key = camera.position.join(",");
    if (!mounts.has(key)) mounts.set(key, []);
    mounts.get(key).push(camera);
  }
  const labels = [];
  for (const group of mounts.values()) {
    const [x, y] = group[0].position;
    const focus = group.find(c => highlighted.has(c));
    const fill = focus ? orange : green;
    const names = group.map(s => s.label).join(", ");
    const cx = sx(x), cy = sy(y);
    // In the medium hall a monitored point can lie directly under a mount.
    // Leave its centre visible. Its coverage still comes from the instance.
    if (targets.has(group[0].position.join(","))) {
      svg.append(svgElement("circle", {cx, cy, r: 9, fill: "none", stroke: fill, "stroke-width": 2.5}, names));
    } else {
      svg.append(svgElement("circle", {cx, cy, r: 6, fill, stroke: "white", "stroke-width": 1.8}, names));
    }
    if (visible.length > 32 && !focus) continue;
    const text = group.length > 1 ? `${(focus || group[0]).label} +${group.length - 1}` : names;
    const end = cx > width - text.length * 10 - 18;
    const label = svgElement("text", {
      x: cx + (end ? -10 : 10), y: cy + (cy < 16 ? 17 : -7),
      "text-anchor": end ? "end" : "start", class: "camera-label", fill,
    }, names);
    label.append(text);
    labels.push(label);
  }
  svg.append(...labels);
}

function showLegend(entries) {
  document.getElementById("legend").replaceChildren(...entries.map(([color, text]) => {
    const item = document.createElement("span");
    item.style.setProperty("--color", color);
    item.textContent = text;
    return item;
  }));
}

export function drawScene(data, index, inspect, fields) {
  const {hall, cameras, frames} = data;
  const frame = frames[index];
  const visible = frame.selected.map(j => cameras[j]);
  const previous = new Set(frames[index - 1]?.selected || []);
  const added = frame.selected.filter(j => !previous.has(j));
  const highlighted = new Set(inspect !== "" ? [cameras[inspect]] :
    frame.action === "result" ? [] : added.map(j => cameras[j]));
  const covered = new Set(visible.flatMap(c => c.elements));
  const focus = new Set([...highlighted].flatMap(c => c.elements));
  const lost = new Set();
  if (inspect === "" && frame.action !== "result") {
    // Keep previously covered points green even inside a newly added field.
    for (const id of previous) {
      for (const point of cameras[id].elements) {
        focus.delete(point);
        if (!covered.has(point)) lost.add(point);
      }
    }
  }
  const legend = [];
  if (highlighted.size) {
    const name = inspect !== "" ? cameras[inspect].label : "New coverage";
    legend.push([orange, `${name} · ${focus.size} point${focus.size === 1 ? "" : "s"}`]);
  }
  if (lost.size) legend.push(["var(--lost)", `Lost · ${lost.size}`]);
  const existing = inspect !== "" ? "Other covered points" : "Already covered";
  if (covered.size > focus.size) legend.push([green, focus.size ? existing : "Covered points"]);
  if (covered.size + lost.size < data.n) legend.push([grey, "Uncovered"]);
  if (hall.stands.length) legend.push(["var(--stand)", "Stand"]);
  showLegend(legend);

  const scale = width / hall.width;
  const sx = x => x * scale;
  const sy = y => (hall.height - y) * scale;
  const svg = svgElement("svg", {
    viewBox: `-9 -9 ${width + 18} ${hall.height * scale + 18}`, class: "floor", role: "img",
    "aria-label": `${visible.length} cameras cover ${covered.size} of ${data.n} points.`,
  });
  if (fields) drawFields(svg, hall, visible, highlighted);
  for (const [x0, y0, x1, y1] of hall.stands) {
    svg.append(svgElement("rect", {
      x: sx(x0), y: sy(y1), width: sx(x1 - x0), height: sx(y1 - y0),
      rx: 2, fill: "var(--stand)",
    }));
  }
  hall.points.forEach(([x, y], i) => {
    const fill = focus.has(i) ? orange : covered.has(i) ? green : grey;
    if (lost.has(i)) {
      svg.append(svgElement("circle", {
        cx: sx(x), cy: sy(y), r: data.n > 500 ? 5 : 7, fill: "none",
        stroke: "var(--lost)", "stroke-width": 1.5, class: "lost",
      }));
    }
    svg.append(svgElement("circle", {
      cx: sx(x), cy: sy(y), r: data.n > 500 ? 2.8 : data.n < 20 ? 6 : 3.8,
      fill: lost.has(i) ? "var(--lost)" : fill,
      stroke: "white", "stroke-width": .75,
    }, `P${i + 1} · ${covered.has(i) ? "covered" : "uncovered"}`));
  });
  drawMounts(svg, visible, highlighted, sx, sy, hall.points);
  document.getElementById("scene").replaceChildren(svg);
}
