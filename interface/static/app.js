import {drawScene} from "./scene.js";
import {describe, explanations, verdict} from "./captions.js";

const get = id => document.getElementById(id);
const instance = get("instance"), method = get("method");
const timeline = get("timeline"), subset = get("subset");
const names = Object.fromEntries([...method.options].map(option => [option.value, option.text]));
let data, index, pending, timer;

function duration(seconds) {
  return seconds < .01 ? "< 0.01 s" : `${seconds.toFixed(2)} s`;
}

function showResults() {
  const best = data.kind === "optimal" ? "Known optimum" : "Best known size";
  get("reference").textContent = `${best} · ${data.reference}`;
  const max = Math.max(...data.results.map(r => r.size));
  get("rows").replaceChildren(...data.results.map(row => {
    const tr = document.createElement("tr");
    tr.title = row.id;
    const button = document.createElement("button");
    button.className = "link";
    button.textContent = names[row.method];
    button.onclick = () => {
      method.value = row.method;
      load(true);
      get("title").scrollIntoView();
    };
    tr.insertCell().append(button);
    const bar = document.createElement("progress");
    bar.max = max;
    bar.value = row.size;
    bar.setAttribute("aria-label", "Cover size");
    tr.insertCell().append(bar, String(row.size));
    tr.insertCell().textContent = duration(row.time);
    const badge = document.createElement("span");
    badge.className = "badge " + (row.size <= data.reference ? "done" : "other");
    badge.textContent = verdict(row, data);
    tr.insertCell().append(badge);
    return tr;
  }));
}

function entry(number, label, value, jump) {
  const row = document.createElement(jump ? "button" : "div");
  row.className = "entry";
  const index = document.createElement("span");
  index.className = "number";
  index.textContent = String(number).padStart(2, "0");
  const gain = document.createElement("span");
  gain.className = "gain";
  gain.textContent = value;
  row.append(index, label, gain);
  if (jump) row.onclick = jump;
  return row;
}

function showHistory() {
  const history = get("history");
  const start = Math.max(0, index - 6);
  history.replaceChildren(...data.frames.slice(start, index + 1).map((frame, offset) => {
    const position = start + offset;
    const change = frame.gained - frame.lost;
    const value = change ? `${change > 0 ? "+" : ""}${change} pts` : `${frame.covered}/${data.n}`;
    const label = frame.action === "result" ? "Final cover" : describe(frame, data)[0];
    const row = entry(position + 1, label, value, () => jump(position));
    if (position === index) row.classList.add("current");
    return row;
  }));
  history.scrollTop = history.scrollHeight;
}

function showOutcome() {
  const {run, kind, reference} = data;
  const heading = document.createElement("strong");
  heading.textContent = run.size === null ? "No complete solution" : `${names[run.method]} · ${verdict(run, data)}`;
  const notes = [];
  if (run.timed_out) notes.push(`The ${run.budget} s time limit was reached.`);
  if (run.reason === "memory_limit") notes.push("The solver reached its state limit.");
  if (run.bound != null && !run.proved) notes.push(`Lower bound: ${run.bound} cameras.`);
  if (run.proved) notes.push("This run proved that no smaller cover exists.");
  else if (kind === "optimal") notes.push(`The known optimum is ${reference}. This run did not prove optimality.`);
  else notes.push(`The best known size in the dataset is ${reference}. The optimum is unknown.`);
  const outcome = get("outcome");
  outcome.classList.toggle("warning", run.size === null);
  outcome.replaceChildren(heading, notes.join(" "));
  if (run.trajectory.length) {
    const trajectory = document.createElement("div");
    trajectory.className = "trajectory";
    trajectory.textContent = "Best cover over time";
    for (const [time, size] of run.trajectory) {
      trajectory.append(entry(trajectory.childElementCount + 1, `${size} cameras`, duration(time)));
    }
    outcome.append(trajectory);
  }
}

function draw() {
  drawScene(data, index, subset.value, get("fields").checked);
}

function showStep(position) {
  const {frames, n, cameras, run} = data;
  index = Math.max(0, Math.min(position, frames.length - 1));
  const frame = frames[index];
  const done = index === frames.length - 1;
  if (done) pause();
  const status = get("status");
  status.textContent = done ? (run.size === null ? "Stopped" : "Result") : `Step ${index + 1} of ${frames.length}`;
  status.classList.toggle("done", done && run.size !== null);
  get("count").textContent = `${frame.covered} / ${n}`;
  get("progress").value = frame.covered;
  const count = frame.selected.length;
  get("active").textContent = `${count} active camera${count === 1 ? "" : "s"}`;
  get("position").textContent = `${index + 1} / ${frames.length}`;
  timeline.value = index + 1;
  get("prev").disabled = get("reset").disabled = index === 0;
  get("next").disabled = get("finish").disabled = done;
  get("play").disabled = frames.length === 1;
  get("comparison").hidden = get("outcome").hidden = !done;
  [get("step-title").textContent, get("details").textContent] = describe(frame, data);
  subset.replaceChildren(new Option("All cameras", ""),
    ...frame.selected.map(j => new Option(`${cameras[j].label} · ${cameras[j].elements.length} points`, j)));
  subset.disabled = !count;
  const skip = get("skip");
  skip.hidden = true;
  if (frame.action === "initial") {
    skip.hidden = false;
    skip.textContent = "Skip Greedy";
    skip.onclick = () => jump(frames.findIndex(f => f.action !== "initial"));
  } else if (run.method.startsWith("dp_") && frame.action !== "rebuild" && !done) {
    const path = frames.findIndex(f => f.action === "rebuild");
    skip.hidden = path < 0;
    skip.textContent = "Rebuild";
    skip.onclick = () => jump(path);
  }
  showHistory();
  draw();
}

function pause() {
  clearInterval(timer);
  timer = null;
  get("play").textContent = "Play";
}

function jump(position) {
  pause();
  showStep(position);
}

function configureRun(notice) {
  const {run, hall, n, m, frames, name} = data;
  get("description").textContent = `${hall.width} × ${hall.height} m · ${n} points · ${m} candidate cameras · ${hall.fov}° field of view`;
  get("source").textContent = run.id || `Local · ${run.budget} s limit`;
  get("notice").hidden = !notice;
  get("notice").textContent = notice;
  get("stage").textContent = run.id ? "Verify the cover" : "Follow the steps";
  const sample = get("sampling");
  sample.hidden = false;
  if (run.id) sample.textContent = "Archived solution · These steps check coverage. Run locally to explore the algorithm.";
  else if (run.sampled) {
    sample.textContent = "Sampled replay · Early steps, checkpoints and all improvements. Changes compare consecutive views.";
  } else sample.hidden = true;
  get("small").hidden = name === "camera_small" || run.size !== null;
  get("local").hidden = !run.id;
  get("recorded").hidden = !data.archived || Boolean(run.id);
  let work = "";
  if (run.checked != null) work = ` · ${run.checked.toLocaleString("en-US")} trials`;
  else if (run.steps != null) work = ` · ${run.steps.toLocaleString("en-US")} moves`;
  else if (run.nodes != null) work = ` · ${run.nodes.toLocaleString("en-US")} nodes`;
  get("timing").textContent = `${duration(run.time)} total${work} · ${run.id ? "Shuffle " + run.shuffle : "Seed " + run.seed}`;
  timeline.max = frames.length;
  get("progress").max = n;
  showResults();
  showOutcome();
  showStep(0);
}

async function load(recorded = false) {
  pause();
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const key = method.value;
  get("title").textContent = `Camera placement · ${names[key]}`;
  get("explanation").textContent = explanations[key];
  get("status").textContent = "Loading";
  get("status").classList.remove("done");
  get("source").textContent = get("description").textContent = "";
  get("view").hidden = get("playback").hidden = true;
  get("message").hidden = false;
  get("message").textContent = recorded ? "Opening the archived cover…" : "Running the solver locally…";
  const request = async () => {
    const response = await fetch(`/api/demo/${instance.value}/${key}${recorded ? "?recorded=1" : ""}`,
      {signal: controller.signal, cache: "no-store"});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result;
  };
  try {
    let notice = "";
    let result = await request();
    if (controller.signal.aborted) return;
    if (result.run.reason === "too_large") {
      const limit = key === "dp_bottom_up" ? "The table is limited to 2²⁰ entries (20 points)." : "The recursion guard allows up to 500 points.";
      notice = `${result.name} has ${result.n} points. ${limit} Switched to the 8-point hall for this demonstration.`;
      instance.value = "camera_small";
      result = await request();
    }
    if (controller.signal.aborted) return;
    data = result;
    get("message").hidden = true;
    get("view").hidden = get("playback").hidden = false;
    configureRun(notice);
  } catch (error) {
    if (controller.signal.aborted) return;
    get("status").textContent = "Unavailable";
    get("view").hidden = get("playback").hidden = true;
    get("message").hidden = false;
    get("message").textContent = error.message;
  } finally {
    if (pending === controller) pending = null;
  }
}

instance.onchange = method.onchange = () => load();
get("prev").onclick = () => jump(index - 1);
get("next").onclick = () => jump(index + 1);
get("finish").onclick = () => jump(data.frames.length - 1);
get("reset").onclick = () => jump(0);
get("local").onclick = () => load();
get("recorded").onclick = () => load(true);
get("small").onclick = () => {
  instance.value = "camera_small";
  load();
};
get("play").onclick = () => {
  if (timer) return pause();
  if (index === data.frames.length - 1) showStep(0);
  get("play").textContent = "Pause";
  timer = setInterval(() => showStep(index + 1), 1400);
};
timeline.oninput = () => jump(Number(timeline.value) - 1);
subset.onchange = () => { pause(); draw(); };
get("fields").onchange = draw;
document.addEventListener("keydown", event => {
  if (pending || get("playback").hidden || event.target.matches("select, input")) return;
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === "ArrowLeft") jump(index - 1);
  if (event.key === "ArrowRight") jump(index + 1);
});
load();
