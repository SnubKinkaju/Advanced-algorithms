export const explanations = {
  greedy: "Add the camera that sees the most uncovered points. Break ties in file order.",
  greedy_random: "Choose randomly among cameras tied for the most new points.",
  greedy_clean: "Build a Greedy cover, then remove each camera whose points are all covered by others.",
  rwls: "Remove a camera and try to repair the cover by swapping cameras. Points that stay uncovered gain weight.",
  simulated_annealing: "Try a different cover. A high temperature makes larger covers easier to accept. Keep the best one found.",
  brute_force: "Test combinations in order of size. The first complete cover is optimal.",
  dp_bottom_up: "Store the smallest number of cameras found for each set of covered points. Rebuild the cover from these entries.",
  dp_memoized: "Try one more camera at a time. Reuse the saved answer whenever the same points are covered.",
  branch_and_bound: "Start with Greedy. Skip branches that cannot improve the best cover, using the maximum possible gain per camera.",
  branch_and_bound_v2: "Start with Greedy. Use the largest gains and points that need separate cameras to rule out branches.",
};

const cuts = {
  depth: "Even one more camera would reach the current best size.",
  count: "Even at the maximum gain per camera, this branch cannot beat the best cover.",
  gains: "Even the largest remaining gains combined cannot beat the best cover.",
  disjoint: "Too many remaining points require separate cameras to improve the best cover.",
};

export function verdict(row, data) {
  if (row.proved) return "Proved optimal";
  if (data.kind === "optimal") return row.size === data.reference ? "Matches optimum" : "Above optimum";
  if (row.size === data.reference) return "Matches best known";
  return row.size > data.reference ? "Above best known" : "Improves reference";
}

export function describe(frame, data) {
  const {action, selected, gained, covered, number} = frame;
  const {run, n} = data;
  const last = `C${selected.at(-1) + 1}`;
  const gain = `${last} covers ${gained} new point${gained === 1 ? "" : "s"}.`;
  const missing = n - covered;
  switch (action) {
    case "greedy": {
      const tie = run.method === "greedy_random" ? "Random choice" : "First in file order";
      return [`Add ${last}`, gain + (frame.ties > 1 ? ` ${tie} among ${frame.ties} tied cameras.` : " No other camera adds as many.")];
    }
    case "cleanup":
      return selected.includes(frame.subset)
        ? [`Keep C${frame.subset + 1}`, "At least one point depends on this camera alone."]
        : [`Remove C${frame.subset + 1}`, "All its points are still covered by other cameras."];
    case "initial": return [`Greedy start · Add ${last}`, gain];
    case "remove": return [`Remove C${frame.subset + 1}`, `Try a smaller cover. Points left uncovered: ${missing}.`];
    case "swap":
      return [`Swap ${number} · C${frame.removed + 1} → C${frame.added + 1}`,
        `Target P${frame.target + 1} has weight ${frame.weight}. ${missing ? "Each remaining uncovered point gains one unit of weight." : "All points are covered again."}`];
    case "uphill":
    case "accept":
    case "reject": {
      const change = frame.delta > 0 ? `+${frame.delta}` : frame.delta;
      const decision = action === "reject" ? "Rejected" : frame.improved ? "New best" : "Accepted";
      return [`Move ${number} · ${decision}`,
        `Temperature ${frame.temperature.toPrecision(3)}. Proposed size change: ${change}. ` +
        (action === "reject" ? "Keep the previous cover." : action === "uphill" ? "Explore a larger cover." : "Keep the new cover.")];
    }
    case "trial":
      return [`Trial ${number.toLocaleString("en-US")}`, !missing ? "First complete cover. All smaller sizes have been ruled out."
        : `Test ${selected.length ? selected.map(j => "C" + (j + 1)).join(", ") : "the empty set"}. Points still missing: ${missing}.`];
    case "extend": return [`Try ${last}`, gain + " Solve the remaining subproblem."];
    case "state": return [`Store a state · ${last}`, `Best cost so far for this exact set of ${covered} points: ${selected.length}.`];
    case "memo": return ["Reuse a saved result", `This set of points was seen before. Extra cameras needed: ${frame.cost}.`];
    case "rebuild": return [`Rebuild · ${last}`, "Follow the stored choices for the returned cover."];
    case "bound":
      return ["Compare bounds", `At least ${frame.bound} cameras are required. Greedy used ${selected.length}. ` +
        (frame.bound === selected.length ? "No branching is needed." : "Search for a smaller cover.")];
    case "branch": return [`Node ${number.toLocaleString("en-US")}`, `Explore this partial selection. Best complete cover so far: ${frame.best}.`];
    case "cut": return ["Skip this branch", cuts[frame.reason]];
    case "best": return ["New best cover", `All ${n} points are covered with ${selected.length} cameras.`];
    case "verify": return [`Check ${last}`, gain + " Checking the returned solution in sequence."];
    case "stopped": return ["No cover returned", run.checked
      ? `${run.checked.toLocaleString("en-US")} combinations tested. The last displayed trial is incomplete.`
      : "The run stopped before finding a complete cover."];
    case "result": return [`${run.size} cameras · ${verdict(run, data)}`, `All ${n} monitored points are covered.`];
  }
}
