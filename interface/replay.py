"""Turn search snapshots into replay frames, keeping verification separate from search."""


def prefixes(action, selected):
    for end in range(1, len(selected) + 1):
        yield dict(action=action, selected=selected[:end])


def build_frames(inst, run, events):
    method = run["method"]
    selected = run["selected"]
    frames = []
    if run["id"]:
        # Archived runs store the final selection without the search history.
        frames.extend(prefixes("verify", selected))
    else:
        for event in events:
            if event["action"] == "initial":
                frames.extend(prefixes("initial", event["selected"]))
            else:
                frames.append(event)
        if method.startswith("dp_"):
            frames.extend(prefixes("rebuild", selected))

    if run["size"] is None:
        # Never pass off the last *sampled* combination as a valid solution.
        frames.append(dict(action="stopped", selected=frames[-1]["selected"] if frames else []))
    else:
        frames.append(dict(action="result", selected=selected))

    previous = set()
    for frame in frames:
        covered = set()
        for j in frame["selected"]:
            covered.update(inst.sets[j])
        frame.update(covered=len(covered), gained=len(covered - previous), lost=len(previous - covered))
        previous = covered
    return frames
