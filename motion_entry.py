"""Refine a motion file in the shared skeleton-motion format (.npz), without Blender.

The format (also what --dump writes, and what Vivo VideoMocap and the other Actorsmith Studio tools exchange):
    names    [J]            joint names, every parent before its children
    parents  [J]            parent index, -1 for the root
    rest     [J, 4, 4]      rest matrices in armature space
    pose     [F, J, 4, 4]   posed matrices in armature space
    obj      [F, 4, 4]      armature space -> world space; the world is Z-up, in metres
    fps      float
Optional: frame_start (int). Anything else in the file is copied to the output unchanged.

The output is the same file with `pose` replaced by the refined motion; the report goes next to it as
<output>_report.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cli import cfg_from, parse  # noqa: E402
from core import pipeline  # noqa: E402

REQUIRED = ("names", "parents", "rest", "pose", "obj", "fps")


def log(msg):
    print(f"[refine] {msg}", flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise SystemExit(f"{os.path.basename(path)} is not a motion file in the shared format: missing "
                         + ", ".join(missing))
    F, J = data["pose"].shape[:2]
    if data["rest"].shape != (J, 4, 4) or data["obj"].shape != (F, 4, 4) or len(data["names"]) != J:
        raise SystemExit(f"{os.path.basename(path)}: names, rest, pose and obj do not agree in size")
    data["names"] = [str(n) for n in data["names"]]
    data["parents"] = [int(p) for p in data["parents"]]
    if any(p >= j for j, p in enumerate(data["parents"])):
        raise SystemExit(f"{os.path.basename(path)}: every parent has to come before its children")
    data["fps"] = float(data["fps"])
    data.setdefault("frame_start", 0)
    return data


def main(argv):
    args = parse(argv)
    inp = os.path.abspath(args.input)
    if not os.path.isfile(inp):
        raise SystemExit(f"input not found: {inp}")
    out = os.path.abspath(args.output) if args.output else os.path.splitext(inp)[0] + "_refined.npz"
    if not out.lower().endswith(".npz"):
        raise SystemExit("a motion .npz is written as .npz; convert it to FBX with the window or another tool")
    for flag in ("apply", "range", "fps_as", "fps_to", "view_data"):
        if getattr(args, flag):
            raise SystemExit(f"--{flag.replace('_', '-')} needs a file Blender reads (FBX, BVH, ...), not a motion .npz")
    data = load(inp)
    log(f"loaded {os.path.basename(inp)}: {len(data['names'])} joints, {data['pose'].shape[0]} frames at {data['fps']:g} fps")
    res = pipeline.run(data, cfg_from(args), analyze_only=args.analyze_only, log=log)
    report = res["report"]
    if not args.analyze_only and not args.no_export:
        with np.load(inp, allow_pickle=False) as z:
            keep = {k: z[k] for k in z.files}
        keep["pose"] = res["pose"]
        keep["contact_sides"] = np.array(sorted(res["contact"]))
        keep["contact"] = np.array([res["contact"][s] for s in sorted(res["contact"])], dtype=bool).reshape(
            len(res["contact"]), res["pose"].shape[0])
        np.savez_compressed(out, **keep)
        report["output"] = out
        log(f"wrote {out}")
        with open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=float)
    for key, label in (("jitter", "jitter (mean joint acceleration, units/s^2)"),
                       ("foot_slide_mean", "foot slide in contact, mean (units/s)"),
                       ("foot_slide_max", "foot slide in contact, max (units/s)")):
        b, a = report["before"].get(key), report.get("after", {}).get(key)
        if b is not None:
            log(f"{label}: {b:.4g}" + ("" if a is None else f" -> {a:.4g}"))


if __name__ == "__main__":
    main(sys.argv[1:])
