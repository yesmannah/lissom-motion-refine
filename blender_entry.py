"""Entry point executed by Blender. Use refine.py to launch it."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_io as bio  # noqa: E402
from core import pipeline  # noqa: E402


class Progress:
    """Prints how far the run is, as a share of the expected total, for the window's progress bar.

    Each stage has a rough weight (seconds on a long clip); the bar only needs to be about right.
    """
    WEIGHT = dict(read=8, sample=10, smooth=2, smooth_ai=12, fingers=0.5, prior=55, physics=27, footlock=0.5,
                  guard=2.5, mesh=2, save=0.5, write=1, export=20)

    def __init__(self, stages):
        self.stages = stages
        self.total = float(sum(self.WEIGHT[s] for s in stages))
        self.at = {}
        done = 0.0
        for s in stages:
            self.at[s] = (done / self.total, (done + self.WEIGHT[s]) / self.total)
            done += self.WEIGHT[s]
        self.now = None

    def start(self, name):
        if name in self.at:
            self.now = name
            a, b = self.at[name]
            print(f"[refine] progress {a:.3f} {b:.3f} {name}", flush=True)

    def within(self, fraction):
        if self.now:
            a, b = self.at[self.now]
            print(f"[refine] progress {a + (b - a) * fraction:.3f} {b:.3f} {self.now}", flush=True)


def log(msg):
    print(f"[refine] {msg}", flush=True)


def parse(argv):
    p = argparse.ArgumentParser(prog="refine.py", description="Clean up video-mocap FBX animation.")
    p.add_argument("input", help="input FBX")
    p.add_argument("output", nargs="?", help="output FBX (default: <input>_refined.fbx)")
    p.add_argument("--smooth", type=float, default=pipeline.DEFAULTS["smooth_s"], metavar="SEC",
                   help="smoothing window in seconds, 0 turns it off (default %(default)s)")
    p.add_argument("--ai", action="store_true",
                   help="smooth with SmoothNet, a learned filter, instead of the classic one")
    p.add_argument("--ai-model", default=pipeline.DEFAULTS["smoothnet_model"], metavar="NAME",
                   help="SmoothNet weights: h36m, pw3d, or a path to a converted .npz (default %(default)s)")
    p.add_argument("--ai-fps", type=float, default=pipeline.DEFAULTS["smoothnet_fps"], help=argparse.SUPPRESS)
    p.add_argument("--ai-no-centre", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prior", action="store_true",
                   help="experimental: also pull the motion towards what the HuMoR motion prior finds "
                        "plausible (SMPL-type skeletons at 30 fps only, needs PyTorch)")
    p.add_argument("--prior-strength", type=float, default=1.0, metavar="X",
                   help="how far the prior may move joints away from the capture; 1 is about 1.5 cm (default %(default)s)")
    p.add_argument("--physics", action="store_true",
                   help="experimental: let a simulated body with weight follow the motion, on a solid "
                        "floor (needs the mujoco package in the helper Python)")
    p.add_argument("--physics-assist", type=float, default=1.0, metavar="X",
                   help="strength of the invisible force that keeps the simulated body on the captured "
                        "path; lower is more physical but drifts further (default %(default)s)")
    p.add_argument("--physics-stiffness", type=float, default=20.0, metavar="HZ",
                   help="how tightly joints follow the capture; lower is looser and smoother (default %(default)s)")
    p.add_argument("--no-despike", action="store_true", help="keep single-frame pops")
    p.add_argument("--no-adapt", action="store_true",
                   help="apply the corrections at full strength even if the capture is clean")
    p.add_argument("--no-footlock", action="store_true", help="skip foot contact correction")
    p.add_argument("--no-fingers", action="store_true",
                   help="leave frozen (uncaptured) fingers as they are instead of relaxing them")
    p.add_argument("--finger-motion", type=float, default=pipeline.DEFAULTS["finger_motion"], metavar="X",
                   help="strength of the subtle procedural motion given to relaxed fingers, "
                        "0 keeps them still (default %(default)s)")
    p.add_argument("--left-foot", metavar="BONE", help="left foot bone name if auto-detection fails")
    p.add_argument("--right-foot", metavar="BONE", help="right foot bone name if auto-detection fails")
    p.add_argument("--contact-speed", type=float, default=pipeline.DEFAULTS["vel_thr"], metavar="V",
                   help="a foot slower than this counts as planted, in leg lengths per second; "
                        "lower it if moving feet get stuck, raise it if sliding remains (default %(default)s)")
    p.add_argument("--max-fix", type=float, default=pipeline.DEFAULTS["max_fix"], metavar="D",
                   help="largest distance a planted foot may be moved, in leg lengths (default %(default)s)")
    p.add_argument("--analyze-only", action="store_true", help="only measure the input, write no FBX")
    p.add_argument("--no-export", action="store_true", help="refine but write no motion file (use --save-result)")
    p.add_argument("--save-result", metavar="NPZ", help="save the refined animation so that it can be exported later")
    p.add_argument("--apply", metavar="NPZ", help="skip refinement: write a result saved with --save-result to the output")
    p.add_argument("--view-data", metavar="NPZ", help="also save joint positions before and after, for viewer.py")
    p.add_argument("--fps-as", type=float, metavar="FPS",
                   help="the file's frame rate is wrong: read its frames as being at this rate")
    p.add_argument("--fps-to", type=float, metavar="FPS", help="convert the motion to this frame rate")
    p.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="refine (or, with --apply, write) only these frames")
    p.add_argument("--start-at", type=int, metavar="N",
                   help="with --apply: number the first written frame N")
    p.add_argument("--dump", help=argparse.SUPPRESS)  # npz of the refined pose arrays, for experiments
    p.add_argument("--truth", help=argparse.SUPPRESS)  # npz with names + world positions, for testing
    return p.parse_args(argv)


def truth_error(path, names, world):
    """Mean joint distance to a reference motion, matched by bone name."""
    ref = np.load(path, allow_pickle=False)
    ref_names = [str(n) for n in ref["names"]]
    pairs = [(names.index(n), i) for i, n in enumerate(ref_names) if n in names]
    F = min(world.shape[0], ref["world"].shape[0])
    a = world[:F, [p[0] for p in pairs]]
    b = ref["world"][:F, [p[1] for p in pairs]]
    return float(np.linalg.norm(a - b, axis=-1).mean())


def mesh_data(arm, data, res):
    """Bone matrices for the viewer, and the skinned mesh if the file has one.

    Without a mesh the viewer dresses the skeleton in a stand-in body, which needs the matrices too.
    """
    out = dict(rest=data["rest"].astype(np.float32), obj=data["obj"].astype(np.float32),
               pose_before=data["pose"][:, :, :3].astype(np.float32),
               pose_after=res["pose"][:, :, :3].astype(np.float32))
    try:
        mesh = bio.extract_mesh(arm, data["names"])
    except Exception as e:  # display only: never fail the refinement over it
        log(f"mesh: could not be read for display ({e})")
        return out
    if mesh is None:
        return out
    log(f"mesh: {len(mesh['verts'])} vertices, {len(mesh['tris'])} triangles for display")
    return dict(out, mesh_verts=mesh["verts"], mesh_normals=mesh["normals"], mesh_tris=mesh["tris"],
                mesh_bone=mesh["bone"], mesh_weight=mesh["weight"])


def apply_saved(arm, saved, out, prog, frames=None, start_at=None):
    """Write a refinement computed earlier onto the freshly imported skeleton and export it.

    frames: (first, last) to write only a part; start_at: the number the first written frame gets.
    """
    with np.load(saved, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        missing = [n for n in names if n not in arm.pose.bones]
        if missing:
            raise SystemExit(f"the saved result does not belong to this file (bone {missing[0]} is missing)")
        start = int(z["frame_start"])
        loc, quat, scale, pose = z["loc"], z["quat"], z["scale"], z["pose"]
        if frames:
            i0, i1 = max(frames[0] - start, 0), min(frames[1] - start + 1, loc.shape[0])
            if i1 - i0 < 2:
                raise SystemExit("the frame range has no frames of this motion")
            loc, quat, scale, pose = loc[i0:i1], quat[i0:i1], scale[i0:i1], pose[i0:i1]
            start += i0
        if start_at is not None and start_at != start:
            bio.move_keys(shift=start_at - start)  # whatever else is animated moves along
            start = start_at
        prog.start("write")
        bio.write_anim(arm, names, loc, quat, scale, start)
        err = bio.check_applied(arm, names, pose, start)
        log(f"frames {start} to {start + loc.shape[0] - 1} ({loc.shape[0]} frames)")
    prog.start("export")
    bio.export_any(out, arm)
    prog.within(1.0)
    log(f"wrote {out}")
    log(f"apply_error: {err:.4g}")


def main():
    args = parse(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    inp = os.path.abspath(args.input)
    if not os.path.isfile(inp):
        raise SystemExit(f"input not found: {inp}")
    ext = os.path.splitext(inp)[1].lower()
    out = os.path.abspath(args.output) if args.output else (
        os.path.splitext(inp)[0] + "_refined" + (ext if ext in bio.EXPORT_TYPES else ".fbx"))

    if args.apply:
        prog = Progress(["read", "write", "export"])
    else:
        run = [] if args.analyze_only else (
            ["smooth_ai" if args.ai else "smooth", "fingers"] + ["prior"] * args.prior + ["physics"] * args.physics)
        prog = Progress(["read", "sample"] + run + ["footlock"] + ([] if args.analyze_only else ["guard"])
                        + ["mesh"] * bool(args.view_data) + ["save"])
    prog.start("read")
    bio.reset_scene()
    try:
        bio.import_any(inp)
    except RuntimeError as e:
        raise SystemExit(str(e))
    arm = bio.pick_armature()
    if arm is None:
        raise SystemExit("no animated skeleton found in the file")
    bio.retime(args.fps_as, args.fps_to)
    if args.apply:
        return apply_saved(arm, args.apply, out, prog, args.range, args.start_at)
    prog.start("sample")
    data = bio.extract(arm, prog.within)
    log(f"loaded {os.path.basename(inp)}: armature '{arm.name}', {len(data['names'])} bones, "
        f"{data['pose'].shape[0]} frames at {data['fps']:g} fps")

    cfg = dict(physics=args.physics, physics_opts=dict(assist=args.physics_assist, stiffness=args.physics_stiffness),
               motion_prior=args.prior, prior_opts=dict(sigma=0.015 * max(args.prior_strength, 1e-3)),
               smoother="smoothnet" if args.ai else "classic", smoothnet_model=args.ai_model,
               smoothnet_centre=not args.ai_no_centre, smoothnet_fps=args.ai_fps, smooth_s=args.smooth, despike=not args.no_despike, adapt=not args.no_adapt, footlock=not args.no_footlock,
               left_foot=args.left_foot, right_foot=args.right_foot, fingers=not args.no_fingers, finger_motion=args.finger_motion,
               vel_thr=args.contact_speed, max_fix=args.max_fix)
    stage = lambda name: prog.start("smooth_ai" if name == "smooth" and args.ai else name)
    part = None
    if args.range and not args.analyze_only:
        f0, F = data["frame_start"], data["pose"].shape[0]
        a, b = max(args.range[0], f0), min(args.range[1], f0 + F - 1)
        if b - a < 1:
            raise SystemExit("the frame range has no frames of this motion")
        pad = int(round(data["fps"]))  # a second on either side, so that the filters have something to lean on
        i0, i1 = max(a - f0 - pad, 0), min(b - f0 + 1 + pad, F)
        if (i0, i1) != (0, F):
            part = (i0, i1)
            log(f"range: refining frames {a} to {b} only")
    if part:
        # The part is refined; around it the motion stays as it is in the file.
        i0, i1 = part
        res = pipeline.run(data, cfg, analyze_only=True, log=lambda m: None)
        sub = pipeline.run(dict(data, pose=data["pose"][i0:i1], obj=data["obj"][i0:i1], frame_start=data["frame_start"] + i0),
                           cfg, log=log, stage=stage)
        for key in ("pose", "world", "loc", "quat", "scale"):
            res[key] = res[key].copy()
            res[key][i0:i1] = sub[key]
        from core import xform
        res["quat"] = xform.continuous(res["quat"])
        for side, mask in sub["contact"].items():
            if side in res["contact"]:
                res["contact"][side] = res["contact"][side].copy()
                res["contact"][side][i0:i1] = mask
        res["report"] = dict(sub["report"], range=[a, b])
    else:
        res = pipeline.run(data, cfg, analyze_only=args.analyze_only, log=log, stage=stage)
    report = res["report"]
    if args.truth:
        report["truth_error_before"] = truth_error(args.truth, data["names"], res["world_before"])
        if not args.analyze_only:
            report["truth_error_after"] = truth_error(args.truth, data["names"], res["world"])

    if args.dump:
        np.savez(args.dump, names=np.array(data["names"]), parents=np.array(data["parents"]), rest=data["rest"],
                 pose=res["pose"], obj=data["obj"], fps=data["fps"])
    if args.view_data:
        prog.start("mesh")
        sides = sorted(res["contact"])
        np.savez_compressed(args.view_data, names=np.array(data["names"]), parents=np.array(data["parents"]),
                            fps=data["fps"], before=res["world_before"].astype(np.float32),
                            after=res["world"].astype(np.float32), refined=not args.analyze_only,
                            frame_start=data["frame_start"], contact_sides=np.array(sides),
                            contact=np.array([res["contact"][s] for s in sides], dtype=bool).reshape(len(sides), data["pose"].shape[0]),
                            **mesh_data(arm, data, res),
                            floor=float(report.get("ground_height", {}).get("toe", np.nan)))
    prog.start("save")
    if args.save_result and not args.analyze_only:
        np.savez(args.save_result, names=np.array(data["names"]), loc=res["loc"], quat=res["quat"], scale=res["scale"],
                 pose=res["pose"], frame_start=data["frame_start"])
        with open(os.path.splitext(args.save_result)[0] + "_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        log("result kept for export")
    if not args.analyze_only and not args.no_export:
        bio.write_anim(arm, data["names"], res["loc"], res["quat"], res["scale"], data["frame_start"])
        report["apply_error"] = bio.check_applied(arm, data["names"], res["pose"], data["frame_start"])
        bio.export_any(out, arm)
        report["output"] = out
        log(f"wrote {out}")
        report_path = os.path.splitext(out)[0] + "_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    def line(key, label):
        b = report["before"].get(key)
        if b is None:
            return
        a = report.get("after", {}).get(key)
        if a is None:
            log(f"{label}: {b:.4g}")
        else:
            log(f"{label}: {b:.4g} -> {a:.4g} ({100 * (a - b) / b if b else 0:+.0f}%)")

    line("jitter", "jitter (mean joint acceleration, units/s^2)")
    line("foot_slide_mean", "foot slide in contact, mean (units/s)")
    line("foot_slide_max", "foot slide in contact, max (units/s)")
    line("ground_error_mean", "foot height error in contact (units)")
    for k in ("truth_error_before", "truth_error_after", "apply_error"):
        if k in report:
            log(f"{k}: {report[k]:.4g}")


main()
