"""Command-line options of refine.py, shared by the Blender entry (FBX and other files) and the motion-file
entry (.npz in the shared skeleton-motion format, no Blender). Needs only numpy."""
import argparse

from core import pipeline


def parse(argv):
    p = argparse.ArgumentParser(prog="refine.py", description="Clean up video-mocap FBX animation.")
    p.add_argument("input", help="input FBX (or another file Blender reads), or a motion .npz in the shared format")
    p.add_argument("output", nargs="?", help="output file (default: <input>_refined.fbx, or <input>_refined.npz for a .npz)")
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


def cfg_from(args):
    """Pipeline settings from the parsed options."""
    return dict(physics=args.physics, physics_opts=dict(assist=args.physics_assist, stiffness=args.physics_stiffness),
                motion_prior=args.prior, prior_opts=dict(sigma=0.015 * max(args.prior_strength, 1e-3)),
                smoother="smoothnet" if args.ai else "classic", smoothnet_model=args.ai_model,
                smoothnet_centre=not args.ai_no_centre, smoothnet_fps=args.ai_fps, smooth_s=args.smooth, despike=not args.no_despike, adapt=not args.no_adapt, footlock=not args.no_footlock,
                left_foot=args.left_foot, right_foot=args.right_foot, fingers=not args.no_fingers, finger_motion=args.finger_motion,
                vel_thr=args.contact_speed, max_fix=args.max_fix)
