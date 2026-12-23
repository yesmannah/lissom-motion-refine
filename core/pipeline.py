"""The refinement pipeline. Pure numpy; knows nothing about Blender or FBX.

Input `data`:
    names    [J]            joint names, parents before children
    parents  [J]            parent index, -1 for a root
    rest     [J, 4, 4]      rest matrices in armature space
    pose     [F, J, 4, 4]   posed matrices in armature space
    seen     [F, J]         optional: how well the camera saw what sets each joint's rotation, 0..1 (NaN = not known)
    obj      [F, 4, 4]      armature object -> world (Z-up)
    fps      float
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from . import xform as X
from . import smooth as S
from . import feet as Ft
from . import hands as Hn
from . import smoothnet as SN
from . import prior as Pr
from . import sim as Sim
from . import guard as Gd

DEFAULTS = dict(
    fingers=True,          # relax hands whose fingers were never captured
    finger_motion=1.0,     # strength of the procedural motion on those hands (0 = static)
    despike=True,          # remove pops: joints that leap away for a moment and back
    pop_s=0.4,             # longest such leap in seconds
    seen_low=0.5,          # `seen` at or below this: the frame follows its neighbours, not the capture
    seen_high=0.85,        # `seen` from here on: the capture is taken as it is
    unseen_s=1.0,          # stretches unseen for longer keep the capture's own guess
    unseen_reach_s=0.17,   # how strongly unseen frames are drawn to the movement around them, as a time
    unseen_spread_s=0.1,   # how far a wrong guess is taken to reach into the frames before and after
    unseen_odd_deg=30.0,   # a guess this far from the movement around it counts half
    smooth_s=0.25,         # smoothing window in seconds (0 = off)
    smoother="classic",    # "classic" (Savitzky-Golay) or "smoothnet" (learned filter)
    smoothnet_model="h36m",  # which SmoothNet weights: h36m or pw3d, or a path to an .npz
    smoothnet_fps=90.0,      # resample to this rate for the network (0 = use the clip as is)
    smoothnet_centre=True,   # remove each window's mean before the network
    motion_prior=False,    # pull the motion towards what the HuMoR prior finds plausible
    prior_opts=None,       # overrides for prior.DEFAULTS
    physics=False,         # let a simulated body follow the motion (MuJoCo)
    physics_opts=None,     # overrides for sim.DEFAULTS
    footlock=True,         # pin feet while they touch the ground
    guard=True,            # never leave a sudden jump that the input did not have
    max_turn_deg=15.0,     # how far the simulation may turn any joint away from the pose it was given
    max_knee_deg=5.0,      # how far the foot lock may change a knee angle
    adapt=True,            # scale the corrections to how noisy the capture is (a clean one is left alone)
    level=1.0,             # 0..1, set by `adapt`: how much of the foot height correction to apply
    left_foot=None,        # bone name overrides for auto-detection
    right_foot=None,
    # contact detection, lengths relative to leg length
    ground_pct=3.0,        # percentile of joint height used as a first guess of the floor
    ankle_h=0.06,          # max ankle height above ground for contact
    toe_h=0.06,            # max toe height above ground for contact
    vel_thr=0.5,           # max speed for contact, leg lengths per second
    fill_s=0.07,           # close contact gaps shorter than this
    min_contact_s=0.10,    # ignore contacts shorter than this
    max_fix=0.08,          # largest horizontal correction before re-planting
    pelvis_sigma_s=0.08,   # smoothing of the pelvis reach correction
)


def to_basis(L, rest, parents):
    """Local matrices -> per-bone channels relative to the rest pose."""
    rest_local = np.empty_like(rest)
    for j, p in enumerate(parents):
        rest_local[j] = rest[j] if p < 0 else np.linalg.inv(rest[p]) @ rest[j]
    t, R, s = X.decompose(np.linalg.inv(rest_local)[None] @ L)
    return t, X.continuous(X.mat_to_quat(R)), s


def travelling(L0, names, parents, obj, cfg):
    """The joints that are allowed to change position relative to their parent: the ones that carry the body
    through space (roots, the pelvis and what lies between), not the bones of the body itself."""
    J = L0.shape[1]
    free = np.array([p < 0 for p in parents])
    t = L0[:, :, :3, 3]
    P = X.world_points(X.fk(L0, parents), obj)
    scale = float(abs(np.linalg.det(obj[0, :3, :3])) ** (1 / 3)) or 1.0
    H = float(np.median(np.ptp(P[:, :, 2], axis=1))) or 1.0
    free |= np.linalg.norm(np.ptp(t, axis=0), axis=-1) * scale > 0.05 * H  # a joint the capture itself moves about
    try:
        legs = Ft.find_legs(names, parents, cfg["left_foot"], cfg["right_foot"])
    except ValueError:
        legs = {}
    thighs = [l["thigh"] for l in legs.values()]
    if thighs:
        j = thighs[0] if len(thighs) == 1 else Ft._common_ancestor(parents, thighs[0], thighs[1])
        j = parents[j] if j in thighs and parents[j] >= 0 else j
        while j >= 0:
            free[j] = True
            j = parents[j]
    return free


def limit_turn(L, ref, degrees, fps):
    """Keep every joint within `degrees` of the rotation it has in `ref` (local rotations, same frame).

    A stage that re-poses the body (the simulation) may adjust a pose, not invent another one. Where it
    turned a joint further, the joint is brought back to the limit; the limiting fades in and out over
    neighbouring frames so that it cannot itself cause a jump.
    """
    t, R, s = X.decompose(L)
    _, R0, _ = X.decompose(ref)
    rel = np.swapaxes(R0, -1, -2) @ R
    angle = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))
    keep = np.minimum(1.0, np.radians(degrees) / np.maximum(angle, 1e-9))
    if keep.min() >= 1.0:
        return L, 0
    F, J = keep.shape
    keep = np.minimum(keep, S.gaussian(keep, 0.05 * fps))
    axis = np.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]], -1)
    axis = X.normalize(axis)
    turned = keep < 1.0
    R = np.where(turned[..., None, None], R0 @ X.axis_angle(axis, angle * keep), R)
    return X.compose(t, R, s), int(turned.any(1).sum())


def knee_change(P0, P1, legs):
    """Largest change of a knee angle between two sets of joint positions, in degrees."""
    worst = 0.0
    for leg in legs.values():
        def inner(P):
            a, b, c = (P[:, leg[k]] for k in ("thigh", "calf", "foot"))
            u, v = X.normalize(a - b), X.normalize(c - b)
            return np.degrees(np.arccos(np.clip(np.sum(u * v, -1), -1, 1)))
        worst = max(worst, float(np.abs(inner(P1) - inner(P0)).max()))
    return worst


def keep_bones(L, L0, free):
    """Give every bone back exactly the offset from its parent, and the scale, that the input has on that frame.

    Only rotations of the body may change. Without this a smoothed or simulated offset would make a
    limb longer or shorter than captured, and the skin stretches with it.
    """
    t, R, _ = X.decompose(L)
    t0, _, s0 = X.decompose(L0)
    t = np.where(free[None, :, None], t, t0)
    return X.compose(t, R, s0)


NOISE_CLEAN, NOISE_ROUGH = 1.5e-4, 5.0e-4  # capture noise as a share of body height: optical mocap / video mocap


def capture_noise(P, fps):
    """How much the joints shake while they are nearly still, as a share of body height.

    Taken from fourth differences of slow joints: real movement is smooth enough to vanish
    there, sensor noise is not. Optical mocap gives about 0.0001 (a fraction of a millimetre),
    motion estimated from video about 0.001. None if the clip is too short to tell.
    """
    if len(P) < 12:
        return None
    P = P[:, np.ptp(P, axis=0).max(1) > 1e-9]
    if not P.shape[1]:
        return None
    H = float(np.median(np.ptp(P[:, :, 2], axis=1))) or 1.0
    d4 = np.linalg.norm(np.diff(P, 4, axis=0), axis=-1)
    speed = (np.linalg.norm(np.gradient(P, axis=0), axis=-1) * fps)[2:-2]
    slow = speed < 0.1 * H
    if slow.sum() < 200:
        slow = speed <= np.percentile(speed, 20)
    return float(np.median(d4[slow]) / np.sqrt(70) / 1.5 / H)


def in_parent(Rw, G, parents):
    """Local rotations that turn the bones of pose G to the world rotations Rw.

    Goes by how far each bone turns from G, not by Rw alone: in rigs with mirrored (negatively scaled) or unevenly
    scaled bones the rotation parts of a chain do not multiply up to the pose, and a pose built from them falls apart.
    """
    A = G[..., :3, :3]
    _, R0, _ = X.decompose(G)
    A1 = Rw @ np.swapaxes(R0, -1, -2) @ A
    local = np.empty_like(A)
    for j, p in enumerate(parents):
        if p < 0:
            local[:, j] = A1[:, j]
        elif np.abs(np.linalg.det(A[:, p])).min() > 1e-30:
            local[:, j] = np.linalg.inv(A1[:, p]) @ A1[:, j]
        else:  # a parent scaled to nothing
            local[:, j] = np.swapaxes(Rw[:, p], -1, -2) @ Rw[:, j]
    M = np.zeros(G.shape)
    M[..., :3, :3], M[..., 3, 3] = local, 1.0
    return X.decompose(M)[1]


TREMBLE_CLEAN, TREMBLE_ROUGH = 12.0 / 1700, 24.0 / 1700  # sideways sway of feet at their stillest, as a share of body height


def foot_tremble(P, fps, legs):
    """How far a foot still travels within 0.2 s at its calmest moments, as a share of body height; None if unknown.

    capture_noise only sees shaking from one frame to the next. Motion from video often wavers more slowly, over a
    third of a second, and looks smooth to it. But every foot that carries a body comes to rest now and then, even in
    a fast dance (under 8 mm in all captures tried), and in a wavering capture none ever does (28 mm and more).
    """
    if not legs or len(P) < 12:
        return None
    H = float(np.median(np.ptp(P[:, :, 2], axis=1))) or 1.0
    half = max(1, int(round(0.1 * fps)))
    calmest = []
    for part in ("foot", "toe"):
        joints = [leg[part] for leg in legs.values() if leg[part] is not None]
        if not joints:
            continue
        A = P[:, joints]
        height = S.gaussian(A[..., 2], 0.1 * fps)
        low = (height < np.percentile(height, 5) + 0.05 * H)[half:-half]
        if low.sum() < max(20, fps):
            continue
        travel = np.linalg.norm(np.ptp(sliding_window_view(A[..., :2], 2 * half + 1, axis=0), axis=-1), axis=-1)
        calmest.append(np.percentile(travel[low], 10))
    return float(min(calmest) / H) if calmest else None


def repair_pops(G0, parents, free, fps, longest_s):
    """Take out short leaps of a joint (tracking errors). Returns the pose and how many leaps there were.

    Done before anything is measured, and however clean the rest is: one wrong frame in a good capture is still wrong.
    """
    t, R, s = X.decompose(X.to_local(G0, parents))
    _, Rw, _ = X.decompose(G0)
    q = X.continuous(X.mat_to_quat(Rw))
    longest = max(1, int(round(longest_s * fps)))
    turn = lambda a, b: np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[a] * q[b], -1)), 0, 1)))
    step = np.zeros(q.shape[:2])
    step[1:] = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], -1)), 0, 1)))
    turned = S.find_pops(step, turn, longest, 360.0 / fps if fps > 45 else 12.0)
    out = q.copy()
    for j, a, b in turned:
        fill = S.bridge(q[:, j], a, b)
        out[a:b, j] = fill / np.maximum(np.linalg.norm(fill, axis=-1, keepdims=True), 1e-12)
    P = G0[:, :, :3, 3]
    H = float(np.median(np.ptp(P, axis=1).max(-1))) or 1.0
    moving = np.flatnonzero(free)
    x = t[:, moving]
    away = lambda a, b: np.linalg.norm(x[a] - x[b], axis=-1)
    move = np.zeros(x.shape[:2])
    move[1:] = np.linalg.norm(np.diff(x, axis=0), axis=-1)
    moved = S.find_pops(move, away, longest, 0.03 * H * min(1.0, 30.0 / fps))
    for c, a, b in moved:
        t[a:b, moving[c]] = S.bridge(x[:, c], a, b)
    if not turned and not moved:
        return G0, 0
    Rg = X.quat_to_mat(out)
    touched = sorted({j for j, _, _ in turned})
    redone = [j for j, p in enumerate(parents) if j in touched or p in touched]
    R[:, redone] = in_parent(Rg, G0, parents)[:, redone]
    # one slip of an arm turns every bone below it: that is one leap, not five
    starts = sorted([a for _, a, _ in turned] + [a for _, a, _ in moved])
    count = 1 + sum(b - a > 1 for a, b in zip(starts, starts[1:]))
    return X.fk(X.compose(t, R, s), parents), count


def fill_unseen(G0, parents, seen, fps, cfg):
    """Lets joints the camera hardly saw follow the movement before and after. Returns the pose and the number of
    (joint, frame) pairs that were corrected."""
    seen = np.asarray(seen, float)
    if seen.shape != G0.shape[:2]:
        return G0, 0
    low, high = cfg["seen_low"], max(cfg["seen_high"], cfg["seen_low"] + 1e-6)
    doubt = np.clip((high - np.where(np.isfinite(seen), seen, high)) / (high - low), 0.0, 1.0)
    longest, margin = cfg["unseen_s"] * fps, max(4, int(round(0.5 * fps)))
    t, R, s = X.decompose(X.to_local(G0, parents))
    _, Rw, _ = X.decompose(G0)
    q = X.continuous(X.mat_to_quat(Rw))
    out, touched, changed = q.copy(), [], 0
    F = len(q)
    for j in range(q.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[0, doubt[:, j] > 0.05, 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > longest or a < 3 or b > F - 3:  # nothing to lean on, or too long to guess
                continue
            lo, hi = max(0, a - margin), min(F, b + margin)
            here = np.zeros(hi - lo)
            here[a - lo:b - lo] = doubt[a:b, j]
            # a capture that smooths over time carries a wrong guess into the seen frames on both sides
            near = np.maximum(here, np.minimum(1.0, S.gaussian(here[:, None], cfg["unseen_spread_s"] * fps)[:, 0] * 1.5)) \
                if cfg["unseen_spread_s"] > 0 else here
            trust = np.maximum((1.0 - near) ** 2, 0.02)
            w, stiff = trust, (cfg["unseen_reach_s"] * fps) ** 4 * 0.02
            for _ in range(4):
                y = S.lean(q[lo:hi, j], w, stiff)
                y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
                # the further a guess is from the movement around it, the less it is believed
                away = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(y * q[lo:hi, j], -1)), 0, 1)))
                w = trust / (1.0 + near * (away / cfg["unseen_odd_deg"]) ** 2)
            mix = S.gaussian(near[:, None], 0.03 * fps)
            y = q[lo:hi, j] + mix * (y - q[lo:hi, j])
            out[lo:hi, j] = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
            q[lo:hi, j] = out[lo:hi, j]  # stretches close to each other build on one another
            touched.append(j)
            changed += int(b - a)
    if not touched:
        return G0, 0
    redone = [j for j, p in enumerate(parents) if j in touched or p in touched]
    R[:, redone] = in_parent(X.quat_to_mat(out), G0, parents)[:, redone]
    return X.fk(X.compose(t, R, s), parents), changed


def metrics(P, fps, legs, info):
    """Quality numbers from world joint positions P (F, J, 3), in scene units."""
    acc = (P[2:] - 2 * P[1:-1] + P[:-2]) * fps * fps
    out = dict(jitter=float(np.linalg.norm(acc, axis=-1).mean()))
    if not info:
        return out
    slide, gerr = [], []
    for side, leg in legs.items():
        sd = info["sides"][side]
        A = P[:, leg["foot"]]
        T = P[:, leg["toe"]] if leg["toe"] is not None else A
        piv = np.where(sd["toe_pivot"][:, None], T, A)
        ground = np.where(sd["toe_pivot"], info["ground_toe"], info["ground_ankle"])
        both = sd["contact"][1:] & sd["contact"][:-1] & (sd["toe_pivot"][1:] == sd["toe_pivot"][:-1])
        step = np.linalg.norm(np.delete(piv[1:] - piv[:-1], Ft.UP, axis=1), axis=1) * fps
        slide.append(step[both])
        gerr.append(np.abs(piv[:, Ft.UP] - ground)[sd["contact"]])
    slide, gerr = np.concatenate(slide), np.concatenate(gerr)
    if len(slide):
        out.update(foot_slide_mean=float(slide.mean()), foot_slide_max=float(slide.max()))
    if len(gerr):
        out.update(ground_error_mean=float(gerr.mean()))
    return out


def run(data, cfg=None, analyze_only=False, log=print, stage=lambda name: None):
    cfg = {**DEFAULTS, **(cfg or {})}
    names = [str(n) for n in data["names"]]
    parents = [int(p) for p in data["parents"]]
    G0, obj, fps = data["pose"], data["obj"], float(data["fps"])
    F, J = G0.shape[:2]
    L0 = X.to_local(G0, parents)
    captured = G0
    pops = 0
    if cfg["despike"] and not analyze_only:
        G0, pops = repair_pops(G0, parents, travelling(L0, names, parents, obj, cfg), fps, cfg["pop_s"])
        if pops:
            L0 = X.to_local(G0, parents)
            log(f"pops: {pops} moments where a joint leapt away and back were bridged")
    unseen = 0
    if data.get("seen") is not None and not analyze_only:
        G0, unseen = fill_unseen(G0, parents, data["seen"], fps, cfg)
        if unseen:
            L0 = X.to_local(G0, parents)
            log(f"unseen: {unseen} joint poses the camera hardly saw now follow the movement around them")
    L = L0

    # A clean capture needs no repair, and every repair costs a little of the real motion: feet that
    # really slide get pinned, fast moves get rounded. So the corrections scale with the noise found.
    noise = capture_noise(X.world_points(G0, obj), fps)
    try:
        tremble = foot_tremble(X.world_points(G0, obj), fps, Ft.find_legs(names, parents, cfg["left_foot"], cfg["right_foot"]))
    except ValueError:
        tremble = None
    strength, full, clean = 1.0, dict(cfg), False
    if cfg["adapt"] and noise is not None:
        strength = float(np.clip((noise - NOISE_CLEAN) / (NOISE_ROUGH - NOISE_CLEAN), 0.0, 1.0))
        if tremble is not None:
            strength = max(strength, float(np.clip((tremble - TREMBLE_CLEAN) / (TREMBLE_ROUGH - TREMBLE_CLEAN), 0.0, 1.0)))
        mix = lambda clean, rough: clean + (rough - clean) * strength
        cfg["smooth_s"] = cfg["smooth_s"] * strength if strength >= 0.15 else 0.0
        cfg["despike"] = cfg["despike"] and strength >= 0.15
        if cfg["smoother"] == "smoothnet" and strength < 0.15:
            cfg["smoother"] = "classic"
        cfg["vel_thr"] = mix(min(0.06, cfg["vel_thr"]), cfg["vel_thr"])  # only a foot that really stands still
        cfg["max_fix"] = mix(min(0.012, cfg["max_fix"]), cfg["max_fix"])  # and only its shaking, not its travel
        cfg["level"] = strength
        # Below this the feet are right to the millimetre already, and re-posing a nearly straight
        # leg to gain that millimetre moves the knee by centimetres. Leave the capture as it is.
        clean = strength < 0.15
    if noise is not None:
        sway = "" if tremble is None else f", feet at rest sway {tremble * 1700:.1f} mm"
        log(f"quality: capture noise {noise * 1700:.2f} mm{sway} (for a 1.7 m body), correction strength {100 * strength:.0f}%"
            + ("" if cfg["adapt"] else " (not adapted)"))

    free = travelling(L0, names, parents, obj, cfg)

    if not analyze_only:
        stage("smooth")
        t, _, s = X.decompose(L0)
        # Rotations are filtered as the orientation each bone has in space, not relative to its
        # parent. Captures often contain frames where neighbouring joints twist in opposite
        # directions and cancel; filtering them one by one would break that and make the limb jump.
        _, R, _ = X.decompose(G0)
        q = X.continuous(X.mat_to_quat(R))
        bone = np.linalg.norm(t, axis=-1)
        unit = float(np.median(bone[bone > 1e-9])) if (bone > 1e-9).any() else 1.0
        if cfg["despike"]:
            q = S.hampel(q.reshape(F, -1), eps=1e-3).reshape(F, J, 4)
            t = S.hampel(t.reshape(F, -1), eps=1e-3 * unit).reshape(F, J, 3)
        Rs = None
        smoother = cfg["smoother"]
        if smoother == "smoothnet":
            try:
                net = SN.load(cfg["smoothnet_model"])
            except FileNotFoundError:
                # The weights are an optional download (models/README.md): fall back rather than stop.
                log("smooth: SmoothNet weights are not installed (see models/README.md), using the classic filter")
                smoother = None
        if smoother == "smoothnet":
            d =SN.rot6d(X.quat_to_mat(q)).reshape(F, -1)
            tt = t.reshape(F, -1).copy()
            live_d, live_t = np.ptp(d, axis=0) > 1e-6, np.ptp(tt, axis=0) > 1e-6 * unit
            # The network was trained on metres; positions are scaled to match, rotations already fit.
            metres = float(np.abs(obj[0, :3, :3]).max()) or 1.0
            py = SN.find_torch_python()
            if py is None:
                log("smooth: no Python with PyTorch found, running SmoothNet on the CPU in numpy (slow); "
                    "set MOCAP_REFINE_PYTHON to a Python that has torch")

            def net_smooth(x, centre):
                if py is None:
                    return SN.smooth_at(x, net, fps, cfg["smoothnet_fps"], centre=centre), "numpy"
                return SN.smooth_external(py, x, cfg["smoothnet_model"], fps, cfg["smoothnet_fps"], centre)

            d[:, live_d], device = net_smooth(d[:, live_d], cfg["smoothnet_centre"])
            if live_t.any():
                tt[:, live_t] = net_smooth(tt[:, live_t] * metres, True)[0] / metres
            Rs, t = SN.from_rot6d(d.reshape(F, J, 6)), tt.reshape(F, J, 3)
            log(f"smooth: SmoothNet ({cfg['smoothnet_model']}), {int(live_d.sum() + live_t.sum())} channels, "
                f"window {net['encoder.0.weight'].shape[1]} frames, on {device}")
        elif cfg["smooth_s"] > 0:
            w = max(5, int(round(cfg["smooth_s"] * fps)) | 1)
            q = S.savgol(q.reshape(F, -1), w).reshape(F, J, 4)
            t = S.savgol(t.reshape(F, -1), w).reshape(F, J, 3)
            log(f"smooth: window {w} frames at {fps:g} fps")
        Rg = X.quat_to_mat(q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)) if Rs is None else Rs
        Rl = in_parent(Rg, G0, parents)
        # A joint that never turns relative to its parent (fingers the capture did not track)
        # must stay exactly still: later stages recognise such joints by that.
        _, R0l, _ = X.decompose(L0)
        still = np.abs(R0l - R0l[:1]).max(axis=(0, 2, 3)) < 1e-6
        Rl[:, still] = R0l[:, still]
        L = keep_bones(X.compose(t, Rl, s), L0, free)

    fixed_hands = []
    stage("fingers")
    if cfg["fingers"] and not analyze_only:
        L, fixed_hands = Hn.repair(L, data["rest"], names, parents, log,
                                     motion=cfg["finger_motion"], fps=fps, obj=obj)

    report_prior = None
    if cfg["motion_prior"] and not analyze_only:
        stage("prior")
        try:
            L = Pr.apply(L, data, parents, log, **(cfg["prior_opts"] or {}))
            report_prior = "humor"
        except RuntimeError as e:
            log(f"prior: skipped, {e}")
            report_prior = f"skipped: {e}"

    report_physics = None
    if cfg["physics"] and not analyze_only:
        stage("physics")
        try:
            # The simulation needs feet that already agree with the floor, otherwise it lifts or
            # drags the whole body to resolve them. Lock them first; they are locked again after.
            pre = Ft.find_legs(names, parents, cfg["left_foot"], cfg["right_foot"]) if cfg["footlock"] else {}
            cfg, clean = full, False  # a simulated motion is no longer a clean capture: its feet need the full lock
            if pre:
                L, _ = Ft.foot_lock(L, parents, obj, fps, pre, cfg)
            before_sim = L
            L, report_physics = Sim.apply(L, data, parents, cfg, log, **(cfg["physics_opts"] or {}))
            L, held = limit_turn(L, before_sim, cfg["max_turn_deg"], fps)
            if held:
                log(f"physics: {held} frames where the simulation turned a joint more than "
                    f"{cfg['max_turn_deg']:g} degrees were held back")
        except RuntimeError as e:
            log(f"physics: skipped, {e}")
            report_physics = f"skipped: {e}"

    stage("footlock")
    if not analyze_only:
        L = keep_bones(L, L0, free)  # whatever the stages above did, the feet are solved on the captured bone lengths
    legs, info = {}, None
    if cfg["footlock"]:
        legs = Ft.find_legs(names, parents, cfg["left_foot"], cfg["right_foot"])
        if not legs:
            log("footlock: no foot bones recognised, skipped (use --left-foot/--right-foot)")
        else:
            for side, leg in legs.items():
                log(f"footlock: {side} = " + " > ".join(
                    names[leg[k]] for k in ("thigh", "calf", "foot", "toe") if leg[k] is not None))
            if analyze_only or clean:
                info = Ft.detect(X.world_points(X.fk(L, parents), obj), legs, fps, cfg)
                if clean and not analyze_only:
                    log("footlock: capture is clean, feet left as they are")
            else:
                L, info = Ft.foot_lock(L, parents, obj, fps, legs, cfg)
            for side in legs:
                c = info["sides"][side]["contact"]
                log(f"footlock: {side} in contact {100 * c.mean():.0f}% of frames, {len(Ft._runs(c))} steps")

    stage("guard")
    guard_fixed = guard_left = 0
    if cfg["guard"] and not analyze_only:
        L, guard_fixed, guard_left = Gd.apply(L, L0, parents, obj, fps, log)
    if not analyze_only:
        L = keep_bones(L, L0, free)

    G = X.fk(L, parents)
    P0, P1 = X.world_points(captured, obj), X.world_points(G, obj)
    report = dict(frames=F, joints=J, fps=fps, smoother=cfg["smoother"], before=metrics(P0, fps, legs, info))
    report["noise_mm"] = None if noise is None else noise * 1700
    report["strength"] = strength
    report["foot_sway_mm"] = None if tremble is None else tremble * 1700
    report["pops_repaired"] = pops
    report["unseen_filled"] = unseen
    if not analyze_only:
        H_ = max(float(np.median(np.ptp(P0[:, :, 2], axis=1))), 1e-9)
        rigid = [(j, p) for j, p in enumerate(parents) if p >= 0 and not free[j]]
        length = lambda P: np.stack([np.linalg.norm(P[:, j] - P[:, p], axis=-1) for j, p in rigid], axis=1)
        report["knee_change_deg"] = knee_change(P0, P1, legs) if legs else None
        report["bone_stretch_mm"] = float(np.abs(length(P1) - length(P0)).max() / H_ * 1700) if rigid else 0.0
        log(f"bones: largest change of a bone length {report['bone_stretch_mm']:.4f} mm (for a 1.7 m body)")
    report["moved_mean_pct"] = float(np.linalg.norm(P1 - P0, axis=-1).mean() / max(np.median(np.ptp(P0[:, :, 2], axis=1)), 1e-9) * 100)
    if not analyze_only:
        report["after"] = metrics(P1, fps, legs, info)
        report["hands_relaxed"] = fixed_hands
        report["motion_prior"] = report_prior
        report["physics"] = report_physics
        report["jumps_smoothed"], report["jumps_left"] = guard_fixed, guard_left
    if info:
        report["leg_length"] = info["scale"]
        report["ground_height"] = dict(ankle=info["ground_ankle"], toe=info["ground_toe"])
        report["legs"] = {s: {k: (names[v] if v is not None else None) for k, v in l.items()} for s, l in legs.items()}
    loc, quat, scale = to_basis(L, data["rest"], parents)
    contact = {s: info["sides"][s]["contact"] for s in legs} if info else {}
    return dict(pose=G, world=P1, world_before=P0, loc=loc, quat=quat, scale=scale, report=report, contact=contact)
