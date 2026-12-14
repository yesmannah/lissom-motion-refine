"""Foot contact detection and foot locking.

World space is Z-up (Blender). For each foot two points can touch the ground:
the ankle joint (A) and the toe joint (T). While a foot is in contact one of
them is the pivot and is held still; the ankle target follows from it and the
leg is re-posed with two-bone IK.
"""
import re
import numpy as np
from . import xform as X
from .smooth import gaussian

UP = 2
_HELPER_TOKENS = {"ik", "twist", "roll", "pole", "target", "ctrl", "helper", "vb", "virtual"}


def _tokens(name):
    return [t.lower() for t in re.split(r"[^A-Za-z0-9]+", name.split(":")[-1]) if t]


def _side(name):
    n = name.split(":")[-1]
    low = n.lower()
    if "left" in low:
        return "L"
    if "right" in low:
        return "R"
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", n) if t]
    for t in toks:
        if t.lower() == "l":
            return "L"
        if t.lower() == "r":
            return "R"
    for t in toks:
        if re.match(r"^[Ll](?=[A-Z])", t) or re.search(r"(?<=[a-z])L$", t):
            return "L"
        if re.match(r"^[Rr](?=[A-Z])", t) or re.search(r"(?<=[a-z])R$", t):
            return "R"
    return None


def _is_foot(name):
    low = name.split(":")[-1].lower()
    if "toe" in low or "ball" in low:
        return False
    if _HELPER_TOKENS & set(_tokens(name)) or low.startswith("ik"):
        return False
    return "foot" in low or "ankle" in low


def find_legs(names, parents, left_foot=None, right_foot=None):
    """Return {side: {thigh, calf, foot, toe}} as joint indices (toe may be None)."""
    depth = [0] * len(names)
    for j, p in enumerate(parents):
        depth[j] = 0 if p < 0 else depth[p] + 1
    legs = {}
    for side, override in (("L", left_foot), ("R", right_foot)):
        if override:
            if override not in names:
                raise ValueError(f"foot bone '{override}' not found in skeleton")
            foot = names.index(override)
        else:
            cands = [j for j, n in enumerate(names)
                     if _is_foot(n) and _side(n) == side and parents[j] >= 0 and parents[parents[j]] >= 0]
            # SMPL-style rigs name the ankle joint "ankle" and the toe joint
            # "foot": when two candidates are chained, the upper one is the foot.
            cands = [j for j in cands if parents[j] not in cands]
            if not cands:
                continue
            foot = max(cands, key=lambda j: depth[j])
        if parents[foot] < 0 or parents[parents[foot]] < 0:
            raise ValueError(f"foot bone '{names[foot]}' needs a calf and thigh above it")
        kids = [j for j, p in enumerate(parents) if p == foot]
        named = [j for j in kids if "toe" in names[j].lower() or "ball" in names[j].lower()
                 or "foot" in names[j].lower()]
        toe = (named or kids or [None])[0]
        calf = int(parents[foot])
        legs[side] = dict(thigh=int(parents[calf]), calf=calf, foot=foot, toe=toe)
    return legs


def _runs(mask):
    """[(start, end_exclusive)] for every run of True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _clean(mask, fill, drop):
    """Close gaps of up to `fill` frames, then drop runs shorter than `drop`."""
    m = mask.copy()
    for s, e in _runs(~m):
        if s > 0 and e < len(m) and e - s <= fill:
            m[s:e] = True
    for s, e in _runs(m):
        if e - s < drop:
            m[s:e] = False
    return m


def leg_length(P, legs):
    lens = [np.linalg.norm(P[:, l["calf"]] - P[:, l["thigh"]], axis=-1)
            + np.linalg.norm(P[:, l["foot"]] - P[:, l["calf"]], axis=-1) for l in legs.values()]
    return float(np.mean(lens))


def detect(P, legs, fps, cfg):
    """Find contacts from world joint positions P (F, J, 3).

    Returns ground heights for ankle and toe plus, per side, the contact mask
    and whether the toe (True) or the ankle (False) is the pivot.
    """
    S = leg_length(P, legs)
    A = {s: P[:, l["foot"]] for s, l in legs.items()}
    T = {s: (P[:, l["toe"]] if l["toe"] is not None else None) for s, l in legs.items()}
    fill = max(1, round(cfg["fill_s"] * fps))
    drop = max(2, round(cfg["min_contact_s"] * fps))
    speed_of = lambda p: np.linalg.norm(np.gradient(p, axis=0), axis=-1) * fps

    def ground_level(points, hthr):
        """Typical height of a joint while it rests on the floor.

        Captured feet float and sink by a few centimetres, so the lowest
        heights sit below the real floor. Take the median height of the frames
        that are both slow and near the bottom instead.
        """
        z = np.concatenate([p[:, UP] for p in points])
        v = np.concatenate([speed_of(p) for p in points])
        low = np.percentile(z, cfg["ground_pct"])
        resting = (v < cfg["vel_thr"] * S) & (z - low < hthr * S)
        return float(np.median(z[resting])) if resting.sum() >= 5 else float(low)

    gA = ground_level(list(A.values()), cfg["ankle_h"])
    toes = [t for t in T.values() if t is not None]
    gT = ground_level(toes, cfg["toe_h"]) if toes else gA

    def touching(p, ground, hthr):
        return _clean((p[:, UP] - ground < hthr * S) & (speed_of(p) < cfg["vel_thr"] * S), fill, drop)

    out = dict(scale=S, ground_ankle=gA, ground_toe=gT, sides={})
    for s in legs:
        cA = touching(A[s], gA, cfg["ankle_h"])
        cT = touching(T[s], gT, cfg["toe_h"]) if T[s] is not None else np.zeros_like(cA)
        out["sides"][s] = dict(contact=cA | cT, toe_pivot=~cA & cT)
    return out


def _lock_segment(A, T, toe_pivot, s, e, gA, gT, level=1.0):
    """Ankle offsets that keep the pivot fixed over frames [s, e).

    When the pivot changes (heel lifts while the toe stays down, or the
    reverse) the new pivot is locked where it already was, so the offset stays
    continuous. The whole segment is then shifted so the correction is centred
    on the source motion and the pivots rest on the ground.
    """
    d = np.zeros((e - s, 3))
    k = toe_pivot[s]
    P = T if k else A
    lock = P[s].copy()
    zerr = []
    for f in range(s, e):
        if toe_pivot[f] != k:
            k = toe_pivot[f]
            P = T if k else A
            lock = P[f - 1] + d[f - 1 - s]
        d[f - s] = lock - P[f]
        zerr.append((gT if k else gA) - lock[UP])
    shift = -d.mean(0)
    # level 1 rests the pivot on the floor; level 0 trusts the height the capture gave it
    shift[UP] = level * np.mean(zerr) + (1.0 - level) * shift[UP]
    return d + shift


def ankle_offsets(A, T, contact, toe_pivot, gA, gT, fps, S, cfg):
    """World-space offset to add to the ankle on every frame, and the final contact mask."""
    F = len(A)
    T_ = A if T is None else T
    contact = contact.copy()
    d = np.zeros((F, 3))
    gap = max(2, round(cfg["fill_s"] * fps))
    drop = max(2, round(cfg["min_contact_s"] * fps))
    todo = _runs(contact)
    while todo:
        s, e = todo.pop()
        seg = _lock_segment(A, T_, toe_pivot, s, e, gA, gT, cfg.get("level", 1.0))
        horiz = np.linalg.norm(np.delete(seg, UP, axis=1), axis=1).max()
        if horiz > cfg["max_fix"] * S and e - s > 2 * drop + gap:
            # The source travels too far to be pinned in one place: the foot really slides or
            # turns here. Pinning it and re-planting later would make it leap, so it keeps the
            # slow part of its own path and only the shaking is taken out.
            hz = [i for i in range(3) if i != UP]
            seg[:, hz] -= gaussian(seg[:, hz], 0.3 * fps)
        d[s:e] = seg
    for s, e in _runs(~contact):
        d0 = d[s - 1] if s > 0 else None
        d1 = d[e] if e < F else None
        if d0 is None and d1 is None:
            continue
        if d0 is None or d1 is None:
            d[s:e] = d1 if d0 is None else d0
            continue
        u = (np.arange(e - s) + 1.0) / (e - s + 1.0)
        d[s:e] = d0 + (d1 - d0) * (3 * u * u - 2 * u ** 3)[:, None]
    # Keep the swinging foot above the ground. The lift fades out towards each contact: a planted
    # foot is placed by its pivot alone, and a lift that ends abruptly on the frame of touchdown
    # is a jump of centimetres that a nearly straight leg turns into a snapping knee.
    sink = np.maximum(gA - (A[:, UP] + d[:, UP]), gT - (T_[:, UP] + d[:, UP]))
    lift = np.where(contact, 0.0, np.maximum(sink, 0.0)) * cfg.get("level", 1.0)
    fade = max(2, round(0.15 * fps))
    near = np.full(F, float(F))
    idx = np.flatnonzero(contact)
    if len(idx):
        pos = np.searchsorted(idx, np.arange(F))
        before = np.where(pos > 0, np.arange(F) - idx[np.maximum(pos - 1, 0)], F)
        after = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)] - np.arange(F), F)
        near = np.minimum(before, after).astype(float)
    u = np.clip((near - 1.0) / fade, 0.0, 1.0)
    d[:, UP] += gaussian((lift * u * u * (3 - 2 * u))[:, None], 1.0)[:, 0] * (~contact)
    return d, contact


def knee_room(P, leg, degrees):
    """How far the ankle may move towards or away from the hip, per frame, before the knee angle
    changes by more than `degrees`. A nearly straight leg has almost no room: millimetres of
    reach there are tens of degrees at the knee."""
    a, b, c = (P[:, leg[k]] for k in ("thigh", "calf", "foot"))
    l1, l2 = np.linalg.norm(b - a, axis=-1), np.linalg.norm(c - b, axis=-1)
    knee = np.arccos(np.clip(np.sum((a - b) * (c - b), -1) / np.maximum(l1 * l2, 1e-12), -1, 1))
    reach = lambda t: np.sqrt(np.maximum(l1 ** 2 + l2 ** 2 - 2 * l1 * l2 * np.cos(t), 0.0))
    return reach(knee) - reach(np.maximum(knee - np.radians(degrees), 0.0))


def _hinge_axis(G, leg):
    """Knee bend axis in the thigh's local frame, averaged over the clip."""
    a, b, c = (G[:, leg[k], :3, 3] for k in ("thigh", "calf", "foot"))
    axis = np.cross(c - a, b - a)
    _, R, _ = X.decompose(G[:, leg["thigh"]])
    mean = np.einsum("fji,fj->fi", R, axis).sum(0)
    n = np.linalg.norm(mean)
    return mean / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def two_bone_ik(G, leg, target, hinge_local):
    """Re-pose thigh and calf in place so the ankle reaches `target` (armature space).

    The knee keeps bending in the plane it was already in, and the foot keeps
    its orientation.
    """
    th, ca, ft = leg["thigh"], leg["calf"], leg["foot"]
    a, b, c = G[:, th, :3, 3].copy(), G[:, ca, :3, 3].copy(), G[:, ft, :3, 3].copy()
    l1 = np.linalg.norm(b - a, axis=-1)
    l2 = np.linalg.norm(c - b, axis=-1)
    reach = np.clip(np.linalg.norm(target - a, axis=-1), np.abs(l1 - l2) * 1.01 + 1e-9, (l1 + l2) * 0.999)

    axis = np.cross(c - a, b - a)
    n = np.linalg.norm(axis, axis=-1)
    _, Rth, _ = X.decompose(G[:, th])
    fallback = X.normalize(Rth @ hinge_local)
    axis = np.where((n > 1e-4 * l1 * l2)[:, None], axis / np.maximum(n, 1e-12)[:, None], fallback)

    knee0 = np.arccos(np.clip(np.sum(X.normalize(a - b) * X.normalize(c - b), -1), -1, 1))
    knee1 = np.arccos(np.clip((l1 ** 2 + l2 ** 2 - reach ** 2) / (2 * l1 * l2), -1, 1))
    D1 = X.axis_angle(axis, knee1 - knee0)
    c1 = b + np.einsum("fij,fj->fi", D1, c - b)
    D2 = X.shortest_arc(c1 - a, target - a)

    G[:, th, :3, :3] = D2 @ G[:, th, :3, :3]
    G[:, ca, :3, :3] = D2 @ D1 @ G[:, ca, :3, :3]
    G[:, ca, :3, 3] = a + np.einsum("fij,fj->fi", D2, b - a)
    G[:, ft, :3, 3] = a + np.einsum("fij,fj->fi", D2, c1 - a)


def _common_ancestor(parents, i, j):
    seen = set()
    while i >= 0:
        seen.add(i)
        i = parents[i]
    while j >= 0 and j not in seen:
        j = parents[j]
    return j


def foot_lock(L, parents, obj, fps, legs, cfg):
    """Pin feet during contact. Returns new local matrices and the detection info."""
    G = X.fk(L, parents)
    G0 = G  # the pose as it came in, before the pelvis is moved
    P = X.world_points(G, obj)
    info = detect(P, legs, fps, cfg)
    S, gA, gT = info["scale"], info["ground_ankle"], info["ground_toe"]
    inv_obj = np.linalg.inv(obj)

    targets, moves, weights = {}, [], []
    for side, leg in legs.items():
        sd = info["sides"][side]
        A = P[:, leg["foot"]]
        T = P[:, leg["toe"]] if leg["toe"] is not None else None
        d, sd["contact"] = ankle_offsets(A, T, sd["contact"], sd["toe_pivot"], gA, gT, fps, S, cfg)
        sd["toe_pivot"] = sd["toe_pivot"] & sd["contact"]
        tw = A + d
        targets[side] = np.einsum("fij,fj->fi", inv_obj[:, :3, :3], tw) + inv_obj[:, :3, 3]
        moves.append(d)
        weights.append(np.where(sd["contact"], 1.0, 0.15))

    # What both feet have to move by is not a fault of the legs: the capture has the whole body
    # floating, sinking or drifting. The body takes that part, so the legs keep the pose they had
    # and only the difference between the feet is left for them to absorb.
    w = np.stack(weights, axis=1)[..., None]
    body = (np.stack(moves, axis=1) * w).sum(1) / w.sum(1)
    # Captures from video often have one foot standing centimetres higher than the other. Both can
    # only be put on one floor by bending a knee that was straight or straightening a bent one, and
    # that shows far more than a foot that hovers. So each knee may give only a few degrees
    # (knee_room). The body comes down no further than the planted legs can take without the foot
    # going through the floor; a foot that then cannot reach the floor stays above it.
    room = {side: knee_room(P, leg, cfg.get("max_knee_deg", 5.0)) for side, leg in legs.items()}
    lowest = np.full(len(P), -np.inf)
    for (side, leg), d in zip(legs.items(), moves):
        lowest = np.maximum(lowest, np.where(info["sides"][side]["contact"], d[:, UP] - room[side], -np.inf))
    body[:, UP] = np.maximum(body[:, UP], lowest)
    body = gaussian(body, cfg.get("body_sigma_s", 0.15) * fps)
    body = np.einsum("fij,fj->fi", inv_obj[:, :3, :3], body)
    to_arm = 1.0 / max(float(abs(np.linalg.det(obj[0, :3, :3])) ** (1 / 3)), 1e-12)

    # If a target is out of reach, move the pelvis toward it rather than stretch the leg.
    thighs = [l["thigh"] for l in legs.values()]
    pelvis = thighs[0] if len(thighs) == 1 else _common_ancestor(parents, thighs[0], thighs[1])
    pelvis = parents[pelvis] if pelvis in thighs and parents[pelvis] >= 0 else pelvis
    # Smoothed passes first so the pelvis does not pop; the last pass is exact
    # so that what little is left cannot make a planted foot slip.
    shift = body.copy()
    for it in range(4):
        need = np.zeros_like(shift)
        for side, leg in legs.items():
            a, b, c = (G[:, leg[k], :3, 3] for k in ("thigh", "calf", "foot"))
            maxlen = np.maximum((np.linalg.norm(b - a, axis=-1) + np.linalg.norm(c - b, axis=-1)) * 0.995,
                                np.linalg.norm(c - a, axis=-1))  # a leg the capture has straighter stays so
            v = targets[side] - (a + shift)
            dist = np.linalg.norm(v, axis=-1)
            need += (np.maximum(dist - maxlen, 0.0) / np.maximum(dist, 1e-9))[:, None] * v
        shift += 1.3 * gaussian(need, cfg["pelvis_sigma_s"] * fps) if it < 3 else need
    # Pulling the pelvis towards a foot that is out of reach bends the other knee, so that too is
    # limited to the room the knees have.
    pull = shift - body
    limit = np.min(np.stack(list(room.values()), axis=1), axis=1) * to_arm
    pull *= np.minimum(1.0, limit / np.maximum(np.linalg.norm(pull, axis=-1), 1e-12))[:, None]
    shift = body + gaussian(pull, cfg["pelvis_sigma_s"] * fps)
    if pelvis >= 0 and np.abs(shift).max() > 0:
        Gp = G[:, pelvis].copy()
        Gp[:, :3, 3] += shift
        p = parents[pelvis]
        L = L.copy()
        L[:, pelvis] = Gp if p < 0 else np.linalg.inv(G[:, p]) @ Gp
        G = X.fk(L, parents)
    info["pelvis_shift_max"] = float(np.linalg.norm(shift, axis=-1).max())
    info["body_shift_max"] = float(np.linalg.norm(body, axis=-1).max())

    L = L.copy()
    for side, leg in legs.items():
        hinge = _hinge_axis(G, leg)
        G2 = G.copy()
        # The last word: wherever the target ended up, the ankle goes no nearer to the hip and no
        # further from it than the knee has room for. The foot gives way along the leg instead.
        a0, c0 = G0[:, leg["thigh"], :3, 3], G0[:, leg["foot"], :3, 3]
        a = G[:, leg["thigh"], :3, 3]
        v = targets[side] - a
        dist = np.linalg.norm(v, axis=-1)
        was = np.linalg.norm(c0 - a0, axis=-1)
        give = gaussian((np.clip(dist, was - room[side] * to_arm, was + room[side] * to_arm) / np.maximum(dist, 1e-12))[:, None], 1.0)
        targets[side] = a + v * np.where(np.abs(give - 1.0) < 1e-9, 1.0, give)
        two_bone_ik(G2, leg, targets[side], hinge)
        th, ca, ft = leg["thigh"], leg["calf"], leg["foot"]
        # where the ankle is already on its target the leg keeps the pose it had, exactly
        same = np.linalg.norm(targets[side] - G[:, ft, :3, 3], axis=-1) < 1e-7 * S
        G2[same] = G[same]
        p = parents[th]
        L[:, th] = G2[:, th] if p < 0 else np.linalg.inv(G[:, p]) @ G2[:, th]
        L[:, ca] = np.linalg.inv(G2[:, th]) @ G2[:, ca]
        L[:, ft] = np.linalg.inv(G2[:, ca]) @ G2[:, ft]
    return L, info
