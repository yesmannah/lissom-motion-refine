"""Finger repair.

Body capture from video usually has no finger tracking. The fingers then
arrive frozen: either flat in the rest pose or stuck in whatever placeholder
value the exporter wrote. A hand whose fingers never move over the whole clip
is treated as uncaptured and put into a relaxed, slightly curled pose built
from the rest pose. On top of that pose the fingers get a small procedural
motion, so the hand does not look like a prop: a slow drift of the curl, and
a slight opening while the hand travels fast.
"""
import numpy as np
from . import xform as X
from . import smooth as S
from .feet import _side

FINGERS = ("thumb", "index", "middle", "ring", "pinky", "little")
# Curl in degrees for the first, second and third joint of each finger.
RELAXED = dict(index=(20, 30, 15), middle=(25, 35, 20), ring=(30, 40, 20),
               pinky=(35, 40, 20), little=(35, 40, 20), thumb=(10, 10, 15))


def _finger_of(name):
    low = name.split(":")[-1].lower()
    if "metacarpal" in low:
        return None
    return next((f for f in FINGERS if f in low), None)


def find_hands(names, parents):
    """{side: {finger: [joint indices from knuckle to tip]}}, plus the wrist under "wrist"."""
    kind = [_finger_of(n) for n in names]
    hands = {}
    for j, f in enumerate(kind):
        p = parents[j]
        if f is None or p < 0 or kind[p] == f:
            continue  # not a finger, or not the first joint of its chain
        side = _side(names[j])
        if side is None:
            continue
        chain = [j]
        while True:
            nxt = [c for c, q in enumerate(parents) if q == chain[-1] and kind[c] == f]
            if not nxt:
                break
            chain.append(nxt[0])
        hand = hands.setdefault(side, {})
        hand[f] = chain
        hand["wrist"] = p
    return {s: h for s, h in hands.items() if len(h) >= 4}  # wrist + at least three fingers


def _palm_normal(P, hand, side):
    """Unit vector pointing out of the palm, from rest joint positions.

    Uses only the hand's own shape, so it does not depend on which way the
    character faces: for a right hand, (wrist to middle) x (index to pinky)
    points out of the palm, and for a left hand the opposite.
    """
    first = lambda f: P[hand[f][0]]
    outer = "pinky" if "pinky" in hand else "little" if "little" in hand else "ring"
    inner = "index" if "index" in hand else "middle"
    centre = "middle" if "middle" in hand else inner
    along = first(centre) - P[hand["wrist"]]
    across = first(outer) - first(inner)
    n = np.cross(along, across) if side == "R" else np.cross(across, along)
    return X.normalize(n)


def _drift(F, fps, rng, n=4):
    """Slow smooth wander, roughly within -1..1: a few sines with periods of 2 to 7 seconds."""
    t = np.arange(F) / fps
    out = np.zeros(F)
    for _ in range(n):
        out += np.sin(2 * np.pi * t / rng.uniform(2.0, 7.0) + rng.uniform(0, 2 * np.pi))
    return out / np.sqrt(n)


def curl_factors(hand, side, F, fps, speed=None, amount=1.0, seed=0):
    """{finger: (F,) multiplier of the relaxed curl}.

    speed is the hand's travel speed scaled to 0..1; a fast hand opens a little.
    """
    rng = np.random.default_rng(seed + (0 if side == "L" else 1))
    whole = _drift(F, fps, rng)  # shared by the hand, so the fingers move together
    out = {}
    for finger in sorted(f for f in hand if f != "wrist"):
        k = 0.12 * whole + 0.08 * _drift(F, fps, rng)
        if speed is not None:
            k = k - 0.25 * speed
        out[finger] = 1.0 + amount * k
    return out


def relaxed_rotations(rest, parents, hand, side, curl=None):
    """{joint: local rotation matrix, or one per frame when curl is given} for a relaxed hand."""
    P = rest[:, :3, 3]
    Rr = rest[:, :3, :3]
    palm = _palm_normal(P, hand, side)
    out = {}
    for finger, chain in hand.items():
        if finger == "wrist":
            continue
        for k, j in enumerate(chain[:3]):
            kids = [c for c, q in enumerate(parents) if q == j]
            d = X.normalize(P[kids[0]] - P[j]) if kids else X.normalize(P[j] - P[parents[j]])
            toward = palm
            if finger == "thumb" and k > 0 and "index" in hand:
                # The thumb's outer joints fold across the palm, toward the index finger.
                toward = X.normalize(palm + X.normalize(P[hand["index"][0]] - P[j]))
            axis = np.cross(d, toward)
            if np.linalg.norm(axis) < 1e-6:
                continue
            angle = np.radians(RELAXED[finger][k]) * (curl[finger] if curl else 1.0)
            axis = np.broadcast_to(X.normalize(axis), np.shape(angle) + (3,))
            delta = X.axis_angle(axis, angle)
            p = parents[j]
            rest_local = Rr[p].T @ Rr[j]
            out[j] = rest_local @ (Rr[j].T @ delta @ Rr[j])
    return out


def _hand_speed(P, hand, fps):
    """Travel speed of the hand per frame, 0..1, from world joint positions (F, J, 3)."""
    w = P[:, hand["wrist"]]
    v = np.linalg.norm(np.gradient(w, axis=0), axis=1) * fps
    v = S.gaussian(v[:, None], 0.15 * fps)[:, 0]
    size = np.linalg.norm(P[0, next(c for f, c in hand.items() if f != "wrist")[0]] - w[0])
    top = max(np.percentile(v, 95), 8.0 * size)  # a still performer must not be scaled up to "fast"
    return np.clip(v / top, 0.0, 1.0)


def repair(L, rest, names, parents, log=print, motion=1.0, fps=30.0, obj=None):
    """Relax the hands whose fingers never move. Returns new locals and the sides changed.

    motion scales the procedural finger movement; 0 leaves the hand static.
    """
    hands = find_hands(names, parents)
    fixed, mirrored = [], []
    L = L.copy()
    G = X.fk(L, parents) if hands else None
    F = L.shape[0]
    P = X.world_points(X.fk(L, parents), obj) if (motion > 0 and obj is not None and hands) else None
    for side, hand in hands.items():
        joints = [j for f, chain in hand.items() if f != "wrist" for j in chain]
        moving = np.abs(L[:, joints, :3, :3] - L[:1, joints, :3, :3]).max()
        if moving > 1e-3:
            continue
        if min(np.linalg.det(m[:, joints + [hand["wrist"]], :3, :3]).min() for m in (L, G)) <= 0:
            # Mirrored by a negative scale the bones do not have at rest: a pose made from the rest shape would
            # throw the fingers across the scene.
            mirrored.append(side)
            log(f"fingers: {side} hand is mirrored by a negative scale, left as captured")
            continue
        curl = None
        if motion > 0 and F > 1:
            speed = _hand_speed(P, hand, fps) if P is not None else None
            curl = curl_factors(hand, side, F, fps, speed, motion)
        for j, R in relaxed_rotations(rest, parents, hand, side, curl).items():
            scale = np.linalg.norm(L[:, j, :3, :3], axis=-2)
            L[:, j, :3, :3] = (R if R.ndim == 3 else R[None]) * scale[:, None, :]
        fixed.append(side)
        log(f"fingers: {side} hand has no finger motion, set to a relaxed pose ({len(joints)} joints)"
            + (f", with subtle procedural motion x{motion:g}" if curl else ""))
    for side in hands:
        if side not in fixed and side not in mirrored:
            log(f"fingers: {side} hand is animated, left as captured")
    return L, fixed
