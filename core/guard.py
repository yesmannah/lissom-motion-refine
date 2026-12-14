"""Last stage: the result must not jump where the captured motion did not.

Every earlier stage can, in rare frames, produce a sudden movement that was
not in the input: leg IK snaps a nearly straight knee, a filter separates two
rotations that used to cancel, a simulated limb catches on the floor. This
stage compares the result with the input frame by frame. Where a joint moves
or turns abruptly although the input was calm there, the joints from the hips
down to that joint are handed back to the input's own movement for a short
window, keeping only the slowly changing part of the correction. Repeating
this with wider windows always ends, because a constant correction on top of
the input cannot jump more than the input does.
"""
import numpy as np
from . import xform as X
from .smooth import gaussian


def measures(L, parents, obj):
    """Per frame and joint: second difference of the world position, and world rotation step in degrees."""
    G = X.fk(L, parents)
    P = X.world_points(G, obj)
    acc = np.zeros(P.shape[:2])
    acc[1:-1] = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=-1)
    R = (obj[:, None] @ G)[..., :3, :3]
    R = R / np.maximum(np.linalg.norm(R, axis=-2, keepdims=True), 1e-12)
    step = np.zeros(P.shape[:2])
    step[1:] = np.degrees(np.arccos(np.clip((np.einsum("fjab,fjab->fj", R[1:], R[:-1]) - 1) / 2, -1, 1)))
    return acc, step, P


def envelope(x, r=2):
    """Largest value within r frames, so a sharp move in the input excuses the same move a frame apart."""
    out = x.copy()
    for k in range(1, r + 1):
        out[k:] = np.maximum(out[k:], x[:-k])
        out[:-k] = np.maximum(out[:-k], x[k:])
    return out


def find(L, ref, parents, obj, strict=1.0):
    """Boolean [F, J]: joints that jump in L although the reference is calm there."""
    a1, s1, P = measures(L, parents, obj)
    a0, s0 = ref
    used = [j for j, p in enumerate(parents) if p >= 0]
    H = float(np.median(np.ptp(P[:, used, 2], axis=1))) if used else 1.0
    pos = (a1 > 0.02 * H * strict) & (a1 > 2.5 * envelope(a0) + 0.008 * H * strict)
    rot = (s1 > 15.0 * strict) & (s1 > 2.0 * envelope(s0) + 6.0 * strict)
    return pos | rot


def _weights(flag, reach):
    """Smooth 0..1 window around flagged frames."""
    F = len(flag)
    idx = np.flatnonzero(flag)
    if not len(idx):
        return np.zeros(F)
    dist = np.abs(np.arange(F)[:, None] - idx[None, :]).min(1) if len(idx) < 4000 else None
    if dist is None:
        dist = np.full(F, F, dtype=float)
        last = -F
        for f in range(F):
            last = f if flag[f] else last
            dist[f] = f - last
        nxt = 2 * F
        for f in range(F - 1, -1, -1):
            nxt = f if flag[f] else nxt
            dist[f] = min(dist[f], nxt - f)
    u = np.clip(1.0 - (dist - reach) / max(reach, 1.0), 0.0, 1.0)  # 1 inside reach, down to 0 at 2*reach
    return u * u * (3 - 2 * u)


def apply(L, L0, parents, obj, fps, log=print, rounds=7):
    """Returns (local matrices, number of joint-frames repaired, joint-frames still jumping)."""
    F, J = L.shape[:2]
    a0, s0, _ = measures(L0, parents, obj)
    ref = (a0, s0)
    t0, R0, _ = X.decompose(L0)
    q0 = X.continuous(X.mat_to_quat(R0))
    chain = []
    for j in range(J):
        c, k = [], j
        while k >= 0:
            c.append(k)
            k = parents[k]
        chain.append(c)

    total = 0
    sigma = max(2.0, 0.10 * fps)
    for it in range(rounds):
        bad = find(L, ref, parents, obj)
        if not bad.any():
            break
        if it == 0:
            total = int(bad.sum())
        last = it == rounds - 1
        # every flagged joint hands its whole chain back, hips included
        flag = np.zeros((F, J), dtype=bool)
        for j in np.flatnonzero(bad.any(0)):
            flag[:, chain[j]] |= bad[:, [j]]
        t, R, s = X.decompose(L)
        q = X.mat_to_quat(R)
        for b in np.flatnonzero(flag.any(0)):
            w = np.ones(F) if last else _weights(flag[:, b], reach=2.0 * sigma)
            qb = q[:, b] * np.where(np.sum(q[:, b] * q0[:, b], -1, keepdims=True) < 0, -1.0, 1.0)
            # correction relative to the input, as a rotation: d = q * conj(q0)
            c0 = q0[:, b] * np.array([1.0, -1.0, -1.0, -1.0])
            d = X.continuous(_qmul(qb, c0))
            ds = gaussian(d, sigma * (6.0 if last else 1.0))
            ds /= np.maximum(np.linalg.norm(ds, axis=-1, keepdims=True), 1e-12)
            mix = d + (ds - d) * w[:, None]
            mix /= np.maximum(np.linalg.norm(mix, axis=-1, keepdims=True), 1e-12)
            q[:, b] = _qmul(mix, q0[:, b])
            dt = t[:, b] - t0[:, b]
            if np.abs(dt).max() > 0:
                dts = gaussian(dt, sigma * (6.0 if last else 1.0))
                t[:, b] = t0[:, b] + dt + (dts - dt) * w[:, None]
        L = X.compose(t, X.quat_to_mat(q), s)
        sigma *= 1.6
    left = int(find(L, ref, parents, obj).sum())
    if total:
        log(f"guard: {total} sudden jumps that were not in the input were smoothed out"
            + (f", {left} could not be removed" if left else ""))
    return L, total, left


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)
