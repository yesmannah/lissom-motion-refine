"""Transform helpers. Matrices are (..., 4, 4), quaternions are (..., 4) as w,x,y,z.

Joints are always ordered so that a parent comes before its children.
"""
import numpy as np


def normalize(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def decompose(M):
    """Split matrices into translation, pure rotation and per-axis scale."""
    t = M[..., :3, 3].copy()
    A = M[..., :3, :3]
    s = np.maximum(np.linalg.norm(A, axis=-2), 1e-12)
    R = A / s[..., None, :]
    neg = np.linalg.det(R) < 0
    if neg.any():
        R[neg, :, 0] *= -1
        s[neg, 0] *= -1
    return t, R, s


def compose(t, R, s):
    M = np.zeros(R.shape[:-2] + (4, 4))
    M[..., :3, :3] = R * s[..., None, :]
    M[..., :3, 3] = t
    M[..., 3, 3] = 1.0
    return M


def mat_to_quat(R):
    m = lambda i, j: R[..., i, j]
    tr = m(0, 0) + m(1, 1) + m(2, 2)
    cand = np.stack([
        np.stack([1 + tr, m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1)], -1),
        np.stack([m(2, 1) - m(1, 2), 1 + m(0, 0) - m(1, 1) - m(2, 2), m(0, 1) + m(1, 0), m(0, 2) + m(2, 0)], -1),
        np.stack([m(0, 2) - m(2, 0), m(0, 1) + m(1, 0), 1 - m(0, 0) + m(1, 1) - m(2, 2), m(1, 2) + m(2, 1)], -1),
        np.stack([m(1, 0) - m(0, 1), m(0, 2) + m(2, 0), m(1, 2) + m(2, 1), 1 - m(0, 0) - m(1, 1) + m(2, 2)], -1),
    ], -2)
    idx = np.argmax(np.stack([tr, m(0, 0), m(1, 1), m(2, 2)], -1), -1)
    q = np.take_along_axis(cand, idx[..., None, None], axis=-2)[..., 0, :]
    return normalize(q)


def quat_to_mat(q):
    q = normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def continuous(q):
    """Flip signs along the time axis (axis 0) so neighbouring frames stay close."""
    q = q.copy()
    dots = np.sum(q[1:] * q[:-1], -1)
    cum = np.cumprod(np.where(dots < 0, -1.0, 1.0), axis=0)
    q[1:] *= cum[..., None]
    return q


def axis_angle(axis, angle):
    """Rotation matrices from unit axes (..., 3) and angles (...)."""
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    R = np.empty(axis.shape[:-1] + (3, 3))
    R[..., 0, 0] = c + x * x * C
    R[..., 0, 1] = x * y * C - z * s
    R[..., 0, 2] = x * z * C + y * s
    R[..., 1, 0] = y * x * C + z * s
    R[..., 1, 1] = c + y * y * C
    R[..., 1, 2] = y * z * C - x * s
    R[..., 2, 0] = z * x * C - y * s
    R[..., 2, 1] = z * y * C + x * s
    R[..., 2, 2] = c + z * z * C
    return R


def shortest_arc(u, v):
    """Rotation matrices that turn direction u onto direction v."""
    u, v = normalize(u), normalize(v)
    ax = np.cross(u, v)
    n = np.linalg.norm(ax, axis=-1)
    ang = np.arctan2(n, np.sum(u * v, -1))
    ax = np.where(n[..., None] > 1e-9, ax / np.maximum(n, 1e-12)[..., None], np.array([1.0, 0, 0]))
    return axis_angle(ax, np.where(n > 1e-9, ang, 0.0))


def fk(L, parents):
    """Local matrices (F, J, 4, 4) -> matrices in armature space."""
    G = np.empty_like(L)
    for j, p in enumerate(parents):
        G[:, j] = L[:, j] if p < 0 else G[:, p] @ L[:, j]
    return G


def to_local(G, parents):
    L = np.empty_like(G)
    for j, p in enumerate(parents):
        L[:, j] = G[:, j] if p < 0 else np.linalg.inv(G[:, p]) @ G[:, j]
    return L


def world_points(G, obj):
    """Joint positions in world space, (F, J, 3)."""
    return (obj[:, None] @ G)[..., :3, 3]
