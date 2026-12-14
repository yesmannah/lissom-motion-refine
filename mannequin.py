"""A stand-in body for motion files that carry no mesh.

Built from the skeleton alone: one rounded, tapering limb per bone, a flattened
torso, a head. Every vertex follows exactly one joint, so whatever the joints
do (jitter included) shows on the surface unchanged. Vertices are in armature
rest space, in the same layout as a mesh read from the file.
"""
import numpy as np

SIDES, RINGS = 12, 4  # around a limb; latitudes per rounded end


def _frame(axis, side=None):
    """Two unit vectors across `axis`; the first as close to `side` as possible."""
    if side is None or abs(np.dot(side, axis)) > 0.95:
        side = np.eye(3)[np.argmin(np.abs(axis))]
    u = side - axis * np.dot(side, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _limb(a, b, ra, rb, side=None, flat=1.0):
    """Rounded limb from a to b with radius ra at a and rb at b.

    flat < 1 squashes it across `side` (a torso is wider than it is deep).
    Returns vertices, normals, triangles.
    """
    axis = b - a
    length = np.linalg.norm(axis)
    axis = axis / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
    u, v = _frame(axis, side)
    lat = np.linspace(0.0, np.pi / 2, RINGS + 1)[1:]  # pole excluded
    # rings from the pole at a to the pole at b: (centre, offset along axis, radius, normal tilt)
    rows = [(a, -ra * np.cos(t), ra * np.sin(t), -np.cos(t)) for t in lat]
    rows += [(b, rb * np.cos(t), rb * np.sin(t), np.cos(t)) for t in lat[::-1]]
    ang = np.linspace(0.0, 2 * np.pi, SIDES, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v * flat
    ring_n = np.cos(ang)[:, None] * u * flat + np.sin(ang)[:, None] * v
    ring_n /= np.linalg.norm(ring_n, axis=1, keepdims=True)
    verts, normals = [a - axis * ra], [-axis]
    for centre, along, radius, tilt in rows:
        verts.extend(centre + axis * along + ring * radius)
        n = ring_n * np.sqrt(max(0.0, 1.0 - tilt * tilt)) + axis * tilt
        normals.extend(n / np.linalg.norm(n, axis=1, keepdims=True))
    verts.append(b + axis * rb)
    normals.append(axis)
    n_rows, last = len(rows), 1 + len(rows) * SIDES
    tris = []
    for i in range(SIDES):
        j = (i + 1) % SIDES
        tris.append((0, 1 + j, 1 + i))
        for r in range(n_rows - 1):
            p, q = 1 + r * SIDES, 1 + (r + 1) * SIDES
            tris += [(p + i, p + j, q + i), (p + j, q + j, q + i)]
        p = 1 + (n_rows - 1) * SIDES
        tris.append((last, p + i, p + j))
    return np.array(verts), np.array(normals), np.array(tris)


def build(rest, parents, names, bones, trunk, height, scale=1.0):
    """Mannequin for a skeleton.

    rest:   (J, 4, 4) rest matrices of the joints, armature space
    bones:  (parent, child) pairs to dress
    trunk:  joints of the torso (hips up to where the arms branch off)
    height: body height in world units; scale: world units per armature unit
    Returns dict(verts, normals, tris, bone, weight) like a mesh read from a file.
    """
    pos = np.asarray(rest, dtype=float)[:, :3, 3]
    unit = height / 1.6 / scale  # about one metre, in armature units
    kids = {}
    for p, j in bones:
        kids.setdefault(p, []).append(j)

    # left-right direction of the body: how the limb roots spread around the spine
    side = None
    roots = [j for p, j in bones if p in trunk and j not in trunk]
    if trunk and len(roots) >= 2:
        t = pos[sorted(trunk)]
        spine = np.linalg.svd(t - t.mean(0))[2][0] if len(t) > 1 else None
        spread = pos[roots] - pos[roots].mean(0)
        if spine is not None:
            spread = spread - np.outer(spread @ spine, spine)
        if np.abs(spread).max() > 1e-6:
            side = np.linalg.svd(spread)[2][0]

    def radius(length):
        m = length / unit
        return float(np.clip(min(0.30 * m, 0.035 + 0.07 * m), 0.007, 0.075)) * unit

    parts = []  # (vertices, normals, triangles, joint)
    for p, j in bones:
        a, b = pos[p], pos[j]
        length = np.linalg.norm(b - a)
        if length < 1e-6 * unit:
            continue
        if p in trunk and j in trunk:
            parts.append(_limb(a, b, 0.135 * unit, 0.135 * unit, side, flat=0.68) + (p,))
            continue
        r = min(radius(length), 0.055 * unit) if p in trunk else radius(length)
        # taper towards the next limb so that elbows and knees do not bulge
        nxt = [radius(np.linalg.norm(pos[c] - b)) for c in kids.get(j, [])]
        end = min(r, max(nxt)) * 0.9 if nxt else r * 0.75
        parts.append(_limb(a, b, r, max(end, 0.6 * r), side) + (p,))
        name = names[j].lower()
        if not nxt and length > 0.15 * unit and not any(t in name for t in ("foot", "ankle", "toe", "head", "end")):
            # a limb that simply stops (a hand without fingers): give it a short mitt
            d = (b - a) / length
            parts.append(_limb(b, b + d * 0.07 * unit, 0.035 * unit, 0.03 * unit, side, flat=0.5) + (j,))

    head = next((j for j, n in enumerate(names) if n.split(":")[-1].lower() == "head"),
                next((j for j, n in enumerate(names) if "head" in n.lower()), None))
    if head is not None and parents[head] >= 0:
        up = pos[head] - pos[parents[head]]
        if np.linalg.norm(up) > 1e-9:
            up /= np.linalg.norm(up)
            c = pos[head] + up * 0.085 * unit
            parts.append(_limb(c - up * 0.02 * unit, c + up * 0.03 * unit, 0.095 * unit, 0.09 * unit) + (head,))

    if not parts:
        return None
    verts, normals, tris, bone, at = [], [], [], [], 0
    for v, n, t, j in parts:
        verts.append(v)
        normals.append(n)
        tris.append(t + at)
        bone.append(np.full(len(v), j))
        at += len(v)
    n = at
    bones4, weight = np.zeros((n, 4), dtype=np.int64), np.zeros((n, 4), dtype=np.float32)
    bones4[:, 0], weight[:, 0] = np.concatenate(bone), 1.0
    return dict(verts=np.concatenate(verts).astype(np.float32), normals=np.concatenate(normals).astype(np.float32),
                tris=np.concatenate(tris).astype(np.uint32), bone=bones4, weight=weight)
