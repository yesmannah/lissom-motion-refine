"""The body of Vivo VideoMocap, for motion files that carry no mesh.

Vivo shows a take on the SMPL-X body. This puts the same body on the skeleton of the file, so that a take looks the
same in both programs. The body itself is not part of this program (its licence does not allow passing it on): it is
read from the Vivo VideoMocap that stands next to this one. Without it, mannequin.py builds a simpler figure.

A skeleton that Vivo wrote gives the shape of the person back exactly. On another skeleton (Mixamo, Unreal, ...) the
body is turned and stretched bone by bone until its joints are where the file has them.
"""
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join("GVHMR", "inputs", "checkpoints", "body_models", "smplx", "SMPLX_NEUTRAL.npz")
FINGERS = ("index", "middle", "pinky", "ring", "thumb")
NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
         "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye", "right_eye"]
NAMES += [f"{side}_{finger}{k}" for side in ("left", "right") for finger in FINGERS for k in (1, 2, 3)]
AT = {n: i for i, n in enumerate(NAMES)}
NEEDED = [f"{side}_{part}" for side in ("left", "right") for part in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")]
SHAPES = 10  # body shape numbers Vivo uses
# what other skeletons call a part (letters only, without the side), in the order they are tried
ALIASES = {"hip": ("upleg", "thigh", "upperleg", "hip"), "knee": ("lowerleg", "calf", "shin", "knee", "leg"),
           "ankle": ("ankle", "foot"), "foot": ("toebase", "toe", "ball", "toes"),
           "collar": ("clavicle", "collar", "shoulder"), "shoulder": ("upperarm", "uparm", "arm", "shoulder"),
           "elbow": ("forearm", "lowerarm", "elbow"), "wrist": ("hand", "wrist")}
_model = None


def find():
    """The body file of the Vivo VideoMocap next to this program, or None."""
    for root in (os.path.dirname(os.path.dirname(HERE)), os.path.dirname(HERE)):
        for vivo in ("Vivo_VideoMocap", "Vivo-VideoMocap"):
            path = os.path.join(root, vivo, MODEL)
            if os.path.isfile(path):
                return path
    return None


def load():
    """The body: points, their shape changes, triangles, 4 weights a point, joints. None without Vivo."""
    global _model
    if _model is None:
        path = find()
        if path is None:
            return None
        with np.load(path, allow_pickle=False) as z:
            verts, shapes = z["v_template"].astype(float), z["shapedirs"][:, :, :SHAPES].astype(float)
            joints, weights = z["J_regressor"].astype(float), z["weights"].astype(np.float32)
            tris, parents = z["f"].astype(np.uint32), z["kintree_table"][0].astype(np.int64)
        parents[0] = -1
        top = np.argsort(-weights, axis=1)[:, :4]
        weight = np.take_along_axis(weights, top, axis=1)
        _model = dict(verts=verts, shapes=shapes, tris=tris, parents=[int(p) for p in parents], bone=top,
                      weight=weight / weight.sum(1, keepdims=True), joints=joints @ verts,
                      joint_shapes=np.einsum("jv,vck->jck", joints, shapes))
    return _model


def match(names, parents):
    """{body joint: joint of the file} by the names; None when the limbs cannot all be told."""
    plain = [re.split(r"[:|]", n)[-1] for n in names]
    lower = {n.lower(): j for j, n in reversed(list(enumerate(plain)))}
    found = {AT[n]: lower[n] for n in NAMES if n in lower}
    if not all(AT[n] in found for n in NEEDED):
        found, parts = {}, {}
        for j, name in enumerate(plain):
            words = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
            words = [w for w in re.split(r"[^A-Za-z0-9]+", words) if w]
            side = next((s for w in words for s in ("left", "right") if w.lower() in (s, s[0])), None)
            text = "".join(w.lower() for w in words if w.lower() not in ("left", "right", "l", "r", "mixamorig", "bip", "bip001", "def"))
            if side is None:
                side = next((s for s in ("left", "right") if s in text), None)
                text = text.replace(side, "") if side else text
            parts.setdefault((side, text), j)
        for side in ("left", "right"):
            used = set()
            # the shoulder first by its own names; "shoulder" is the collar bone when there is an upper arm too
            for part in ("hip", "knee", "ankle", "foot", "shoulder", "collar", "elbow", "wrist"):
                for word in ALIASES[part]:
                    j = next((parts[side, w] for w in (word, word + "1", word + "01") if (side, w) in parts), None)
                    if j is not None and j not in used:
                        found[AT[f"{side}_{part}"]] = j
                        used.add(j)
                        break
            for finger in FINGERS:
                for k in (1, 2, 3):
                    for word in (f"hand{finger}{k}", f"{finger}0{k}", f"{finger}{k}",
                                 finger + ("proximal", "intermediate", "distal")[k - 1]):
                        if (side, word) in parts:
                            found[AT[f"{side}_{finger}{k}"]] = parts[side, word]
                            break
        for name in ("head", "neck"):
            j = next((parts[None, w] for w in (name, name + "1", name + "01") if (None, w) in parts), None)
            if j is not None:
                found[AT[name]] = j
    if not all(AT[n] in found for n in NEEDED):
        return None

    def above(j):
        way = []
        while j >= 0:
            way.append(j)
            j = parents[j]
        return way
    # every limb has to hang together, else the names mean something else
    for side in ("left", "right"):
        for chain in (("hip", "knee", "ankle"), ("shoulder", "elbow", "wrist")):
            a, b, c = (found[AT[f"{side}_{p}"]] for p in chain)
            if b not in above(c)[1:] or a not in above(b)[1:]:
                return None
    # the hips: the lowest joint both legs hang on
    legs = set(above(found[AT["right_hip"]])[1:])
    found[0] = next((j for j in above(found[AT["left_hip"]])[1:] if j in legs), -1)
    return found if found[0] >= 0 else None


def turn_to(a, b):
    """The smallest turn that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9:
        raise ValueError("the rest pose is too far from a standing body")
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def align(a, b):
    """Turn, scale and shift that take points a closest to points b."""
    ma, mb = a.mean(0), b.mean(0)
    U, S, V = np.linalg.svd((b - mb).T @ (a - ma))
    D = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ V))])
    R = (U * D) @ V
    s = float((S * D).sum() / ((a - ma) ** 2).sum())
    return R, s, mb - s * R @ ma


def shape_of(m, found, pos):
    """The shape numbers of the person when the skeleton is one Vivo wrote, else None."""
    have = [j for j in found if j < 22 or j > 24]
    if len(have) < 22:
        return None
    want, shape = pos[[found[j] for j in have]], np.zeros(SHAPES)
    n = 3 * len(have)
    for _ in range(40):
        J = m["joints"][have] + m["joint_shapes"][have] @ shape
        R, s, t = align(J, want)
        # in the body's own axes: size * (file joint) - shift - shape changes = the average body's joints
        A = np.zeros((n, SHAPES + 4))
        A[:, 0] = (want @ R).ravel()
        A[:, 1:4] = -np.tile(np.eye(3), (len(have), 1))
        A[:, 4:] = -m["joint_shapes"][have].reshape(n, SHAPES)
        new = np.linalg.lstsq(A, m["joints"][have].ravel(), rcond=None)[0][4:]
        done = np.abs(new - shape).max() < 1e-7
        shape = new
        if done:
            break
    J = m["joints"][have] + m["joint_shapes"][have] @ shape
    R, s, t = align(J, want)
    off = np.linalg.norm(s * J @ R.T + t - want, axis=1).max() / s
    return shape if off < 0.002 and np.abs(shape).max() < 8 else None  # 2 mm


def build(rest, parents, names):
    """The body on a skeleton: dict(verts, normals, tris, bone, weight) in armature rest space, or None.

    rest: (J, 4, 4) rest matrices of the joints, armature space."""
    found = match(names, parents)
    m = load() if found else None
    if m is None:
        return None
    pos = np.asarray(rest, dtype=float)[:, :3, 3]
    shape = shape_of(m, found, pos)
    verts, J = m["verts"], m["joints"]
    if shape is not None:
        verts, J = verts + m["shapes"] @ shape, J + m["joint_shapes"] @ shape
    main = [0] + [AT[n] for n in NEEDED]
    R, s, t = align(J[main], pos[[found[j] for j in main]])
    if shape is not None:  # the skeleton is this body's own: nothing to bend
        have = list(found)
        R, s, t = align(J[have], pos[[found[j] for j in have]])
    goal, bind, linear = s * J @ R.T + t, np.zeros(55, dtype=np.int64), np.tile(s * R, (55, 1, 1))
    bind[0] = found[0]
    if shape is None:
        goal, bind, linear = fit(m, J, found, parents, pos, R, s, t)
    else:
        for j in range(1, 55):
            bind[j] = found.get(j, bind[m["parents"][j]])
    shift = goal - np.einsum("jab,jb->ja", linear, J)
    out = np.zeros_like(verts)
    for k in range(4):
        j = m["bone"][:, k]
        out += m["weight"][:, k, None] * (np.einsum("nab,nb->na", linear[j], verts) + shift[j])
    tris = m["tris"].astype(np.int64)
    a, b, c = (out[tris[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    normals = np.stack([sum(np.bincount(tris[:, k], face[:, i], len(out)) for k in range(3)) for i in range(3)], axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return dict(verts=out.astype(np.float32), normals=normals.astype(np.float32), tris=m["tris"], bone=bind[m["bone"]],
                weight=m["weight"])


def fit(m, J, found, parents, pos, R, s, t):
    """Where each body joint goes on another skeleton, the joint it follows, and how what hangs on it is turned and
    stretched."""
    goal, bind, linear = np.zeros((55, 3)), np.zeros(55, dtype=np.int64), np.tile(s * R, (55, 1, 1))
    # the back: the body's four joints from the hips to the neck, spread along the back of the file
    top = found.get(AT["neck"])
    if top is None:
        top = found.get(AT["left_collar"], found[AT["left_shoulder"]])
        top = parents[top]
    way, j = [], top
    while j >= 0 and j != found[0]:
        way.append(j)
        j = parents[j]
    if j < 0:
        raise ValueError("the neck does not hang on the hips")
    way = [found[0]] + way[::-1]
    line = pos[way].copy()
    if AT["neck"] not in found:  # the back ends below the arms: go on to the height of the shoulders
        line = np.vstack([line, 0.5 * (pos[found[AT["left_shoulder"]]] + pos[found[AT["right_shoulder"]]])])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    back = [0, AT["spine1"], AT["spine2"], AT["spine3"], AT["neck"]]
    own = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(J[back], axis=0), axis=1))])
    for j, part in zip(back, own / own[-1]):
        goal[j] = [np.interp(part * along[-1], along, line[:, i]) for i in range(3)]
        bind[j] = way[min(int(np.searchsorted(along, part * along[-1] + 1e-6 * along[-1], side="right")) - 1, len(way) - 1)]
    for j in range(1, 55):
        p = m["parents"][j]
        if j in back:
            continue
        if j in found:
            goal[j], bind[j] = pos[found[j]], found[j]
        else:
            goal[j], bind[j] = goal[p] + linear[p] @ (J[j] - J[p]), bind[p]
        if p in back or j not in found:
            continue
        aim(linear, J, goal, p, j, R, s)
    for a, b in zip(back[1:], back[2:]):
        aim(linear, J, goal, a, b, R, s)
    for side in ("left", "right"):
        # the palm: along the middle finger, and flat the way the knuckles lie
        wrist, middle, index, pinky = (AT[f"{side}_{n}"] for n in ("wrist", "middle1", "index1", "pinky1"))
        if all(k in found for k in (middle, index, pinky)):
            turn = frame(goal[middle] - goal[wrist], goal[index] - goal[pinky]) @ frame(J[middle] - J[wrist], J[index] - J[pinky]).T
            linear[wrist] = stretched(turn, goal[middle] - goal[wrist], J[middle] - J[wrist], s)
        elif middle not in found:
            linear[wrist] = plain(linear[AT[f"{side}_elbow"]], s)
        for finger in FINGERS:
            for k in (1, 2, 3):
                j = AT[f"{side}_{finger}{k}"]
                if j not in found:  # no such finger joint: it stays as it is on the hand
                    p = m["parents"][j]
                    linear[j] = plain(linear[p], s)
                    goal[j], bind[j] = goal[p] + linear[p] @ (J[j] - J[p]), bind[p]
                elif k == 3:
                    linear[j] = plain(linear[j - 1], s)
        ankle, foot = AT[f"{side}_ankle"], AT[f"{side}_foot"]
        if foot not in found:
            linear[ankle] = s * R
            goal[foot] = goal[ankle] + linear[ankle] @ (J[foot] - J[ankle])
        linear[foot] = plain(linear[ankle], s)
    for j in (AT["jaw"], AT["left_eye"], AT["right_eye"]):
        goal[j], bind[j] = goal[AT["head"]] + s * R @ (J[j] - J[AT["head"]]), bind[AT["head"]]
    return goal, bind, linear


def frame(along, side):
    x = along / np.linalg.norm(along)
    y = side - x * (side @ x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def plain(linear, s):
    """The turn in it, at the body's own size."""
    U, _, V = np.linalg.svd(linear)
    return s * U @ V


def stretched(turn, new, old, s):
    d = new / np.linalg.norm(new)
    r = np.linalg.norm(new) / np.linalg.norm(old)
    return (s * np.eye(3) + (r - s) * np.outer(d, d)) @ turn


def aim(linear, J, goal, p, j, R, s):
    """Turn and stretch what hangs on joint p so that joint j lands on its place."""
    new, old = goal[j] - goal[p], J[j] - J[p]
    if np.linalg.norm(new) > 1e-6 * s:
        linear[p] = stretched(turn_to(R @ old, new) @ R, new, old, s)
