"""Physics pass: a simulated body follows the motion (MuJoCo).

A rigid-body character is built from the skeleton, with capsules for limbs and
small spheres under the feet. Every joint is driven towards the captured pose
by a PD controller, so limbs move through joint torques and carry momentum.
The pelvis also gets an external "assist" force and torque that keeps the body
near the captured path; without it the character would have to balance on its
own, which a plain tracking controller cannot do. The floor is solid, so feet
cannot sink into it and friction resists sliding.

Runs as a script in a Python that has mujoco:

    python physics.py in.npz out.npz [--assist X] [--stiffness HZ] [--substeps N] [--passes N]

Input npz: names, parents, pose [F,J,4,4] (armature space), obj [F,4,4], fps,
skip [J] (bones that stay kinematic: fingers, face), legs [n,2] (foot and toe
bone index, -1 for none), contact [n,F] (foot on the ground), flat [n,F] (foot
resting flat), ground_ankle, ground_toe. World space is Z-up.
"""
import argparse
import sys

import numpy as np

GRAVITY = 9.81
SPHERE_R = 0.02
ARMATURE, ARMATURE_LEAF = 0.25, 0.05
FRICTION, SWING_FRICTION = 1.0, 0.02


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def quat_of(R):
    import mujoco
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


class Body:
    """Skeleton analysis shared by the model builder and the conversions."""

    def __init__(self, z):
        self.names = [str(n) for n in z["names"]]
        self.parents = [int(p) for p in z["parents"]]
        J = len(self.names)
        self.fps = float(z["fps"])
        W = z["obj"][:, None] @ z["pose"]
        self.W = W
        self.bone_scale = float(np.median(np.linalg.norm(W[:, :, :3, 0], axis=-1)))
        R = W[..., :3, :3] / np.linalg.norm(W[..., :3, :3], axis=-2, keepdims=True)
        P = W[..., :3, 3]
        extent = np.percentile(P[..., 2].max(1) - P[..., 2].min(1), 75)  # standing frames
        self.metres = 0.01 if extent > 10 else 1.0  # scene in centimetres?
        P = P * self.metres
        self.R, self.P = R, P
        self.height = float(extent * self.metres + 0.1)
        self.k = self.height / 1.7

        skip = np.array(z["skip"], dtype=bool)
        for j, p in enumerate(self.parents):
            if p >= 0 and skip[p]:
                skip[j] = True
        self.children = [[c for c, p in enumerate(self.parents) if p == j] for j in range(J)]
        live = lambda j: [c for c in self.children[j] if not skip[c]]
        roots = [j for j, p in enumerate(self.parents) if p < 0 and not skip[j]]
        if not roots:
            raise SystemExit("no usable root bone")
        size = lambda j: 1 + sum(size(c) for c in live(j))
        root = max(roots, key=size)
        while len(live(root)) == 1:
            root = live(root)[0]
        if not live(root):
            raise SystemExit("the skeleton has no branching bone to use as the pelvis")
        self.root = root
        sim, stack = [], [root]
        while stack:
            j = stack.pop(0)
            sim.append(j)
            stack = live(j) + stack
        self.sim = sim  # depth first, parents before children
        self.is_sim = np.zeros(J, dtype=bool)
        self.is_sim[sim] = True
        self.skip = skip

        # constant bone offsets in the parent's frame
        self.off = np.zeros((J, 3))
        for j, p in enumerate(self.parents):
            if p >= 0:
                self.off[j] = np.median(np.einsum("fji,fj->fi", R[:, p], P[:, j] - P[:, p]), axis=0)
        trunk = set()
        for j in sim:
            if len(live(j)) >= 2:
                while j >= 0 and self.is_sim[j]:
                    trunk.add(j)
                    j = self.parents[j]
        self.trunk = trunk
        self.live = live

    def radius(self, j, length):
        """Radius of the capsule from bone j to one of its children."""
        return 0.1 * self.k if j in self.trunk else float(np.clip(0.22 * length, 0.025 * self.k, 0.06 * self.k))

    def depenetrate(self, floor, keep=()):
        """Swing limbs that the capture put under the floor back up onto it.

        Without this the simulation keeps the pose and raises the whole body instead: an arm
        captured pointing down into the floor props the body up like a strut. Each bone whose
        far end is too low is turned about its own joint, by the smallest rotation that works,
        and everything below it follows. The pelvis is left alone. Returns the fraction of
        frames that were changed.
        """
        R, P = self.R, self.P
        below = {j: [] for j in range(len(self.names))}
        for j, p in enumerate(self.parents):
            q = p
            while q >= 0:
                below[q].append(j)
                q = self.parents[q]
        changed = np.zeros(P.shape[0], dtype=bool)
        for c, p in enumerate(self.parents):  # parents come before children
            if p < 0 or not self.is_sim[p] or c in keep or p == self.root:
                continue
            d = P[:, c] - P[:, p]
            L = np.linalg.norm(d, axis=1)
            if np.median(L) < 1e-3:
                continue
            need = np.clip((floor + self.radius(p, float(np.median(L))) - P[:, p, 2]) / L, -1.0, 1.0)
            fix = np.nonzero(d[:, 2] / L < need - 1e-6)[0]
            if not len(fix):
                continue
            u = d[fix] / L[fix, None]
            flat = u[:, :2] / np.maximum(np.linalg.norm(u[:, :2], axis=1, keepdims=True), 1e-9)
            v = np.concatenate([flat * np.sqrt(1 - need[fix, None] ** 2), need[fix, None]], axis=1)
            axis = np.cross(u, v)
            sin, cos = np.linalg.norm(axis, axis=1), np.einsum("fi,fi->f", u, v)
            axis /= np.maximum(sin, 1e-12)[:, None]
            K = np.zeros((len(fix), 3, 3))
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -axis[:, 2], axis[:, 1], axis[:, 2]
            K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -axis[:, 0], -axis[:, 1], axis[:, 0]
            Q = np.eye(3) + sin[:, None, None] * K + (1 - cos)[:, None, None] * (K @ K)
            R[fix, p] = Q @ R[fix, p]
            for j in below[p]:
                P[fix, j] = P[fix, p] + np.einsum("fij,fj->fi", Q, P[fix, j] - P[fix, p])
                R[fix, j] = Q @ R[fix, j]
            changed[fix] = True
        return float(changed.mean())

    def reference(self):
        """qpos per frame: root position, root quaternion, one quaternion per other body."""
        F = self.P.shape[0]
        q = np.empty((F, 7 + 4 * (len(self.sim) - 1)))
        q[:, :3] = self.P[:, self.root]
        for f in range(F):
            q[f, 3:7] = quat_of(self.R[f, self.root])
            for i, j in enumerate(self.sim[1:]):
                q[f, 7 + 4 * i:11 + 4 * i] = quat_of(self.R[f, self.parents[j]].T @ self.R[f, j])
        return q


def foot_spheres(b, legs, flat, floor):
    """Contact spheres for each foot, placed so that a flat foot rests on the floor.

    Returns {bone index: [sphere centres in the bone's frame]}.
    """
    out = {}
    for (foot, toe), mask in zip(legs, flat):
        if foot < 0 or not b.is_sim[foot]:
            continue
        toe = toe if toe >= 0 and b.is_sim[toe] else -1
        if mask.sum() < 5:  # no clear stance: use the frames where the ankle is lowest
            z = b.P[:, foot, 2]
            mask = z <= np.percentile(z, 10)

        def plane(j):
            n = unit(np.median(b.R[mask, j, 2, :], axis=0))  # world up seen from the bone
            d = float(np.median(b.P[mask, j, 2])) - floor
            return n, d

        n, d = plane(foot)
        fwd = b.off[toe] if toe >= 0 else None
        if fwd is None:
            kids = [c for c in b.children[foot] if np.linalg.norm(b.off[c]) > 1e-4]
            fwd = b.off[kids[0]] if kids else np.cross(n, [1.0, 0, 0]) * 0.12 * b.k
        fwd = fwd - n * (fwd @ n)
        length = max(np.linalg.norm(fwd), 0.05 * b.k)
        u = unit(fwd)
        lat = np.cross(n, u)
        at = lambda nn, dd, a, s, uu, ll: (SPHERE_R - dd) * nn + a * uu + s * ll
        pts = [at(n, d, -0.3 * length, s * 0.02 * b.k, u, lat) for s in (-1, 1)]
        pts += [at(n, d, 0.95 * length, s * 0.04 * b.k, u, lat) for s in (-1, 1)]
        if toe < 0:
            pts += [at(n, d, 1.45 * length, s * 0.03 * b.k, u, lat) for s in (-1, 1)]
        else:
            nt, dt = plane(toe)
            ut = np.median(np.einsum("fji,fjk,k->fi", b.R[mask, toe], b.R[mask, foot], u), axis=0)
            ut = unit(ut - nt * (ut @ nt))
            lt = np.cross(nt, ut)
            out[toe] = [at(nt, dt, 0.45 * length, s * 0.03 * b.k, ut, lt) for s in (-1, 1)]
        out[foot] = pts
    return out


def build(b, spheres, floor, dt):
    """MJCF for the character."""
    k = b.k
    feet = set(spheres)
    no_touch = set(feet)
    for j in feet:
        no_touch.add(b.parents[j])  # shank capsules end next to the floor
    fmt = lambda v: " ".join(f"{x:.6g}" for x in v)
    x = [f'<mujoco><option timestep="{dt:.8g}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 {-GRAVITY}"/>',
         '<default><geom density="1000" friction="1 0.02 0.002" contype="0" conaffinity="1"/></default>',
         f'<worldbody><geom name="floor" type="plane" pos="0 0 {floor:.6g}" size="0 0 1" friction="0" contype="1" conaffinity="1"/>']

    def emit(j):
        root = j == b.root
        x.append(f'<body name="b{j}" pos="{fmt(np.zeros(3) if root else b.off[j])}">')
        x.append('<freejoint/>' if root else f'<joint name="j{j}" type="ball"/>')
        touch = "" if j not in no_touch else ' conaffinity="0"'
        ends = [b.off[c] for c in b.children[j] if np.linalg.norm(b.off[c]) > 1e-3]
        head = "head" in b.names[j].lower()
        if head or not ends:
            c = np.mean(ends, axis=0) if ends else unit(b.off[j]) * 0.05 * k
            r = 0.1 * k if head else 0.035 * k
            x.append(f'<geom type="sphere" pos="{fmt(c)}" size="{r:.4g}"{touch}/>')
        else:
            for e in ends:
                L = np.linalg.norm(e)
                r = b.radius(j, L)
                x.append(f'<geom type="capsule" fromto="0 0 0 {fmt(e)}" size="{r:.4g}"{touch}/>')
        for i, c in enumerate(spheres.get(j, [])):
            x.append(f'<geom name="sole{j}_{i}" type="sphere" pos="{fmt(c)}" size="{SPHERE_R}" density="100"/>')
        for c in b.live(j):
            emit(c)
        x.append('</body>')

    emit(b.root)
    x.append('</worldbody></mujoco>')
    return "".join(x)


def simulate(b, q_ref, xml, substeps, f_joint, f_root, f_lift, ff=None, grip=None, zeta=1.0):
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    total = 70.0 * b.k ** 3
    scale = total / m.body_mass.sum()
    m.body_mass *= scale
    m.body_inertia *= scale
    F, nv = q_ref.shape[0], m.nv
    T = 1.0 / b.fps

    # reference velocities: one per interval, then averaged onto the frames
    step = np.zeros((F, nv))
    for f in range(F - 1):
        mujoco.mj_differentiatePos(m, step[f], T, q_ref[f], q_ref[f + 1])
    step[-1] = step[-2]
    v_ref = step.copy()
    v_ref[1:] = 0.5 * (step[1:] + step[:-1])

    # gains from the inertia each joint has to move
    d.qpos[:] = q_ref[0]
    mujoco.mj_forward(m, d)
    def mass_diagonal():
        out, e, col = np.zeros(nv), np.zeros(nv), np.zeros(nv)
        for i in range(nv):
            e[:] = 0
            e[i] = 1
            mujoco.mj_mulM(m, d, col, e)
            out[i] = col[i]
        return out

    # A joint that carries the body (an ankle in stance) has to be far stiffer than the light
    # segment below it suggests. Give light joints extra rotor inertia in proportion to the
    # joint above, so that stiff gains stay stable; gains then follow from the inertia.
    inertia = mass_diagonal()
    for i, j in enumerate(b.sim[1:]):
        pj = b.parents[j]
        if pj == b.root:
            continue
        up = 6 + 3 * (b.sim.index(pj) - 1)
        share = ARMATURE if b.live(j) else ARMATURE_LEAF
        own = slice(6 + 3 * i, 9 + 3 * i)
        m.dof_armature[own] = max(0.0, share * (inertia[up:up + 3] + m.dof_armature[up:up + 3]).mean() - inertia[own].mean())
    mujoco.mj_forward(m, d)
    inertia = mass_diagonal()
    w = np.full(nv, 2 * np.pi * f_joint)
    w[:6] = 2 * np.pi * f_root
    w[2] = 2 * np.pi * f_lift  # vertical: kept soft so that the legs, not the assist, carry the body
    kp, kd = inertia * w * w, 2 * zeta * inertia * w
    m.dof_damping[:] = kd

    sim_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"b{j}") for j in b.sim]
    xpos = np.empty((F, len(sim_ids), 3))
    xmat = np.empty((F, len(sim_ids), 3, 3))
    assist = np.zeros(F)
    effort = np.zeros((F, nv))  # mean feedback torque per frame, used to learn the feed-forward
    ff = np.zeros((F, nv)) if ff is None else ff
    support = np.zeros(F)
    d.qvel[:] = v_ref[0]
    mujoco.mj_forward(m, d)
    xpos[0], xmat[0] = d.xpos[sim_ids], d.xmat[sim_ids].reshape(-1, 3, 3)
    target, err, force = np.empty(m.nq), np.zeros(nv), np.zeros(6)
    weight = total * GRAVITY
    soles = {}  # bone -> sole geoms; they only grip the floor while that foot is meant to stand
    for j, mask in (grip or {}).items():
        ids = [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"sole{j}_")]
        if ids:
            soles[j] = (ids, mask)
    for f in range(F - 1):
        a_sum = s_sum = 0.0
        for ids, mask in soles.values():
            m.geom_friction[ids, 0] = FRICTION if mask[f] or mask[f + 1] else SWING_FRICTION
        for s in range(substeps):
            a = (s + 1) / substeps
            target[:] = q_ref[f]
            mujoco.mj_integratePos(m, target, step[f], a * T)
            mujoco.mj_differentiatePos(m, err, 1.0, d.qpos, target)
            v_t = (1 - a) * v_ref[f] + a * v_ref[f + 1]
            fb = kp * err + kd * (v_t - d.qvel)
            effort[f + 1] += fb / substeps
            d.qfrc_applied[:] = kp * err + kd * v_t + (1 - a) * ff[f] + a * ff[f + 1]
            mujoco.mj_step(m, d)
            a_sum += np.linalg.norm(kp[:3] * err[:3] + kd[:3] * (v_t[:3] - d.qvel[:3]))
            for i in range(d.ncon):
                mujoco.mj_contactForce(m, d, i, force)
                s_sum += force[0]
        assist[f + 1], support[f + 1] = a_sum / substeps / weight, s_sum / substeps / weight
        xpos[f + 1], xmat[f + 1] = d.xpos[sim_ids], d.xmat[sim_ids].reshape(-1, 3, 3)
        if not np.isfinite(d.qpos).all():
            raise SystemExit(f"the simulation became unstable at frame {f + 1}")
    return xpos, xmat, assist, support, total, effort


def smooth_frames(x, sigma):
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return sum(w * pad[i:i + len(x)] for i, w in enumerate(k))


def refine(z, assist=1.0, stiffness=20.0, substeps=16, passes=1, learn=0.8, log=print):
    b = Body(z)
    legs = np.array(z["legs"]).reshape(-1, 2) if "legs" in z else np.zeros((0, 2), int)
    flat = np.array(z["flat"], dtype=bool) if len(legs) else np.zeros((0, b.P.shape[0]), bool)
    if len(legs):
        floor = float(z["ground_toe"]) * b.metres - 0.03 * b.k
    else:
        floor = float(np.percentile(b.P[:, b.sim, 2].min(1), 3)) - 0.05 * b.k
    spheres = foot_spheres(b, legs, flat, floor)
    grip = {}
    if "contact" in z:
        for (foot, toe), mask in zip(legs, np.array(z["contact"], dtype=bool)):
            grip[int(foot)] = grip[int(toe)] = mask
    lifted = b.depenetrate(floor, {int(j) for j in legs.ravel()})
    xml = build(b, spheres, floor, 1.0 / (b.fps * substeps))
    q_ref = b.reference()
    # Iterative learning: the torque the feedback had to add in one run becomes feed-forward in
    # the next, so joints hold their pose under load without needing very stiff gains.
    ff = np.zeros((q_ref.shape[0], 6 + 3 * (len(b.sim) - 1)))
    for it in range(max(1, passes)):
        xpos, xmat, a, s, mass, effort = simulate(b, q_ref, xml, substeps, stiffness, 4.0 * assist, 2.0 * assist, ff, grip)
        effort[:, :6] = 0  # the pelvis assist is never learned, it stays a pure correction
        ff = ff + learn * smooth_frames(effort, 1.5)

    # back to matrices: simulated bones from the simulation, the rest ride along
    W0 = b.W
    L0 = np.empty_like(W0)
    for j, p in enumerate(b.parents):
        L0[:, j] = W0[:, j] if p < 0 else np.linalg.inv(W0[:, p]) @ W0[:, j]
    W = W0.copy()
    col = {j: i for i, j in enumerate(b.sim)}
    for j, p in enumerate(b.parents):
        if j in col:
            W[:, j, :3, :3] = xmat[:, col[j]] * np.linalg.norm(W0[:, j, :3, :3], axis=-2, keepdims=True)
            W[:, j, :3, 3] = xpos[:, col[j]] / b.metres
        elif p >= 0 and (b.is_sim[p] or b.skip[p]) and b.skip[j]:
            W[:, j] = W[:, p] @ L0[:, j]
    pose = np.linalg.inv(z["obj"])[:, None] @ W
    moved = np.linalg.norm(W[:, b.sim, :3, 3] - W0[:, b.sim, :3, 3], axis=-1) * b.metres
    log(f"physics: {len(b.sim)} bodies, {mass:.0f} kg, {substeps * b.fps:g} Hz, "
        f"joints moved {100 * moved.mean():.2f} cm on average (95% under {100 * np.percentile(moved, 95):.2f} cm), "
        f"ground carries {100 * s.mean():.0f}% of body weight, assist force {100 * a.mean():.0f}%"
        + (f", limbs lifted out of the floor in {100 * lifted:.1f}% of frames" if lifted else ""))
    stats = dict(moved_mean=float(moved.mean()), moved_p95=float(np.percentile(moved, 95)),
                 support=float(s.mean()), assist=float(a.mean()))
    return pose, stats, dict(xml=xml, assist=a, support=s, floor=floor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--assist", type=float, default=1.0)
    p.add_argument("--stiffness", type=float, default=20.0)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--substeps", type=int, default=16)
    a = p.parse_args()
    try:
        import mujoco  # noqa: F401
    except ImportError:
        raise SystemExit("this Python has no mujoco package (pip install mujoco)")
    with np.load(a.input, allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    pose, stats, extra = refine(z, a.assist, a.stiffness, a.substeps, a.passes)
    np.savez(a.output, pose=pose, assist=extra["assist"], support=extra["support"], floor=extra["floor"],
             xml=np.array(extra["xml"]), **{f"stat_{k}": v for k, v in stats.items()})


if __name__ == "__main__":
    main()
