"""Build a test clip: a clean procedural walk with planted feet, then the same
walk with video-mocap style damage (jitter, slow drift, pops).

    blender -b --factory-startup --python tools/make_test_fbx.py -- <out_dir>

Writes noisy.fbx (the tool's input) and truth.npz (clean world joint positions).
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import blender_io as bio  # noqa: E402
from core import xform as X  # noqa: E402
from core.pipeline import to_basis  # noqa: E402

FPS, SECONDS, SPEED, CYCLE = 30, 6.0, 0.9, 1.0
STANCE = 0.6
HIP_Z, ANKLE_Z = 0.90, 0.08

# name: (parent, head, tail). Z-up, facing -Y, left is +X.
BONES = {
    "Hips": (None, (0, 0, 0.98), (0, 0, 1.13)),
    "Spine": ("Hips", (0, 0, 1.13), (0, 0, 1.53)),
    "Head": ("Spine", (0, 0, 1.53), (0, 0, 1.78)),
    "LeftArm": ("Spine", (0.2, 0, 1.48), (0.2, 0, 0.93)),
    "RightArm": ("Spine", (-0.2, 0, 1.48), (-0.2, 0, 0.93)),
}
for side, x in (("Left", 0.1), ("Right", -0.1)):
    BONES[side + "UpLeg"] = ("Hips", (x, 0, 0.98), (x, 0, 0.52))
    BONES[side + "Leg"] = (side + "UpLeg", (x, 0, 0.52), (x, 0, ANKLE_Z))
    BONES[side + "Foot"] = (side + "Leg", (x, 0, ANKLE_Z), (x, -0.15, 0.02))
    BONES[side + "ToeBase"] = (side + "Foot", (x, -0.15, 0.02), (x, -0.22, 0.02))


def build_armature():
    data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in BONES.items():
        eb = data.edit_bones.new(name)
        eb.head, eb.tail = head, tail
        if parent:
            eb.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def rot_x(a):
    return X.axis_angle(np.broadcast_to(np.array([1.0, 0, 0]), a.shape + (3,)), a)


def clean_walk(names, parents, rest):
    F = int(FPS * SECONDS)
    t = np.arange(F) / FPS
    idx = {n: i for i, n in enumerate(names)}
    rest_local = np.array([rest[j] if p < 0 else np.linalg.inv(rest[p]) @ rest[j] for j, p in enumerate(parents)])
    G = np.tile(rest[None], (F, 1, 1, 1))

    hips = np.stack([np.zeros(F), -SPEED * t, HIP_Z + 0.015 * np.cos(4 * np.pi * t / CYCLE)], -1)
    G[:, idx["Hips"], :3, 3] = hips
    swing = 0.4 * np.sin(2 * np.pi * t / CYCLE)

    def local_pose(name, angle):
        B = np.tile(np.eye(4), (F, 1, 1))
        B[:, :3, :3] = rot_x(angle)
        j = idx[name]
        G[:, j] = G[:, parents[j]] @ rest_local[j] @ B

    local_pose("Spine", np.zeros(F))
    local_pose("Head", np.zeros(F))
    local_pose("LeftArm", swing)
    local_pose("RightArm", -swing)

    for side, x, phase in (("Left", 0.1, 0.0), ("Right", -0.1, 0.5)):
        th, ca, ft, toe = (idx[side + n] for n in ("UpLeg", "Leg", "Foot", "ToeBase"))
        l1 = np.linalg.norm(rest[ca, :3, 3] - rest[th, :3, 3])
        l2 = np.linalg.norm(rest[ft, :3, 3] - rest[ca, :3, 3])
        c = t / CYCLE + phase
        n, u = np.floor(c), c - np.floor(c)
        plant = lambda k: -SPEED * (k + STANCE / 2 - phase) * CYCLE
        s = np.clip((u - STANCE) / (1 - STANCE), 0, 1)
        ease = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        ay = plant(n) + (plant(n + 1) - plant(n)) * ease
        az = ANKLE_Z + 0.12 * np.sin(np.pi * s) ** 2
        hip = hips + np.array([x, 0, 0])
        d = np.stack([ay - hip[:, 1], az - hip[:, 2]], -1)
        dist = np.minimum(np.linalg.norm(d, axis=-1), (l1 + l2) * 0.999)
        along = X.normalize(d)
        perp = np.stack([along[:, 1], -along[:, 0]], -1)  # points forward (-Y)
        a = (l1 ** 2 - l2 ** 2 + dist ** 2) / (2 * dist)
        knee = hip[:, 1:] + along * a[:, None] + perp * np.sqrt(np.maximum(l1 ** 2 - a ** 2, 0))[:, None]
        ankle = hip[:, 1:] + along * dist[:, None]

        def aim(j, head_yz, dir_yz, extra=0.0):
            rdir = rest[j, :3, 1]  # bone Y axis = bone direction
            ang = np.arctan2(dir_yz[:, 1], dir_yz[:, 0]) - np.arctan2(rdir[2], rdir[1]) + extra
            G[:, j, :3, :3] = rot_x(ang) @ rest[j, :3, :3]
            G[:, j, :3, 3] = np.stack([np.full(F, x), head_yz[:, 0], head_yz[:, 1]], -1)

        aim(th, hip[:, 1:], knee - hip[:, 1:])
        aim(ca, knee, ankle - knee)
        foot_dir = np.tile(rest[ft, 1:3, 1], (F, 1))
        aim(ft, ankle, foot_dir, extra=-0.25 * np.sin(np.pi * s) ** 2)
        G[:, toe] = G[:, ft] @ rest_local[toe]
    return G


def damage(G, names, parents, rng):
    """Add the artefacts typical of monocular video capture."""
    F, J = G.shape[:2]
    t = np.arange(F) / FPS
    L = X.to_local(G, parents)
    tr, R, s = X.decompose(L)
    deg = np.pi / 180

    def wobble(shape, amp):
        f = rng.uniform(0.3, 1.2, shape)
        ph = rng.uniform(0, 2 * np.pi, shape)
        return amp * np.sin(2 * np.pi * f * t.reshape(-1, *[1] * len(shape)) + ph)

    # Levels chosen to match a real monocular capture: about 15 m/s^2 of joint
    # jitter and planted feet creeping at roughly 0.1 m/s.
    rv = rng.normal(0, 0.45 * deg, (F, J, 3))         # per-frame jitter
    legs = [j for j, n in enumerate(names) if "Leg" in n or "Foot" in n]
    rv[:, legs] += wobble((len(legs), 3), 0.8 * deg)  # slow drift -> foot sliding / floating
    for _ in range(4):                                # pops
        rv[rng.integers(5, F - 5), rng.integers(1, J)] += rng.normal(0, 25 * deg, 3)
    ang = np.linalg.norm(rv, axis=-1)
    R = R @ X.axis_angle(rv / np.maximum(ang, 1e-12)[..., None], ang)
    root = parents.index(-1)
    tr[:, root] += rng.normal(0, 0.002, (F, 3)) + wobble((3,), 0.008)
    return X.fk(X.compose(tr, R, s), parents)


def main():
    out_dir = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
    os.makedirs(out_dir, exist_ok=True)
    bio.reset_scene()
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = FPS, 1.0
    arm = build_armature()
    bones = sorted(arm.data.bones, key=lambda b: len(b.parent_recursive))
    names = [b.name for b in bones]
    parents = [names.index(b.parent.name) if b.parent else -1 for b in bones]
    rest = np.array([np.array(b.matrix_local) for b in bones])

    clean = clean_walk(names, parents, rest)
    noisy = damage(clean, names, parents, np.random.default_rng(7))
    np.savez(os.path.join(out_dir, "truth.npz"), names=np.array(names), world=clean[..., :3, 3])
    loc, quat, scale = to_basis(X.to_local(noisy, parents), rest, parents)
    bio.write_anim(arm, names, loc, quat, scale, 1)
    err = bio.check_applied(arm, names, noisy, 1)
    bio.export_fbx(os.path.join(out_dir, "noisy.fbx"))
    print(f"[refine] test clip written to {out_dir} ({len(names)} bones, {clean.shape[0]} frames, apply error {err:.2g})")


main()
