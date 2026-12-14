"""Runs the physics pass (core/physics.py) in a Python that has MuJoCo."""
import os
import subprocess
import tempfile

import numpy as np
from . import xform as X
from . import feet as Ft
from . import hands as Hn
from .smoothnet import find_torch_python

DEFAULTS = dict(assist=1.0, stiffness=20.0, substeps=16, passes=1)
_FACE = ("jaw", "eye", "tongue", "teeth", "brow", "lid", "lip", "cheek", "nose", "ear")


def kinematic_bones(names):
    """Bones too small to simulate: fingers and face. They keep their captured local motion."""
    return np.array([Hn._finger_of(n) is not None or any(t in n.split(":")[-1].lower() for t in _FACE)
                     for n in names])


def apply(L, data, parents, cfg, log=print, **opts):
    """Local matrices in, local matrices out. Raises RuntimeError with the reason if it cannot run."""
    py = find_torch_python("mujoco")
    if py is None:
        raise RuntimeError("no helper Python found; set MOCAP_REFINE_PYTHON to one that has mujoco")
    o = {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None}}
    names = [str(n) for n in data["names"]]
    fps = float(data["fps"])
    pose = X.fk(L, parents)
    extra = {}
    legs = Ft.find_legs(names, parents, cfg.get("left_foot"), cfg.get("right_foot"))
    if legs:
        info = Ft.detect(X.world_points(pose, data["obj"]), legs, fps, cfg)
        sides = [info["sides"][s] for s in legs]
        extra = dict(legs=np.array([[l["foot"], -1 if l["toe"] is None else l["toe"]] for l in legs.values()]),
                     contact=np.array([s["contact"] for s in sides]),
                     flat=np.array([s["contact"] & ~s["toe_pivot"] for s in sides]),
                     ground_ankle=info["ground_ankle"], ground_toe=info["ground_toe"])
    else:
        log("physics: no foot bones recognised, the floor is guessed from the lowest joints")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "physics.py")
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "in.npz"), os.path.join(d, "out.npz")
        np.savez(a, names=np.array(names), parents=np.array(parents), pose=pose, obj=data["obj"], fps=fps,
                 skip=kinematic_bones(names), **extra)
        r = subprocess.run([py, script, a, b, "--assist", str(o["assist"]), "--stiffness", str(o["stiffness"]),
                            "--substeps", str(o["substeps"]), "--passes", str(o["passes"])],
                           capture_output=True, text=True)
        if r.returncode != 0:
            lines = (r.stderr or r.stdout).strip().splitlines()
            raise RuntimeError(lines[-1] if lines else "physics helper failed")
        for line in r.stdout.splitlines():
            if line.startswith("physics: "):
                log(line)
        with np.load(b, allow_pickle=False) as z:
            out = z["pose"]
            stats = {k[5:]: float(z[k]) for k in z.files if k.startswith("stat_")}
    return X.to_local(out, parents), stats
