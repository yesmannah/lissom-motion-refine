"""Runs the HuMoR motion prior (core/humor.py) in a Python that has PyTorch."""
import os
import subprocess
import tempfile

import numpy as np
from . import xform as X
from .smoothnet import find_torch_python

DEFAULTS = dict(iters=300, w_data=1.0, w_prior=1.0, w_defect=1.0, sigma=0.015, robust=0.0)


def apply(L, data, parents, log=print, **opts):
    """Local matrices in, local matrices out. Raises RuntimeError with the reason if it cannot run."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(os.path.dirname(here), "models", "humor", "checkpoints", "humor", "best_model.pth")):
        raise RuntimeError("HuMoR weights are not installed (see models/README.md)")
    py = find_torch_python()
    if py is None:
        raise RuntimeError("no Python with PyTorch found; set MOCAP_REFINE_PYTHON to one that has torch")
    o = {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None}}
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "humor.py")
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "in.npz"), os.path.join(d, "out.npz")
        np.savez(a, names=np.array([str(n) for n in data["names"]]), parents=np.array(parents),
                 rest=data["rest"], pose=X.fk(L, parents), obj=data["obj"], fps=float(data["fps"]))
        r = subprocess.run([py, script, a, b, "--iters", str(o["iters"]), "--w-data", str(o["w_data"]),
                            "--w-prior", str(o["w_prior"]), "--w-defect", str(o["w_defect"]),
                            "--sigma", str(o["sigma"]), "--robust", str(o["robust"])], capture_output=True, text=True)
        if r.returncode != 0:
            lines = (r.stderr or r.stdout).strip().splitlines()
            raise RuntimeError(lines[-1] if lines else "HuMoR helper failed")
        for line in r.stdout.splitlines():
            if line.startswith("humor: "):
                log("prior: HuMoR " + line[7:])
        with np.load(b, allow_pickle=False) as z:
            pose = z["pose"]
    return X.to_local(pose, parents)
