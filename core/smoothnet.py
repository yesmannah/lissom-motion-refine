"""SmoothNet (Zeng et al., ECCV 2022) in numpy.

A learned temporal filter: every channel of the motion is passed, window by
window, through the same small fully connected network, which was trained to
turn the output of video pose estimators into the true motion. It looks at one
channel at a time, so it works on any skeleton.

Weights are the authors' checkpoints converted by tools/convert_smoothnet.py.
"""
import os
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "smoothnet")
MODELS = dict(h36m="h36m_fcn_3D_32.npz", pw3d="pw3d_spin_3D_32.npz")


def load(name):
    path = name if os.path.isfile(name) else os.path.join(MODEL_DIR, MODELS.get(name, name))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"SmoothNet weights not found: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _lrelu(x, slope):
    return np.maximum(x, slope * x)


def _forward_numpy(w, x):
    h = _lrelu(x @ w["encoder.0.weight"].T + w["encoder.0.bias"], 0.1)
    i = 0
    while f"res_blocks.{i}.linear1.weight" in w:
        p = f"res_blocks.{i}."
        y = _lrelu(h @ w[p + "linear1.weight"].T + w[p + "linear1.bias"], 0.2)
        y = _lrelu(y @ w[p + "linear2.weight"].T + w[p + "linear2.bias"], 0.2)
        h = h + y
        i += 1
    return h @ w["decoder.weight"].T + w["decoder.bias"]


def _forward_torch(torch, w, x):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    key = (id(w), dev)
    if _forward_torch.cache[0] != key:
        _forward_torch.cache = (key, {k: torch.from_numpy(v).to(dev) for k, v in w.items()})
    t = _forward_torch.cache[1]
    lrelu = torch.nn.functional.leaky_relu
    with torch.no_grad():
        h = lrelu(torch.from_numpy(x).to(dev) @ t["encoder.0.weight"].T + t["encoder.0.bias"], 0.1)
        i = 0
        while f"res_blocks.{i}.linear1.weight" in t:
            p = f"res_blocks.{i}."
            y = lrelu(h @ t[p + "linear1.weight"].T + t[p + "linear1.bias"], 0.2)
            y = lrelu(y @ t[p + "linear2.weight"].T + t[p + "linear2.bias"], 0.2)
            h = h + y
            i += 1
        return (h @ t["decoder.weight"].T + t["decoder.bias"]).cpu().numpy()


_forward_torch.cache = (None, None)


def forward(w, x):
    """x (N, window) float32 -> (N, window). Mirrors the reference model in eval mode.

    Uses PyTorch (and the GPU) when it can be imported, numpy otherwise.
    """
    try:
        import torch
    except ImportError:
        return _forward_numpy(w, x)
    return _forward_torch(torch, w, np.ascontiguousarray(x, dtype=np.float32))


def smooth(x, w, step=4, centre=False, batch=65536):
    """Filter x (F, C) along time. Overlapping windows are averaged, as in the reference code.

    centre removes each window's mean before the network and adds it back,
    for channels whose absolute value is arbitrary (a root position).
    """
    T = w["encoder.0.weight"].shape[1]
    F, C = x.shape
    if F < 4:
        return x
    # Odd reflection at both ends so the first and last frames sit in as many windows as the rest.
    pad = T
    idx = np.arange(-pad, F + pad)
    lo, hi = idx < 0, idx >= F
    ref = np.clip(np.where(lo, -idx, np.where(hi, 2 * (F - 1) - idx, idx)), 0, F - 1)
    xp = x[ref].astype(np.float32)
    xp[lo] = 2 * x[0] - xp[lo]
    xp[hi] = 2 * x[-1] - xp[hi]
    n = xp.shape[0]
    starts = np.arange(0, n - T + 1, step)
    if starts[-1] != n - T:
        starts = np.append(starts, n - T)
    acc = np.zeros((n, C), np.float32)
    cnt = np.zeros((n, 1), np.float32)
    per = max(1, batch // C)
    for b in range(0, len(starts), per):
        s = starts[b:b + per]
        win = xp[s[:, None] + np.arange(T)]              # (n, T, C)
        win = win.transpose(0, 2, 1).reshape(-1, T)      # (n*C, T)
        mean = win.mean(1, keepdims=True) if centre else 0.0
        out = forward(w, win - mean) + mean
        out = out.reshape(len(s), C, T).transpose(0, 2, 1)
        for j in range(T):  # window starts are distinct, so plain indexed adds are safe
            acc[s + j] += out[:, j]
            cnt[s + j] += 1.0
    return (acc / cnt)[pad:pad + F].astype(x.dtype)


def rot6d(R):
    """Rotation matrices (..., 3, 3) -> first two columns, (..., 6)."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def from_rot6d(d):
    a, b = d[..., :3], d[..., 3:]
    x = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    return np.stack([x, y, np.cross(x, y)], -1)


def smooth_at(x, w, fps, net_fps=None, **kw):
    """smooth(), with the clip resampled to the frame rate the network expects.

    The window is a fixed number of frames, so at a lower frame rate it spans
    more time and removes real motion along with the noise.
    """
    F = x.shape[0]
    if not net_fps or abs(net_fps - fps) < 1e-6 or F < 4:
        return smooth(x, w, **kw)
    n = int(round((F - 1) * net_fps / fps)) + 1
    src, dst = np.arange(F, dtype=float), np.linspace(0, F - 1, n)
    up = np.stack([np.interp(dst, src, x[:, c]) for c in range(x.shape[1])], 1)
    out = smooth(up, w, **kw)
    return np.stack([np.interp(src, dst, out[:, c]) for c in range(x.shape[1])], 1)


# --- running the network in another Python that has PyTorch ---------------

def find_torch_python(module="torch"):
    """A Python executable that can import `module`, or None."""
    import subprocess
    home = os.path.expanduser("~")
    exe = "python.exe" if os.name == "nt" else os.path.join("bin", "python")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # A packaged copy carries its own Python next to the program folder; it comes first so that the
    # program behaves the same on every machine.
    cands = [os.path.join(os.path.dirname(here), "python", exe), os.environ.get("MOCAP_REFINE_PYTHON")]
    # Lissom's own environment first; then Vivo VideoMocap's engine Python, which has PyTorch with CUDA.
    for name in ("lissom", "mocap"):
        for base in ("miniconda3", "anaconda3", "miniforge3"):
            cands.append(os.path.join(home, base, "envs", name, exe))
    workspace = os.path.dirname(os.path.dirname(here))
    for vivo in ("Vivo_VideoMocap", "Vivo-VideoMocap"):
        cands.append(os.path.join(workspace, vivo, "engine", "env", exe))
    for c in cands:
        if c and os.path.isfile(c):
            try:
                if subprocess.run([c, "-c", "import " + module], capture_output=True, timeout=120).returncode == 0:
                    return c
            except Exception:
                pass
    return None


def smooth_external(python, x, model, fps, net_fps, centre):
    """smooth_at() in a helper process. Returns (result, device name)."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "in.npy"), os.path.join(d, "out.npy")
        np.save(a, x)
        r = subprocess.run([python, os.path.abspath(__file__), a, b, model, str(fps), str(net_fps or 0), str(int(centre))],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("SmoothNet helper failed: " + (r.stderr or r.stdout)[-800:])
        return np.load(b), r.stdout.strip().splitlines()[-1]


if __name__ == "__main__":
    import sys
    a, b, model, fps, net_fps, centre = sys.argv[1:7]
    out = smooth_at(np.load(a), load(model), float(fps), float(net_fps), centre=bool(int(centre)))
    np.save(b, out)
    try:
        import torch
        print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "PyTorch on CPU")
    except ImportError:
        print("numpy")
