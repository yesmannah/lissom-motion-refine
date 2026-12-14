"""Motion-prior refinement with HuMoR (Rempe et al., ICCV 2021).

HuMoR is a conditional VAE trained on AMASS motion capture. Given the body
state at one frame it knows which states can plausibly follow. Here it is used
to pull a noisy clip towards motion the model finds plausible while staying
close to what was captured.

Needs PyTorch, so it runs in its own process (see pipeline.py), and a
skeleton with the SMPL family's 22 body joints. The network is rebuilt here
from the released weights; the body model file is not needed because joint
positions come from the clip's own skeleton.

    python core/humor.py in.npz out.npz [--iters N] ...

in.npz : names, parents, rest (J,4,4), pose (F,J,4,4) armature space, obj (F,4,4), fps
out.npz: pose (F,J,4,4), plus a few numbers describing the run
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(os.path.dirname(HERE), "models", "humor", "checkpoints", "humor", "best_model.pth")

# SMPL body joints in model order, by the names used in SMPL / SMPL-H / SMPL-X rigs.
SMPL_NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
              "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
              "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
              "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# The SMPL pelvis sits at this offset from the model's translation (template joint 0, metres).
J0 = (-0.0018, -0.2233, 0.0282)
FPS = 30.0
LATENT = 48
# Sizes of the state components, in the order the network takes them.
PARTS = [("trans", 3), ("trans_vel", 3), ("root_orient", 9), ("root_orient_vel", 3),
         ("pose_body", 189), ("joints", 66), ("joints_vel", 66)]
STATE = sum(n for _, n in PARTS)  # 339


class MLP(nn.Module):
    """Same layout as the reference: Linear, then (GroupNorm, ReLU, Linear) per further layer."""

    def __init__(self, sizes, skip_from=None):
        super().__init__()
        skip = 0 if skip_from is None else sizes[0] - skip_from
        layers = [nn.Linear(sizes[0], sizes[1])]
        for i in range(2, len(sizes)):
            layers += [nn.GroupNorm(16, sizes[i - 1]), nn.ReLU(), nn.Linear(sizes[i - 1] + skip, sizes[i])]
        self.net = nn.ModuleList(layers)
        self.skip_from = skip_from

    def forward(self, x):
        skip = None if self.skip_from is None else x[:, self.skip_from:]
        for i, layer in enumerate(self.net):
            if skip is not None and i > 0 and isinstance(layer, nn.Linear):
                x = torch.cat([x, skip], 1)
            x = layer(x)
        return x


class Humor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MLP([2 * STATE, 1024, 1024, 1024, 1024, 2 * LATENT])
        self.decoder = MLP([STATE + LATENT, 1024, 1024, 512, 216], skip_from=STATE)
        self.prior_net = MLP([STATE, 1024, 1024, 1024, 1024, 2 * LATENT])

    def prior(self, past):
        o = self.prior_net(past)
        return o[:, :LATENT], o[:, LATENT:]            # mean, log variance

    def posterior(self, past, nxt):
        o = self.encoder(torch.cat([past, nxt], 1))
        return o[:, :LATENT], o[:, LATENT:]

    def decode(self, z, past):
        """Next state predicted from `past` and latent z, in the frame of `past`. Returns a dict."""
        d = self.decoder(torch.cat([past, z], 1))
        out, i, o = {}, 0, 0
        for name, n in PARTS:
            cur = past[:, i:i + n]
            if name in ("root_orient", "pose_body"):
                k = n // 9
                delta = exp_so3(d[:, o:o + 3 * k].reshape(-1, k, 3))
                out[name] = (delta @ cur.reshape(-1, k, 3, 3)).reshape(-1, n)
                o += 3 * k
            else:
                out[name] = cur + d[:, o:o + n]
                o += n
            i += n
        out["contacts"] = d[:, o:]
        return out


def load_model(device):
    m = Humor()
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=True)  # tensors only, no code
    m.load_state_dict(ck["model"])
    return m.to(device).eval().requires_grad_(False)


# --- rotations -------------------------------------------------------------

def exp_so3(w):
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    th = torch.sqrt((w * w).sum(-1, keepdim=True) + 1e-12)
    k = w / th
    K = torch.zeros(w.shape[:-1] + (3, 3), dtype=w.dtype, device=w.device)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + s * K + (1 - c) * (K @ K)


def align_z(R):
    """Rotation about +z that turns the body's right side (-x of R) onto world +x. R (..., 3, 3)."""
    r = -R[..., :2, 0]
    r = r / (r.norm(dim=-1, keepdim=True) + 1e-8)
    c, s = r[..., 0], r[..., 1]
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([torch.stack([c, s, z], -1), torch.stack([-s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def central(x, h):
    """Central difference along axis 0; the two ends use their neighbour's value."""
    v = (x[2:] - x[:-2]) / (2 * h)
    return torch.cat([v[:1], v, v[-1:]], 0)


def ang_vel(R, h):
    w = central(R, h) @ R.transpose(-1, -2)
    return torch.stack([(w[..., 2, 1] - w[..., 1, 2]) / 2, (w[..., 0, 2] - w[..., 2, 0]) / 2,
                        (w[..., 1, 0] - w[..., 0, 1]) / 2], -1)


# --- the clip as SMPL-style parameters --------------------------------------

class Clip:
    """Conversion between armature-space pose matrices and SMPL-style parameters (world z-up, metres)."""

    def __init__(self, names, parents, rest, pose, obj):
        short = [n.split(":")[-1].lower() for n in names]
        missing = [n for n in SMPL_NAMES if n not in short]
        if missing:
            raise ValueError("skeleton is not SMPL-like, missing joints: " + ", ".join(missing))
        self.idx = [short.index(n) for n in SMPL_NAMES]
        self.parents = [int(p) for p in parents]
        self.rest, self.obj = rest, obj
        P = rest[self.idx, :3, 3]
        # Body frame of the rest pose: x = left, y = up, z = forward. SMPL's template stands along the
        # coordinate axes while its hip joints are not symmetric, so the frame is snapped to the
        # nearest armature axes instead of being built from the joints directly.
        def axis(v):
            a = np.zeros(3)
            k = int(np.argmax(np.abs(v)))
            a[k] = np.sign(v[k])
            return a
        x, y = axis(P[1] - P[2]), axis(P[15] - P[0])
        self.B = np.stack([x, y, np.cross(x, y)], 1)                 # body -> armature
        self.scale = float(np.linalg.norm(obj[0, :3, 0]))            # armature units -> metres
        self.W = obj[:, :3, :3] / self.scale                         # armature -> world rotation, per frame
        off = np.zeros((22, 3))
        for j in range(1, 22):
            off[j] = self.B.T @ (P[j] - P[SMPL_PARENTS[j]]) * self.scale
        self.offsets = off
        self.Rr = rest[self.idx, :3, :3] / np.linalg.norm(rest[self.idx, :3, :3], axis=-2, keepdims=True)
        self.pose = pose

    def to_smpl(self):
        G = self.pose[:, self.idx]
        Gr = G[..., :3, :3] / np.linalg.norm(G[..., :3, :3], axis=-2, keepdims=True)
        A = Gr @ np.swapaxes(self.Rr, -1, -2)                         # rest -> posed, armature space
        Ab = self.B.T @ A @ self.B                                   # the same in body axes
        root = self.W @ self.B @ Ab[:, 0]                            # body -> world
        body = np.stack([np.swapaxes(Ab[:, SMPL_PARENTS[j]], -1, -2) @ Ab[:, j] for j in range(1, 22)], 1)
        pelvis = (self.obj @ G[:, 0])[:, :3, 3]
        return pelvis - np.array(J0), root, body

    def from_smpl(self, trans, root, body):
        """New armature-space pose matrices; joints outside the SMPL body follow their parents."""
        F = trans.shape[0]
        Ab = [None] * 22
        Ab[0] = np.swapaxes(self.W @ self.B, -1, -2) @ root
        for j in range(1, 22):
            Ab[j] = Ab[SMPL_PARENTS[j]] @ body[:, j - 1]
        L = np.empty_like(self.pose)                                 # locals of the input clip
        for j, p in enumerate(self.parents):
            L[:, j] = self.pose[:, j] if p < 0 else np.linalg.inv(self.pose[:, p]) @ self.pose[:, j]
        out = np.empty_like(self.pose)
        where = {b: k for k, b in enumerate(self.idx)}
        pelvis_w = np.concatenate([trans + np.array(J0), np.ones((F, 1))], 1)
        pelvis_a = (np.linalg.inv(self.obj) @ pelvis_w[..., None])[:, :3, 0]
        for j, p in enumerate(self.parents):
            out[:, j] = L[:, j] if p < 0 else out[:, p] @ L[:, j]
            if j in where:
                k = where[j]
                sc = np.linalg.norm(self.pose[:, j, :3, :3], axis=-2, keepdims=True)
                out[:, j, :3, :3] = (self.B @ Ab[k] @ self.B.T @ self.Rr[k]) * sc
                if k == 0:
                    out[:, j, :3, 3] = pelvis_a
        return out


LEAVES = [10, 11, 15, 20, 21]  # toes, head, wrists: joints with no body joint below them


def fk(trans, root, body, offsets, tips=False):
    """World joint positions (F, 22, 3).

    With tips, three points 10 cm out along the axes of every leaf joint are appended, so that the
    orientation of the head, hands and feet shows up in the positions too.
    """
    G = [root]
    P = [trans + trans.new_tensor(J0)]
    for j in range(1, 22):
        p = SMPL_PARENTS[j]
        G.append(G[p] @ body[:, j - 1])
        P.append(P[p] + (G[p] @ offsets[j][:, None])[..., 0])
    if tips:
        for j in LEAVES:
            P += [P[j] + 0.1 * G[j][..., k] for k in range(3)]
    return torch.stack(P, 1)


def states(trans, root, body, offsets, h=1.0 / FPS):
    """(x_t in its own frame, x_{t+1} in the frame of t), each (F-1, 339), plus world joints."""
    J = fk(trans, root, body, offsets)
    tv, rv, jv = central(trans, h), ang_vel(root, h), central(J, h)
    j0 = trans.new_tensor([J0[0], J0[1], 0.0])
    Ra = align_z(root[:-1])
    org = torch.cat([trans[:-1, :2], torch.zeros_like(trans[:-1, :1])], 1)

    def view(s):  # frame s = t or t+1, expressed in the frame of t
        sl = slice(0, -1) if s == 0 else slice(1, None)
        rot = lambda v: (Ra @ v[..., None])[..., 0]
        jl = (Ra[:, None] @ (J[sl] - (org + j0)[:, None])[..., None])[..., 0] + j0
        return torch.cat([rot(trans[sl] - org), rot(tv[sl]), (Ra @ root[sl]).reshape(-1, 9), rot(rv[sl]),
                          body[sl].reshape(-1, 189), jl.reshape(-1, 66),
                          (Ra[:, None] @ jv[sl][..., None])[..., 0].reshape(-1, 66)], 1)

    return view(0), view(1), J


def split(x):
    out, i = {}, 0
    for name, n in PARTS:
        out[name] = x[:, i:i + n]
        i += n
    return out


# Typical size of each component's one-step change, used to put the defects on one scale.
SCALE = dict(trans=0.01, trans_vel=0.1, root_orient=0.02, root_orient_vel=0.2, pose_body=0.02,
             joints=0.01, joints_vel=0.1)


def defect(model, xa, xb, z):
    """How far the decoded next state is from the actual next state, per component (mean squares)."""
    pred = model.decode(z, xa)
    tgt = split(xb)
    return {k: (((pred[k] - tgt[k]) / SCALE[k]) ** 2).mean() for k, _ in PARTS}


def floor_height(J):
    """World height of the floor under the feet, HuMoR style: resting toe height minus 1 cm."""
    toes = J[:, [10, 11]]
    spd = np.linalg.norm(np.gradient(toes, axis=0), axis=-1) * FPS
    z = toes[..., 2][spd < 0.15]
    z = z if len(z) else toes[..., 2].ravel()
    low = z[z <= np.percentile(z, 50)]
    return float(np.median(low)) - 0.01


def refine(data, iters=300, w_data=1.0, w_prior=1.0, w_defect=1.0, sigma=0.015, lr=0.01, log=print, device=None,
           robust=0.0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fps = float(data["fps"])
    if abs(fps - FPS) > 0.5:
        raise ValueError(f"the motion prior works at {FPS:g} fps, this clip is {fps:g} fps")
    clip = Clip([str(n) for n in data["names"]], data["parents"], data["rest"], data["pose"], data["obj"])
    trans0, root0, body0 = clip.to_smpl()
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    off = T(clip.offsets)
    with torch.no_grad():
        J_obs = fk(T(trans0), T(root0), T(body0), off, tips=True)
    ground = floor_height(J_obs.cpu().numpy())
    trans_t, root_t, body_t = T(trans0), T(root0), T(body0)
    trans_t[:, 2] -= ground
    J_obs[..., 2] -= ground
    model = load_model(device)

    d_trans = torch.zeros_like(trans_t, requires_grad=True)
    d_root = torch.zeros(trans_t.shape[0], 3, device=device, requires_grad=True)
    d_body = torch.zeros(trans_t.shape[0], 21, 3, device=device, requires_grad=True)

    def current():
        return trans_t + d_trans, root_t @ exp_so3(d_root), body_t @ exp_so3(d_body)

    with torch.no_grad():
        xa, xb, _ = states(*current(), off)
        z0 = model.posterior(xa, xb)[0]
    z = z0.clone().requires_grad_(True)

    def energy():
        tr, ro, bo = current()
        xa, xb, _ = states(tr, ro, bo, off)
        J = fk(tr, ro, bo, off, tips=True)
        pm, plv = model.prior(xa)
        e_prior = ((z - pm) ** 2 / torch.exp(plv)).mean()
        parts = defect(model, xa, xb, z)
        e_def = sum(parts.values()) / len(parts)
        r2 = (((J - J_obs) / sigma) ** 2).sum(-1)
        if robust > 0:  # Geman-McClure: a joint far from its observation stops pulling
            r2 = r2 * robust ** 2 / (r2 + robust ** 2)
        e_data = r2.mean()
        return w_data * e_data + w_prior * e_prior + w_defect * e_def, dict(
            data=float(e_data), prior=float(e_prior), defect=float(e_def),
            moved_cm=float((J - J_obs).norm(dim=-1).mean() * 100))

    with torch.no_grad():
        _, first = energy()
    opt = torch.optim.Adam([d_trans, d_root, d_body, z], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
    for _ in range(iters):
        opt.zero_grad()
        e, _ = energy()
        e.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        _, last = energy()
        tr, ro, bo = current()
        tr = tr.clone()
        tr[:, 2] += ground
    log(f"prior {first['prior']:.3f} -> {last['prior']:.3f}, defect {first['defect']:.3f} -> {last['defect']:.3f}, "
        f"joints moved {last['moved_cm']:.2f} cm on average")
    pose = clip.from_smpl(tr.cpu().numpy().astype(np.float64), ro.cpu().numpy().astype(np.float64),
                          bo.cpu().numpy().astype(np.float64))
    return pose, dict(before=first, after=last, device=device if device == "cpu" else torch.cuda.get_device_name(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--w-data", type=float, default=1.0)
    ap.add_argument("--w-prior", type=float, default=1.0)
    ap.add_argument("--w-defect", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.015)
    ap.add_argument("--robust", type=float, default=0.0)
    a = ap.parse_args()
    with np.load(a.inp, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    pose, info = refine(data, a.iters, a.w_data, a.w_prior, a.w_defect, a.sigma, robust=a.robust, log=lambda m: print("humor: " + m))
    np.savez(a.out, pose=pose, info=json.dumps(info))
    print("INFO " + json.dumps(info))


if __name__ == "__main__":
    main()
