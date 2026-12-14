"""Turn a SmoothNet checkpoint (.pth.tar) into a plain .npz of weights.

    python tools/convert_smoothnet.py models/smoothnet/h36m_fcn_3D_32.pth.tar

Needs PyTorch, once. The refiner itself then runs the network in numpy, so
Blender's own Python is enough. Checkpoints come from the SmoothNet authors
(https://github.com/cure-lab/SmoothNet, research use).
"""
import os
import sys

import numpy as np
import torch

for path in sys.argv[1:]:
    # weights_only: read tensors only, never run code stored in the file
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arrays = {k: v.numpy().astype(np.float32) for k, v in ck["state_dict"].items()}
    out = path[:-len(".pth.tar")] + ".npz" if path.endswith(".pth.tar") else os.path.splitext(path)[0] + ".npz"
    np.savez(out, **arrays)
    print(f"{out}: {len(arrays)} arrays, window {arrays['encoder.0.weight'].shape[1]}")
