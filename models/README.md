# Optional models

Lissom Motion Refine works without anything in this folder. Two extra steps use network weights
published by their authors. The weights are **not part of this repository**: their code is
openly licensed, but the weights were trained on research datasets and no licence is stated
for the weight files themselves. Get them from the authors and check that their terms and the
terms of the training data fit your use.

Without the files, **AI filter** falls back to the classic filter and **Motion prior** is
skipped; the log says so.

## AI filter: SmoothNet

Zeng et al., "SmoothNet: A Plug-and-Play Network for Refining Human Poses in Videos", ECCV 2022.
Code (Apache-2.0) and links to the checkpoints: https://github.com/cure-lab/SmoothNet

1. Download the 32-frame checkpoints for Human3.6M (FCN) and 3DPW (SPIN) into `models/smoothnet/`.
2. Convert each one to a plain `.npz` next to it (needs a Python with PyTorch):

       python tools/convert_smoothnet.py models/smoothnet/h36m_fcn_3D_32.pth.tar

Expected files:

    models/smoothnet/h36m_fcn_3D_32.npz
    models/smoothnet/pw3d_spin_3D_32.npz

## Motion prior: HuMoR

Rempe et al., "HuMoR: 3D Human Motion Model for Robust Pose Estimation", ICCV 2021.
Code (MIT) and the checkpoint download script: https://github.com/davrempe/humor

Unpack the authors' `checkpoints.zip` so that this file exists:

    models/humor/checkpoints/humor/best_model.pth

The motion prior also needs PyTorch and only runs on SMPL-type skeletons at 30 fps.
