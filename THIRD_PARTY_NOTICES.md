# Third-party notices

Lissom Motion Refine is licensed under the GNU General Public License, version 3 or later (see LICENSE).
It uses or builds on the following work.

## Methods re-implemented in this repository

- **SmoothNet** (`core/smoothnet.py`): the network of Zeng et al., "SmoothNet: A Plug-and-Play
  Network for Refining Human Poses in Videos", ECCV 2022, rewritten in numpy.
  Original code: https://github.com/cure-lab/SmoothNet, Copyright 2022 SmoothNet Authors,
  Apache License 2.0.
- **HuMoR** (`core/humor.py`): the motion model of Rempe et al., "HuMoR: 3D Human Motion Model
  for Robust Pose Estimation", ICCV 2021, rebuilt to load the authors' weights.
  Original code: https://github.com/davrempe/humor, Copyright (c) 2021 Davis Rempe, MIT License.

The weights of both networks are not included; see models/README.md.

- **SMPL-X**: `body.py` shows the SMPL-X body when Vivo VideoMocap, with the model its user downloaded, is installed next
  to this program. The model has its own licence (https://smpl-x.is.tue.mpg.de), which does not allow passing it on:
  it is only read from there, never copied, packaged or exported.

## Software used at run time

| Software | Use | Licence |
| --- | --- | --- |
| Blender 3.6 | reading and writing FBX, glTF, BVH, Collada (run in the background) | GPL |
| Python 3.10 | runs the program | PSF License |
| NumPy | all numerics | BSD-3-Clause |
| MuJoCo | physics simulation step | Apache-2.0 |
| GLFW / pyGLFW | OpenGL context for the viewport | zlib / MIT |
| PyOpenGL | viewport drawing | BSD-3-Clause |
| Pillow | viewport image transfer, UI graphics | MIT-CMU (HPND) |
| Tcl/Tk (tkinter) | user interface | Tcl/Tk License |
| PyTorch (optional) | GPU for the AI filter, motion prior | BSD-3-Clause |

A built package (tools/make_dist.py) carries Blender and Python with their own licence files:
`blender/license`, `blender/copyright.txt`, `python/LICENSE_PYTHON.txt` and the `*.dist-info`
folders under `python/Lib/site-packages`.

The scripts that run inside Blender (`blender_entry.py`, `blender_io.py`, `tools/make_compare.py`,
`tools/make_test_fbx.py`) use Blender's Python API, which is why the project as a whole is
released under the GPL.
