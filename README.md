# Lissom Motion Refine

A Windows desktop tool that cleans up motion-capture animation: it removes jitter and pops,
stops feet from sliding, and loosens frozen fingers, without stretching bones or inventing new
poses. Open a motion file, compare the original and the refined motion side by side, and export.

![Lissom Motion Refine](docs/screenshot.png)

## What it does

- **Remove pops**: single-frame spikes are detected and repaired.
- **Jitter removal**: temporal smoothing, with the strength adapted to how noisy the file is.
  Clean mocap is left almost untouched.
- **Lock feet**: feet in contact with the floor stay planted; sliding and floating are removed.
- **Loosen stiff fingers**: fingers the capture did not track get a natural, subtle motion.
- **Physics simulation** (optional, MuJoCo): for motion where the body rests on the floor.
- **AI filter** (optional, SmoothNet) and **Motion prior** (optional, HuMoR): see
  [models/README.md](models/README.md).
- A check after every run: bone lengths are kept as in the source, and the result is tested for
  new pops before it is shown.

The viewer has Maya-style navigation (Alt + mouse), split views, a hotbox on the space bar, a
timeline with foot contacts and the per-frame difference, and a range slider. Frame rate can be
reinterpreted or converted on load, and a frame range can be refined and exported on its own.

Reads `.fbx .bvh .glb .gltf .dae .blend`, writes `.fbx .bvh .glb .gltf .dae`.

## Download

Packaged builds are on the Releases page, in two forms:

- `Lissom.Motion.Refine.v<version>.Setup.exe` installs the program for your Windows account (no
  administrator rights), with a Start menu and desktop shortcut and an entry in "Installed apps".
- `Lissom.Motion.Refine.v<version>.win64.zip` needs no installation: unpack the whole folder and
  double-click `Lissom Motion Refine.exe`.

Both carry their own Python and Blender (about 900 MB on disk). The files are not code-signed, so
Windows SmartScreen asks once before it runs them: choose "More info", then "Run anyway".

Requirements: Windows 10/11 64-bit, a graphics card with OpenGL 3.3 or later.

## Run from source

1. Install [Blender 3.6](https://www.blender.org/download/lts/3-6/). It is used in the background
   to read and write the motion files. Set `BLENDER_EXE` if it is not in the default location.
2. Create a Python 3.10 environment named `lissom` (its own: Vivo VideoMocap's engine uses `mocap`).
   With Miniconda, `-c conda-forge --override-channels` avoids the Anaconda channels:

       conda create -n lissom -c conda-forge --override-channels python=3.10 tk
       conda activate lissom
       pip install -r requirements.txt

3. Start `Lissom Motion Refine.bat`, or:

       python gui.py [motion.fbx]

Without the window:

    python refine.py input.fbx output.fbx [options]
    python refine.py motion.npz output.npz [options]
    python refine.py --help

A `.npz` is a motion file in the skeleton-motion format shared with Vivo VideoMocap and the other Character
Studio tools (joint names and parents, rest and posed matrices, a Z-up world in metres, fps; see
`motion_entry.py`). It is refined without Blender, and only needs numpy.

A small synthetic test clip is in `test_data/noisy.fbx` (made by `tools/make_test_fbx.py`).

## Build a package

`Build Release.bat` (or `python tools/make_dist.py`) copies the program, the conda environment's
Python and the installed Blender into `../Release/Lissom Motion Refine v<VERSION>/`. Add `--no-models`
to leave the optional network weights out of a package you publish, and `--package` to also write
the zip and the setup program. The `.exe` files are compiled from `tools/launcher.cs` and
`tools/installer.cs` with the C# compiler that is part of Windows.

## Layout

| Path | Contents |
| --- | --- |
| `gui.py`, `theme.py`, `glview.py`, `mannequin.py` | the window, its look, the OpenGL viewport |
| `refine.py` | command-line launcher; starts Blender in the background (or, for a `.npz`, refines it directly) |
| `cli.py`, `motion_entry.py` | the command-line options; refining a motion `.npz` in the shared format |
| `blender_entry.py`, `blender_io.py` | the part that runs inside Blender: import, sampling, export |
| `core/` | the refinement pipeline in numpy (no Blender needed) |
| `tools/` | packaging, icon, test clip, weight conversion |

## Limitations

- Windows only.
- Tested on one machine and a small set of files. Unusual rigs (non-standard bone names, many
  extra bones) may need `--left-foot` / `--right-foot` or may not be recognised.
- One animated skeleton per file.
- The motion prior only runs on SMPL-type skeletons at 30 fps and needs PyTorch.
- "Compare in Blender" does not account for a changed frame rate or start frame number.
- There is no automated test suite yet.

## Licence

Copyright (C) 2026 yesmannah

Lissom Motion Refine is free software under the [GNU General Public License v3.0 or later](LICENSE).
Credits and the licences of what it builds on are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
