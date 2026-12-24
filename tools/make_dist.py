"""Builds the folder that is handed to other people: python tools/make_dist.py [--out DIR] [--torch] [--package]

The folder runs on a PC that has neither Python nor Blender installed:

    Lissom Motion Refine v<version>/
        Lissom Motion Refine.exe  start here
        app/               the program (a copy of this project's code and models)
        python/            a small Python with numpy, tkinter, OpenGL, Pillow and MuJoCo
        blender/           Blender, used in the background to read and write FBX

Everything is copied from this machine (the conda environment that runs the program here, and
the installed Blender); nothing is downloaded. To update a copy that is already out there, replace
its app/ folder: python/ and blender/ only change when a library does.

--package also writes, next to the folder, the two files that are published: a zip of the folder and
a setup program (Lissom.Motion.Refine.v<version>.Setup.exe) that installs it with shortcuts and an
uninstaller. The .exe files are compiled from tools/*.cs with the C# compiler that is part of Windows.

--torch also copies PyTorch (several GB). Without it the AI filter runs in numpy on the CPU and the
motion prior is unavailable.
"""
import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = ["gui.py", "bar_icons.py", "refine.py", "cli.py", "blender_entry.py", "motion_entry.py", "blender_io.py", "glview.py", "history.py", "body.py", "mannequin.py", "studio_link.py", "theme.py", "icon.ico", "VERSION"]
APP_DIRS = ["core", "tools"]
# conda packages that make up a working Python with tkinter
CONDA = ["python", "tk", "libffi", "openssl", "libsqlite", "bzip2", "liblzma", "libzlib", "libexpat",
         "vc14_runtime", "vcomp14", "ucrt"]
SITE = ["numpy", "glfw", "OpenGL", "PIL", "mujoco", "absl", "etils", "typing_extensions.py"]
SITE_TORCH = ["torch", "functorch", "torchgen", "sympy", "mpmath", "networkx", "jinja2", "markupsafe", "filelock",
              "fsspec"]
SKIP_PY = ("Lib/test/", "Lib/idlelib/", "Lib/site-packages/", "Lib/ensurepip/", "Lib/lib2to3/", "Lib/turtledemo/",
           "include/", "libs/", "Tools/", "conda-meta/", "Scripts/", "share/", "Library/include/", "Library/share/",
           "Library/lib/pkgconfig/", "Library/lib/cmake/", "Library/ssl/", "Library/etc/", "Menu/")
# build-time settings that conda fills with the install path of the PC that made the package
BUILD_ONLY = ("Config.sh", "c_rehash.pl")
SKIP_BLENDER = ("blender.pdb",)  # debug symbols. cycles_kernel_oneapi_aot.dll must stay: blender.exe does not start without it
CSC = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe")
README = """Lissom Motion Refine v{version}

Start: double-click "Lissom Motion Refine.exe". Nothing else needs to be installed.
       Do not run it from inside a zip file: unpack the whole folder first.

Folders
  app      the program itself (to update, replace only this folder)
  python   the Python that runs the program
  blender  Blender, used to read and write FBX files (no window appears)

Requirements: Windows 10/11 64-bit, a graphics card that supports OpenGL 3.3 or later
{torch}
Licences
  Lissom Motion Refine: GPL-3.0-or-later (LICENSE, THIRD_PARTY_NOTICES.md)
  Blender: GPL (blender/license, blender/copyright.txt)
  Python:  PSF License (python/LICENSE_PYTHON.txt)
  Other libraries: the *.dist-info folders under python/Lib/site-packages
"""


def size_mb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


def copy_python(env, dst, torch):
    meta = os.path.join(env, "conda-meta")
    n = 0
    for name in CONDA:
        found = [p for p in glob.glob(os.path.join(meta, name + "-*.json"))
                 if json.load(open(p, encoding="utf-8"))["name"] == name]
        if not found:
            sys.exit(f"conda package '{name}' is not in {env}")
        for rel in json.load(open(found[0], encoding="utf-8"))["files"]:
            rel = rel.replace("\\", "/")
            if rel.endswith((".pdb", ".pyc", ".lib", ".h") + BUILD_ONLY) or any(rel.startswith(s) for s in SKIP_PY):
                continue
            src = os.path.join(env, rel)
            if os.path.isfile(src):
                out = os.path.join(dst, rel)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copy2(src, out)
                n += 1
    site, out_site = os.path.join(env, "Lib", "site-packages"), os.path.join(dst, "Lib", "site-packages")
    os.makedirs(out_site, exist_ok=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "tests", "test", "*.pdb", "*.lib")
    for name in SITE + (SITE_TORCH if torch else []):
        src = os.path.join(site, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(out_site, name), ignore=skip)
        elif os.path.isfile(src):
            shutil.copy2(src, out_site)
        else:
            sys.exit(f"'{name}' is not installed in {env}")
    # licences and version records of what was copied
    wanted = {"numpy", "glfw", "pyopengl", "pillow", "mujoco", "absl_py", "etils"} | ({"torch"} if torch else set())
    for d in glob.glob(os.path.join(site, "*.dist-info")):
        if os.path.basename(d).split("-")[0].lower() in wanted:
            shutil.copytree(d, os.path.join(out_site, os.path.basename(d)))
    return n


def compile_cs(source, out, version):
    """Compiles tools/<source> into the Windows program out, with the program's icon."""
    tools = os.path.join(HERE, "tools")
    code = open(os.path.join(tools, source), encoding="utf-8").read().replace("@VERSION@", version)
    out = os.path.abspath(out)  # csc reads a path that starts with a slash as an option
    tmp = out + ".cs"
    with open(tmp, "w", encoding="utf-8-sig") as f:
        f.write(code)
    try:
        r = subprocess.run([CSC, "/nologo", "/target:winexe", "/optimize+", "/platform:anycpu", "/out:" + out,
                            "/win32icon:" + os.path.join(HERE, "icon.ico"),
                            "/win32manifest:" + os.path.join(tools, "app.manifest"),
                            "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.IO.Compression.dll",
                            "/r:Microsoft.CSharp.dll", tmp], capture_output=True, text=True,
                           encoding="mbcs", errors="replace")
    finally:
        os.remove(tmp)
    if r.returncode:
        sys.exit(f"{source} did not compile:\n{r.stdout}{r.stderr}")


def package(dist, version):
    """Writes the zip of the folder and the setup program next to it; returns their paths."""
    base = os.path.join(os.path.dirname(dist), f"Lissom.Motion.Refine.v{version}")
    zip_path, setup = base + ".win64.zip", base + ".Setup.exe"
    top = os.path.basename(dist)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d, _, fs in os.walk(dist):
            for f in fs:
                p = os.path.join(d, f)
                z.write(p, top + "/" + os.path.relpath(p, dist).replace("\\", "/"))
    compile_cs("installer.cs", setup, version)
    # the setup program finds the zip by the 16 bytes at its own end (see installer.cs)
    with open(setup, "ab") as out, open(zip_path, "rb") as z:
        shutil.copyfileobj(z, out, 1 << 20)
        out.write(struct.pack("<q", os.path.getsize(zip_path)) + b"LISSOMPK")
    return zip_path, setup


def home_paths(folder):
    """Files under folder that mention this PC's user folder; a published package must have none."""
    user = os.path.basename(os.path.expanduser("~")).lower().encode()
    hits = []
    for d, _, fs in os.walk(folder):
        for f in fs:
            p = os.path.join(d, f)
            with open(p, "rb") as h:
                if user in h.read().lower():
                    hits.append(os.path.relpath(p, folder))
    return hits


def copy_blender(src, dst):
    def skip(folder, names):
        rel = os.path.relpath(folder, src).replace("\\", "/")
        out = [n for n in names if n in SKIP_BLENDER or n.endswith(".pdb") or n == "__pycache__"]
        if rel.endswith("scripts/addons/cycles"):
            out.append("lib")  # GPU render kernels, 340 MB; rendering is not used
        return out
    shutil.copytree(src, dst, ignore=skip)


def main():
    sys.path.insert(0, HERE)
    import refine
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "Release"))
    ap.add_argument("--torch", action="store_true", help="also pack PyTorch (several GB)")
    ap.add_argument("--no-models", action="store_true",
                    help="leave out the third-party network weights (for a package that is published)")
    ap.add_argument("--app-only", action="store_true", help="only refresh app/ in an existing folder")
    ap.add_argument("--package", action="store_true", help="also write the zip and the setup program")
    a = ap.parse_args()

    version = open(os.path.join(HERE, "VERSION"), encoding="utf-8").read().strip()
    dist = os.path.join(a.out, f"Lissom Motion Refine v{version}")
    env = sys.prefix
    blender = os.environ.get("BLENDER_EXE") or refine.find_blender()
    if not blender:
        sys.exit("Blender not found")
    if a.app_only and not os.path.isdir(dist):
        sys.exit(f"{dist} does not exist yet; run without --app-only first")
    if not a.app_only and os.path.exists(dist):
        sys.exit(f"{dist} already exists. Delete it, or raise the number in VERSION, or use --app-only.")

    app = os.path.join(dist, "app")
    if os.path.isdir(app):
        shutil.rmtree(app)
    os.makedirs(app)
    for f in APP:
        shutil.copy2(os.path.join(HERE, f), app)
    for d in APP_DIRS:
        shutil.copytree(os.path.join(HERE, d), os.path.join(app, d), ignore=shutil.ignore_patterns("__pycache__"))
    # The .pth files are the originals the .npz weights were converted from; the motion prior needs torch.
    skip = ["*.pth.tar"] + ([] if a.torch else ["humor"]) + (["*.npz", "*.pth", "humor"] if a.no_models else [])
    shutil.copytree(os.path.join(HERE, "models"), os.path.join(app, "models"), ignore=shutil.ignore_patterns(*skip))
    print(f"app      {size_mb(app):7.0f} MB")

    if not a.app_only:
        copy_python(env, os.path.join(dist, "python"), a.torch)
        for libs in glob.glob(os.path.join(env, "Lib", "site-packages", "*.libs")):  # DLLs of packages from pip (numpy.libs)
            shutil.copytree(libs, os.path.join(dist, "python", "Lib", "site-packages", os.path.basename(libs)))
        print(f"python   {size_mb(os.path.join(dist, 'python')):7.0f} MB  (from {env})")
        copy_blender(os.path.dirname(blender), os.path.join(dist, "blender"))
        print(f"blender  {size_mb(os.path.join(dist, 'blender')):7.0f} MB  (from {os.path.dirname(blender)})")
    compile_cs("launcher.cs", os.path.join(dist, "Lissom Motion Refine.exe"), version)
    note = "" if a.torch else ("\nThis package does not include PyTorch. The AI filter runs on the CPU and is slow,\n"
                               "and the motion prior is not available (it is skipped).\n")
    if a.no_models:
        note = ("\nThis package does not include the optional network weights. Without them the AI filter\n"
                "uses the classic filter and the motion prior is skipped. See app/models/README.md.\n")
    with open(os.path.join(dist, "README.txt"), "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write(README.format(version=version, torch=note))
    for f in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(os.path.join(HERE, f), dist)
    hits = [h for sub in ("app", "python") for h in home_paths(os.path.join(dist, sub))]
    exe = open(os.path.join(dist, "Lissom Motion Refine.exe"), "rb").read().lower()
    if os.path.basename(os.path.expanduser("~")).lower().encode() in exe:
        hits.append("Lissom Motion Refine.exe")
    if hits:
        sys.exit("these files contain this PC's user folder name, remove them before publishing:\n  " + "\n  ".join(hits))
    print(f"total    {size_mb(dist):7.0f} MB  -> {dist}")
    if a.package:
        for p in package(dist, version):
            print(f"         {os.path.getsize(p) / 1e6:7.0f} MB  -> {p}")


if __name__ == "__main__":
    main()
