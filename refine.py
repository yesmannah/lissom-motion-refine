"""Launcher: python refine.py input.fbx [output.fbx] [options]

Runs the refinement inside a headless Blender, which handles the FBX files.
Set BLENDER_EXE to pick a specific Blender.
"""
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find_blender():
    # A packaged copy (see tools/make_dist.py) carries its own Blender next to the program folder.
    packed = os.path.join(os.path.dirname(HERE), "blender", "blender.exe")
    if os.path.isfile(packed):
        return packed
    exe = os.environ.get("BLENDER_EXE") or shutil.which("blender")
    if exe:
        return exe
    found = sorted(glob.glob(r"C:\Program Files\Blender Foundation\*\blender.exe"), reverse=True)
    return found[0] if found else None


def run_blender(script, args):
    blender = find_blender()
    if not blender:
        sys.exit("Blender not found. Install Blender or set BLENDER_EXE to blender.exe.")
    cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    tail = []
    for raw in proc.stdout:
        text = raw.rstrip()
        tail = (tail + [text])[-40:]
        if text.startswith("[refine]") or text.startswith("usage:") or text.startswith("refine.py"):
            print(text, flush=True)
    code = proc.wait()
    if code:
        print("\n".join(tail), file=sys.stderr)
    return code


if __name__ == "__main__":
    args = sys.argv[1:] or ["--help"]
    sys.exit(run_blender(os.path.join(HERE, "blender_entry.py"), args))
