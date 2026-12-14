"""Put two or more versions of a clip side by side for review.

    blender -b --factory-startup --python tools/make_compare.py -- original.fbx refined.fbx out_dir [seconds]
    blender -b --factory-startup --python tools/make_compare.py -- out_dir seconds name LABEL=a.fbx LABEL=b.fbx ... [start=FRAME] [floor=HEIGHT] [render=0]

Writes <name>.blend (open it and press play) and <name>.mp4, a preview of
the stretch of the clip where the first character travels the most.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import blender_io as bio  # noqa: E402

GAP = 1.4  # metres between the two characters


def load(path, label, dx):
    before = set(bpy.context.scene.objects)
    bio.import_fbx(path)
    new = [o for o in bpy.context.scene.objects if o not in before]
    # Offset through a parent: the clip may animate the armature object itself.
    holder = bpy.data.objects.new(label, None)
    bpy.context.scene.collection.objects.link(holder)
    holder.location.x = dx
    for o in new:
        o.name = f"{label}_{o.name}"
        if o.parent is None:
            o.parent = holder
    return next(o for o in new if o.type == "ARMATURE")


def hip_bone(arm):
    for name in ("pelvis", "Hips", "hips", "mixamorig:Hips"):
        if name in arm.pose.bones:
            return name
    roots = [b for b in arm.pose.bones if b.parent is None]
    return (roots[0].children[0] if roots[0].children else roots[0]).name


def busiest_window(arm, bone, f0, f1, length):
    """Start frame of the `length`-frame window with the most hip travel."""
    scene = bpy.context.scene
    step = 10
    frames = list(range(f0, f1 + 1, step))
    pos = []
    for f in frames:
        scene.frame_set(f)
        pos.append(np.array(arm.matrix_world @ arm.pose.bones[bone].head))
    travel = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(pos), axis=0), axis=1))])
    n = max(1, length // step)
    if len(frames) <= n:
        return f0
    best = int(np.argmax(travel[n:] - travel[:-n]))
    return frames[best]


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    opts = {a.split("=", 1)[0]: float(a.split("=", 1)[1]) for a in args if a.split("=", 1)[0] in ("start", "floor", "render")}
    args = [a for a in args if a.split("=", 1)[0] not in opts]
    if any("=" in a for a in args):
        out_dir, seconds, name = os.path.abspath(args[0]), float(args[1]), args[2]
        clips = [(a.split("=", 1)[0], os.path.abspath(a.split("=", 1)[1])) for a in args[3:]]
    else:
        out_dir, name = os.path.abspath(args[2]), "compare"
        seconds = float(args[3]) if len(args) > 3 else 15.0
        clips = [("ORIGINAL", os.path.abspath(args[0])), ("REFINED", os.path.abspath(args[1]))]
    os.makedirs(out_dir, exist_ok=True)
    bio.reset_scene()
    scene = bpy.context.scene
    xs = [(i - (len(clips) - 1) / 2) * GAP for i in range(len(clips))]
    arms = [load(path, label.lower().replace(" ", "_"), x) for (label, path), x in zip(clips, xs)]
    a = arms[0]
    fps = scene.render.fps / scene.render.fps_base
    f0, f1 = (int(v) for v in a.animation_data.action.frame_range)
    bone = hip_bone(a)

    # A rig that follows the original's hips on the ground plane, midway between the two.
    rig = bpy.data.objects.new("follow", None)
    scene.collection.objects.link(rig)
    con = rig.constraints.new("COPY_LOCATION")
    con.target, con.subtarget, con.use_z = a, bone, False
    off = bpy.data.objects.new("centre", None)
    scene.collection.objects.link(off)
    off.parent, off.location = rig, (-xs[0], 0, 0)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 35
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    cam.parent, cam.location, cam.rotation_euler = off, (0, -max(6.5, (len(clips) * GAP + 1.2) * 35 / 36), 0.95), (np.pi / 2, 0, 0)
    scene.camera = cam

    for (text, _), x in zip(clips, xs):
        cu = bpy.data.curves.new(text, "FONT")
        cu.body, cu.size, cu.align_x = text, 0.16, "CENTER"
        ob = bpy.data.objects.new(text, cu)
        scene.collection.objects.link(ob)
        ob.parent, ob.location, ob.rotation_euler = off, (x, 0, 2.15), (np.pi / 2, 0, 0)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=60, y_subdivisions=60, size=30, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor.modifiers.new("wire", "WIREFRAME").thickness = 0.01
    if "floor" in opts:  # a solid floor at this height, to show what sinks into it
        bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, opts["floor"]))

    length = int(seconds * fps)
    start = int(opts["start"]) if "start" in opts else busiest_window(a, bone, f0, f1, length)
    scene.frame_start, scene.frame_end = f0, f1
    scene.frame_set(start)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, name + ".blend"), compress=True)
    if opts.get("render", 1) == 0:  # only the .blend, to open and scrub in Blender
        print(f"[refine] compare: scene written to {os.path.join(out_dir, name + '.blend')}")
        return

    scene.frame_start, scene.frame_end = start, min(f1, start + length - 1)
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    r.resolution_x, r.resolution_y, r.resolution_percentage = (1280, 720, 100) if len(clips) <= 2 else (1920, 1080, 100)
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_shadows = True
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec = "MPEG4", "H264"
    r.ffmpeg.constant_rate_factor = "MEDIUM"
    r.filepath = os.path.join(out_dir, name + ".mp4")
    bpy.ops.render.render(animation=True)
    # Stills for a quick look without playing the video.
    r.image_settings.file_format = "PNG"
    for i, f in enumerate(np.linspace(scene.frame_start, scene.frame_end, 3).astype(int)):
        scene.frame_set(int(f))
        r.filepath = os.path.join(out_dir, f"{name}_still_{i}.png" if name != "compare" else f"still_{i}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[refine] compare: frames {scene.frame_start}-{scene.frame_end} written to {out_dir}")


main()
