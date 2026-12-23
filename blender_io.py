"""FBX in and out through Blender. Runs inside Blender's Python only."""
import os

import bpy
import numpy as np


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_fbx(path):
    # anim_offset=0 keeps frame numbers equal to FBX time, so the exported
    # clip starts at the same time as the input instead of one frame later.
    bpy.ops.import_scene.fbx(filepath=path, anim_offset=0.0)


IMPORT_TYPES = (".fbx", ".bvh", ".glb", ".gltf", ".dae", ".blend")
EXPORT_TYPES = (".fbx", ".bvh", ".glb", ".gltf", ".dae")


def import_any(path):
    """Load a motion file of any type Blender can read into the empty scene."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        import_fbx(path)
    elif ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, update_scene_duration=True)
    elif ext in (".glb", ".gltf"):
        _import_timed(lambda: bpy.ops.import_scene.gltf(filepath=path))
    elif ext == ".dae":
        _import_timed(lambda: bpy.ops.wm.collada_import(filepath=path))
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    else:
        raise RuntimeError(f"unsupported file type {ext or '(none)'}; supported: " + ", ".join(IMPORT_TYPES))


def _import_timed(run, probe=240.0):
    """Import a format that stores key times in seconds and no frame rate.

    Blender would resample such a file to the scene's 24 fps. Instead the file
    is read once at a high rate to measure the spacing of its keys, and then
    again at the rate that puts every key on a whole frame.
    """
    def at(fps):
        reset_scene()
        r = bpy.context.scene.render
        r.fps, r.fps_base = int(round(fps)), 1.0
        run()

    at(probe)
    gaps = []
    for act in bpy.data.actions:
        for fc in act.fcurves:
            if len(fc.keyframe_points) > 2:
                x = np.array([k.co[0] for k in fc.keyframe_points])
                gaps.append(float(np.median(np.diff(x))))
                break
    gap = float(np.median(gaps)) if gaps else 0.0
    fps = probe / gap if gap > 0.5 else 30.0
    fps = min((24, 25, 30, 48, 50, 60, 90, 100, 120, 240), key=lambda f: abs(f - fps)) if gap > 0.5 else 30
    at(fps)


def set_fps(fps):
    """Scene frame rate, also one that is not a whole number (29.97)."""
    r = bpy.context.scene.render
    n = max(1, int(round(fps)))
    r.fps, r.fps_base = n, n / float(fps)


def move_keys(scale=1.0, shift=0.0):
    """Move every key of every animation in the file to frame * scale + shift.

    Everything is moved, not only the skeleton: the motion of the armature object, of other
    objects and of shape keys has to stay in step with the bones.
    """
    for act in bpy.data.actions:
        for fc in act.fcurves:
            n = len(fc.keyframe_points)
            if not n:
                continue
            buf = np.empty(2 * n)
            for attr in ("co", "handle_left", "handle_right"):
                fc.keyframe_points.foreach_get(attr, buf)
                buf[0::2] = buf[0::2] * scale + shift
                fc.keyframe_points.foreach_set(attr, buf)
            fc.update()
    scene = bpy.context.scene
    a, b = scene.frame_start * scale + shift, scene.frame_end * scale + shift
    scene.frame_start, scene.frame_end = int(np.floor(a + 1e-6)), int(np.ceil(b - 1e-6))


def retime(fps_as=None, fps_to=None):
    """Frame rate settings chosen for a file, applied right after it is read.

    fps_as: the file's keys are right but its frame rate is wrong; only the rate is replaced, so
            the motion plays faster or slower.
    fps_to: convert to another rate. The motion keeps its speed and length in seconds; the keys
            are spread out or squeezed, and sampling on whole frames afterwards resamples them.
    """
    r = bpy.context.scene.render
    if fps_as:
        set_fps(fps_as)
    if fps_to:
        k = float(fps_to) / (r.fps / r.fps_base)
        if abs(k - 1.0) > 1e-6:
            move_keys(scale=k)
        set_fps(fps_to)


def export_any(path, arm=None):
    """Write the scene in the format the file name asks for."""
    ext = os.path.splitext(path)[1].lower()
    scene = bpy.context.scene
    if ext == ".fbx":
        export_fbx(path)
    elif ext == ".bvh":
        if arm is None:
            raise RuntimeError("BVH needs an armature")
        for o in scene.objects:
            o.select_set(o == arm)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.export_anim.bvh(filepath=path, frame_start=scene.frame_start, frame_end=scene.frame_end)
    elif ext in (".glb", ".gltf"):
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB" if ext == ".glb" else "GLTF_SEPARATE",
                                  export_animations=True, export_frame_range=True, export_force_sampling=True)
    elif ext == ".dae":
        bpy.ops.wm.collada_export(filepath=path)
    else:
        raise RuntimeError(f"cannot export {ext or '(none)'}; supported: " + ", ".join(EXPORT_TYPES))


def pick_armature():
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    animated = [o for o in arms if o.animation_data and o.animation_data.action]
    pool = animated or arms
    return max(pool, key=lambda o: len(o.data.bones)) if pool else None


def extract(arm, progress=None):
    """Sample the armature's animation on every frame into plain arrays."""
    scene = bpy.context.scene
    act = arm.animation_data.action if arm.animation_data else None
    if act is None:
        raise RuntimeError("the armature has no animation")
    # an FBX stores times as whole ticks: frame 2 can come back as 1.9999999, which is not a frame of its own
    f0, f1 = int(np.floor(act.frame_range[0] + 0.01)), int(np.ceil(act.frame_range[1] - 0.01))
    bones = sorted(arm.data.bones, key=lambda b: len(b.parent_recursive))
    names = [b.name for b in bones]
    index = {n: i for i, n in enumerate(names)}
    parents = [index[b.parent.name] if b.parent else -1 for b in bones]
    rest = np.array([np.array(b.matrix_local) for b in bones])
    pbs = [arm.pose.bones[n] for n in names]
    F = f1 - f0 + 1
    pose = np.empty((F, len(names), 4, 4))
    obj = np.empty((F, 4, 4))
    for i in range(F):
        scene.frame_set(f0 + i)
        if progress and i % max(1, F // 25) == 0:
            progress(i / F)
        obj[i] = np.array(arm.matrix_world)
        for j, pb in enumerate(pbs):
            pose[i, j] = np.array(pb.matrix)
    fps = scene.render.fps / scene.render.fps_base
    return dict(names=names, parents=parents, rest=rest, pose=pose, obj=obj, fps=fps, frame_start=f0)


def extract_mesh(arm, names, max_verts=300000, influences=4):
    """The skinned meshes of the armature in their rest shape, for display.

    Returns None if there is nothing to show. Vertices and normals are in
    armature space; each vertex lists its strongest bones and their weights.
    """
    index = {n: i for i, n in enumerate(names)}
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and (
        o.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers))]
    if not meshes:
        return None
    was = arm.data.pose_position
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    to_arm = np.array(arm.matrix_world.inverted())
    V, N, T, I, W, base = [], [], [], [], [], 0
    try:
        for o in meshes:
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            n = len(me.vertices)
            if n == 0 or n != len(o.data.vertices):  # a modifier changed the topology: weights no longer match
                ev.to_mesh_clear()
                continue
            M = to_arm @ np.array(o.matrix_world)
            co = np.empty(n * 3, dtype=np.float32)
            no = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            me.vertices.foreach_get("normal", no)
            me.calc_loop_triangles()
            tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tri)
            ev.to_mesh_clear()
            group = {g.index: index[g.name] for g in o.vertex_groups if g.name in index}
            idx = np.zeros((n, influences), dtype=np.int32)
            wgt = np.zeros((n, influences), dtype=np.float32)
            parent_bone = index.get(o.parent_bone, 0) if o.parent == arm and o.parent_type == "BONE" else None
            for v in o.data.vertices:
                top = sorted(((g.weight, group[g.group]) for g in v.groups if g.group in group and g.weight > 0),
                             reverse=True)[:influences]
                for k, (w, b) in enumerate(top):
                    idx[v.index, k], wgt[v.index, k] = b, w
            if parent_bone is not None:
                idx[:, 0], wgt[:, 0] = parent_bone, 1.0
            total = wgt.sum(1, keepdims=True)
            wgt = np.where(total > 0, wgt / np.maximum(total, 1e-9), 0.0)
            V.append(co.reshape(n, 3) @ M[:3, :3].T + M[:3, 3])
            nrm = no.reshape(n, 3) @ np.linalg.inv(M[:3, :3])
            N.append(nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9))
            T.append(tri.reshape(-1, 3) + base)
            I.append(idx)
            W.append(wgt)
            base += n
    finally:
        arm.data.pose_position = was
        bpy.context.view_layer.update()
    if not V or base > max_verts:
        return None
    return dict(verts=np.concatenate(V).astype(np.float32), normals=np.concatenate(N).astype(np.float32),
                tris=np.concatenate(T).astype(np.int32), bone=np.concatenate(I), weight=np.concatenate(W))


def write_anim(arm, names, loc, quat, scale, frame_start):
    """Replace the armature's bone animation with one key per frame."""
    scene = bpy.context.scene
    if arm.animation_data is None:
        arm.animation_data_create()
    act = arm.animation_data.action
    if act is None:
        act = arm.animation_data.action = bpy.data.actions.new(arm.name + "_refined")
    for fc in [fc for fc in act.fcurves if fc.data_path.startswith("pose.bones[")]:
        act.fcurves.remove(fc)
    F = loc.shape[0]
    co = np.empty(2 * F)
    co[0::2] = np.arange(frame_start, frame_start + F)
    linear = [1] * F
    for j, name in enumerate(names):
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        base = pb.path_from_id()
        for prop, arr in (("location", loc[:, j]), ("rotation_quaternion", quat[:, j]), ("scale", scale[:, j])):
            for i in range(arr.shape[1]):
                fc = act.fcurves.new(f"{base}.{prop}", index=i, action_group=name)
                fc.keyframe_points.add(F)
                co[1::2] = arr[:, i]
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", linear)
                fc.update()
    scene.frame_start, scene.frame_end = frame_start, frame_start + F - 1


def check_applied(arm, names, pose, frame_start, samples=7):
    """Largest difference between what Blender now evaluates and what was asked for."""
    scene = bpy.context.scene
    err = 0.0
    for i in sorted(set(np.linspace(0, pose.shape[0] - 1, samples).astype(int))):
        scene.frame_set(frame_start + int(i))
        got = np.array([np.array(arm.pose.bones[n].matrix) for n in names])
        err = max(err, float(np.abs(got - pose[i]).max()))
    return err


class rest_pose_in_fbx:
    """While this is active, Blender's FBX writer stores the skeleton in its rest pose.

    It normally stores the pose of the current frame. A file without a mesh has no other record of the rest pose, so a
    program that opens it takes that frame (someone in the middle of a dance) for the character's T-pose.
    The animation is unaffected: it has been sampled before the objects are written.
    """

    def __enter__(self):
        self.module = None
        try:
            from io_scene_fbx import export_fbx_bin
            self.original = export_fbx_bin.fbx_objects_elements
        except (ImportError, AttributeError) as e:
            print("FBX rest pose: this Blender has another FBX writer, its own way is used:", e)
            return self

        def in_rest_pose(root, scene_data):
            arms = [o.data for o in bpy.context.scene.objects if o.type == "ARMATURE"]
            was = [a.pose_position for a in arms]
            for a in arms:
                a.pose_position = "REST"
            bpy.context.view_layer.update()
            try:
                return self.original(root, scene_data)
            finally:
                for a, p in zip(arms, was):
                    a.pose_position = p
                bpy.context.view_layer.update()

        self.module = export_fbx_bin
        export_fbx_bin.fbx_objects_elements = in_rest_pose
        return self

    def __exit__(self, *_):
        if self.module is not None:
            self.module.fbx_objects_elements = self.original
        return False


def export_fbx(path):
    with rest_pose_in_fbx():
        bpy.ops.export_scene.fbx(
            filepath=path, use_selection=False, add_leaf_bones=False,
            bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
            bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
