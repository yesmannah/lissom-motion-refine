"""Motion refine: viewport in the middle, timeline below, options on the right.

Start it with the .bat launcher or: python gui.py [input.fbx]
"""
import hashlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

import refine
import theme

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    VERSION = open(os.path.join(HERE, "VERSION"), encoding="utf-8").read().strip()
except OSError:
    VERSION = ""
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CACHE = os.path.join(tempfile.gettempdir(), "mocap_refine_cache")

BG, GRID, AXIS = "#26282c", "#3a3d43", "#555a63"
BEFORE, AFTER, TEXT, DIM = "#f0885c", "#5aa9ff", "#dddddd", "#8a8a8a"
EDGE_B, EDGE_A = "#7a3d22", "#1f4f85"
LAYOUTS = (("1", "Single"), ("2h", "2 Side by Side"), ("2v", "2 Stacked"), ("3l", "3 (Large Left)"),
           ("3t", "3 (Large Top)"), ("4", "4 Views"))
LAYOUT_RECTS = {"1": [(0, 0, 1, 1)], "2h": [(0, 0, .5, 1), (.5, 0, 1, 1)], "2v": [(0, 0, 1, .5), (0, .5, 1, 1)],
                "3l": [(0, 0, .5, 1), (.5, 0, 1, .5), (.5, .5, 1, 1)], "3t": [(0, 0, 1, .5), (0, .5, .5, 1), (.5, .5, 1, 1)],
                "4": [(0, 0, .5, .5), (.5, 0, 1, .5), (0, .5, .5, 1), (.5, .5, 1, 1)]}
VIEWS = (("persp", "Persp"), ("top", "Top"), ("bottom", "Bottom"), ("front", "Front"), ("back", "Back"), ("right", "Right"),
         ("left", "Left"))
VIEW_NAMES = dict(VIEWS)
VIEW_ANGLE = dict(top=(0, 90), bottom=(0, -90), front=(0, 0), back=(180, 0), right=(90, 0), left=(-90, 0))  # yaw, pitch
PANE_ACTIVE, PANE_EDGE = "#5b8fd6", "#141414"
ALT = 0x20000  # Alt held, in a Windows mouse event
MARKS = (("persp", "Persp", 0, -62), ("top", "Top", -96, 0), ("front", "Front", 0, 62), ("right", "Side", 96, 0))
HOT_BG, HOT_BTN, HOT_ON, HOLD_MS = "#1c1d20", "#31343a", "#4b8bff", 350
SKEL_COLOUR, SKEL_PLAIN = ("#ffd9c4", "#d6ecff"), "#ffe9a8"
MESH_COLOUR, MESH_PLAIN = ((0.90, 0.58, 0.44), (0.45, 0.66, 0.93)), (0.78, 0.78, 0.80)
TRAIL_COLOUR = ((0.94, 0.53, 0.36), (0.35, 0.66, 1.0))
TL_BG, TL_KEY, TL_CONTACT, TL_HEAD = "#16171a", "#4d525b", "#4fb477", "#ff5c5c"
IMPORT_TYPES = (".fbx", ".bvh", ".glb", ".gltf", ".dae", ".blend")
EXPORT_TYPES = (".fbx", ".bvh", ".glb", ".gltf", ".dae")
OPEN_FILTER = [("Motion files", " ".join("*" + e for e in IMPORT_TYPES)), ("All files", "*.*")]
SAVE_FILTER = [("FBX", "*.fbx"), ("glTF binary", "*.glb"), ("glTF", "*.gltf"), ("BVH (bones only)", "*.bvh"), ("Collada", "*.dae")]
SPEEDS = ("0.1x", "0.25x", "0.5x", "1x", "2x")
MODES = (("before", "Original"), ("after", "Refined"), ("side", "Side by Side"), ("over", "Overlay"))
FONT = "Segoe UI"

HELP = {
    "physics": "Use for motion where the body touches the floor (lying, kneeling). Changes the pose more (knees up to about 20°) and takes about a minute longer.",
    "ai": "Use for very jittery motion. Fast moves can get blurred; it is not applied to clean mocap.",
    "prior": "Pulls awkward poses toward natural human ones. Skipped unless the file has an SMPL skeleton at 30 fps.",
}


STEP_NAMES = dict(read="Reading file", sample="Reading frames", smooth="Removing jitter", smooth_ai="AI filter",
                  fingers="Refining fingers", prior="Motion prior", physics="Physics simulation", footlock="Locking feet",
                  guard="Checking for pops", mesh="Preparing display data", save="Finishing", write="Writing keyframes",
                  export="Saving file")


def flash(root):
    """Blink the taskbar button if the window is not in front."""
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        if ctypes.windll.user32.GetForegroundWindow() != hwnd:
            ctypes.windll.user32.FlashWindow(hwnd, True)
    except Exception:
        pass


def tip(widget, text):
    """A small label that appears under a widget while the pointer rests on it."""
    state = dict(job=None, win=None)

    def show():
        state["job"] = None
        win = state["win"] = tk.Toplevel(widget)
        win.wm_overrideredirect(True)
        win.attributes("-topmost", True)
        tk.Label(win, text=text, bg="#0f1011", fg="#e4e6ea", font=(FONT, 9), padx=8, pady=4,
                 highlightthickness=1, highlightbackground="#3f434a").pack()
        win.wm_geometry(f"+{widget.winfo_rootx()}+{widget.winfo_rooty() + widget.winfo_height() + 4}")

    def enter(e):
        leave(e)
        state["job"] = widget.after(450, show)

    def leave(e):
        if state["job"] is not None:
            widget.after_cancel(state["job"])
            state["job"] = None
        if state["win"] is not None:
            state["win"].destroy()
            state["win"] = None

    widget.bind("<Enter>", enter, add="+")
    for event in ("<Leave>", "<ButtonPress>", "<Destroy>"):
        widget.bind(event, leave, add="+")


def quiet_alt(root):
    """Stop Windows from jumping to the menu bar (and beeping) when Alt is used for the camera or Alt+V."""
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        user32.CallWindowProcW.restype = ctypes.c_ssize_t
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.GetParent.restype = wintypes.HWND
        hwnd = user32.GetParent(root.winfo_id())

        def proc(h, msg, wp, lp):
            if msg == 0x0112 and (wp & 0xFFF0) == 0xF100:  # WM_SYSCOMMAND, SC_KEYMENU
                return 0
            return user32.CallWindowProcW(root._alt_old, h, msg, wp, lp)

        root._alt_proc = proc_type(proc)  # keep it alive as long as the window
        root._alt_old = user32.SetWindowLongPtrW(hwnd, -4, ctypes.cast(root._alt_proc, ctypes.c_void_p))
        return True
    except Exception:
        return False


def enable_drop(widget, callback):
    """Let files be dragged from Explorer onto a widget (Windows). callback gets the list of paths."""
    try:
        import ctypes
        from ctypes import wintypes
        user32, shell32 = ctypes.windll.user32, ctypes.windll.shell32
        proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        user32.CallWindowProcW.restype = ctypes.c_ssize_t
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        shell32.DragQueryFileW.restype = wintypes.UINT
        shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.c_wchar_p, wintypes.UINT]
        shell32.DragFinish.argtypes = [ctypes.c_void_p]
        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        hwnd = widget.winfo_id()

        def proc(h, msg, wp, lp):
            if msg == 0x0233:  # WM_DROPFILES
                try:
                    files = []
                    for i in range(shell32.DragQueryFileW(wp, 0xFFFFFFFF, None, 0)):
                        buf = ctypes.create_unicode_buffer(shell32.DragQueryFileW(wp, i, None, 0) + 1)
                        shell32.DragQueryFileW(wp, i, buf, len(buf))
                        files.append(buf.value)
                    shell32.DragFinish(wp)
                    callback(files)  # must not touch Tk from here: only hand the paths over
                except Exception:
                    pass
                return 0
            return user32.CallWindowProcW(widget._drop_old, h, msg, wp, lp)

        widget._drop_proc = proc_type(proc)  # keep it alive as long as the widget
        widget._drop_old = user32.SetWindowLongPtrW(hwnd, -4, ctypes.cast(widget._drop_proc, ctypes.c_void_p))
        shell32.DragAcceptFiles(hwnd, True)
        return True
    except Exception:
        return False


class Clip:
    """Joint positions of a motion before and (optionally) after refinement, world space, Z up."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.P = [z["before"].astype(float), z["after"].astype(float)]
            self.parents = [int(p) for p in z["parents"]]
            self.names = [str(n) for n in z["names"]]
            self.fps = float(z["fps"])
            self.refined = bool(z["refined"]) if "refined" in z.files else True
            self.frame_start = int(z["frame_start"]) if "frame_start" in z.files else 0
            floor = float(z["floor"]) if "floor" in z.files else float("nan")
            self.contact = {str(s): c for s, c in zip(z["contact_sides"], z["contact"])} if "contact" in z.files else {}
            self.mesh, self.stand_in, rig = None, False, None
            if "rest" in z.files:
                rig = dict(obj=z["obj"].astype(np.float32), rest=z["rest"].astype(np.float64),
                           pose=[z["pose_before"], z["pose_after"]])
            if rig and "mesh_verts" in z.files:
                J_ = len(self.names)
                bone, weight = z["mesh_bone"].astype(np.int64), z["mesh_weight"].astype(np.float32)
                loose = weight.sum(1) <= 0  # vertices no bone moves follow the armature object
                bone[loose, 0], weight[loose, 0] = J_, 1.0
                self.mesh = dict(verts=z["mesh_verts"], normals=z["mesh_normals"], tris=z["mesh_tris"], bone=bone,
                                 weight=weight)
        self.F, J = self.P[0].shape[:2]
        kids = [[c for c, p in enumerate(self.parents) if p == j] for j in range(J)]
        # a root that never moves (a bone left at the origin) would draw a pole to the hips
        still = [j for j, p in enumerate(self.parents) if p < 0 and np.ptp(self.P[0][:, j], axis=0).max() < 1e-4]
        self.bones = [(p, j) for j, p in enumerate(self.parents) if p >= 0 and p not in still]
        used = sorted({j for b in self.bones for j in b})
        self.height = float(np.median(np.ptp(self.P[0][:, used, 2], axis=1))) or 1.0
        self.unit = self.height / 1.6  # about one metre
        self.floor = floor if np.isfinite(floor) else float(np.percentile(self.P[0][:, used, 2].min(1), 3))
        self.floor -= 0.03 * self.unit  # the toe joint sits a little above the sole
        hip = max(used, key=lambda j: len(kids[j]))
        self.centre = self.smooth(self.P[0][:, hip])
        self.diff = np.linalg.norm(self.P[1] - self.P[0], axis=-1)[:, used].mean(1) / self.unit * 100
        # limb thickness, so the figure reads as a body and not as wires
        trunk = set()
        bone_len = [0.0 if p < 0 else float(np.median(np.linalg.norm(self.P[0][:, j] - self.P[0][:, p], axis=1)))
                    for j, p in enumerate(self.parents)]
        reach = lambda j: bone_len[j] + max([reach(c) for c in kids[j]], default=0.0)
        for j in used:
            # a branching joint with at least two long branches (not a hand with its fingers)
            if len([c for c in kids[j] if c in used and reach(c) > 0.2 * self.height]) >= 2:
                while j in used:
                    trunk.add(j)
                    j = self.parents[j]
        length = [float(np.median(np.linalg.norm(self.P[0][:, j] - self.P[0][:, p], axis=1))) for p, j in self.bones]
        self.width = np.array([0.15 if p in trunk and j in trunk else 0.10 if p in trunk
                               else float(np.clip(0.21 * L / self.unit, 0.014, 0.085))
                               for (p, j), L in zip(self.bones, length)]) * self.unit
        self.joints = sorted({j for b in self.bones for j in b if bone_len[j] > 0.035 * self.height or j == hip})
        if rig and self.mesh is None:
            # no mesh in the file: dress the skeleton in a stand-in body
            try:
                import mannequin
                scale = float(abs(np.linalg.det(rig["obj"][0][:3, :3].astype(float))) ** (1 / 3)) or 1.0
                self.mesh = mannequin.build(rig["rest"], self.parents, self.names, self.bones, trunk, self.height, scale)
                self.stand_in = self.mesh is not None
            except Exception:
                self.mesh = None
        if self.mesh is not None:
            self.mesh.update(obj=rig["obj"], pose=rig["pose"], inv_rest=np.linalg.inv(rig["rest"]).astype(np.float32))
        self.head = next((j for j, n in enumerate(self.names) if n.split(":")[-1].lower() == "head"),
                         next((j for j, n in enumerate(self.names) if "head" in n.lower()), None))
        self.feet = [j for j, n in enumerate(self.names) if any(t in n.lower() for t in ("ankle", "foot"))
                     and not any(t in n.lower() for t in ("toe", "end"))][:2]

    def skin(self, k, f):
        """Mesh vertices and normals of motion k at frame f, in world space."""
        m = self.mesh
        J = len(self.names)
        G = np.zeros((J + 1, 4, 4), dtype=np.float32)
        G[:J, :3], G[:, 3, 3] = m["pose"][k][f], 1.0
        G[:J] = G[:J] @ m["inv_rest"]
        G[J] = np.eye(4)
        S = (m["obj"][f] @ G)[:, :3]
        M = np.einsum("nk,nkij->nij", m["weight"], S[m["bone"]])
        v = np.einsum("nij,nj->ni", M[:, :, :3], m["verts"]) + M[:, :, 3]
        n = np.einsum("nij,nj->ni", M[:, :, :3], m["normals"])
        return v, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    @staticmethod
    def smooth(x, n=31):
        k = np.hanning(n + 2)[1:-1]
        k /= k.sum()
        pad = np.pad(x, ((n // 2, n // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], axis=1)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Lissom Motion Refine" + (f"  v{VERSION}" if VERSION else ""))
        try:
            root.iconbitmap(default=os.path.join(HERE, "icon.ico"))  # this window and every dialog it opens
        except tk.TclError:
            pass
        k = self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)  # display scaling
        w, h = min(int(1500 * k), root.winfo_screenwidth() - 80), min(int(900 * k), root.winfo_screenheight() - 120)
        root.geometry(f"{w}x{h}")
        root.minsize(int(1000 * k), int(640 * k))
        self.q = queue.Queue()
        self.proc, self.busy, self.cancelled = None, False, False
        self.clip, self.frame, self.playing = None, 0, False
        # four cameras; a layout shows the first one, two, three or four of them
        self.panes = [dict(kind=kind, yaw=np.radians(-35.0), pitch=np.radians(12.0), zoom=1.0)
                      for kind in ("persp", "top", "front", "right")]
        self.active = 0  # the pane the mouse last worked in
        self.layout_now, self.multi, self.swap = "1", "4", 0  # split in use, split to go back to, pane lent to slot 0
        self.space_at = self.space_job = self.hot_job = self.hotbox = None
        self.items, self.last_tick = {}, time.perf_counter()
        self.gl, self.gl_failed, self.photo, self.toast, self.started = None, False, None, None, 0.0
        self.has_mesh = False
        self.cam, self.cam_z = np.zeros(2), 0.0  # what the camera looks at, on the floor plane, and its height offset
        self.key, self.result, self.exported = None, None, None

        v = self.v = dict(
            input=tk.StringVar(), output=tk.StringVar(),
            smooth=tk.DoubleVar(value=0.25), despike=tk.BooleanVar(value=True),
            footlock=tk.BooleanVar(value=True), fingers=tk.BooleanVar(value=True), adapt=tk.BooleanVar(value=True),
            finger_motion=tk.DoubleVar(value=1.0),
            physics=tk.BooleanVar(value=False), ai=tk.BooleanVar(value=False), prior=tk.BooleanVar(value=False),
            mode=tk.StringVar(value="before"), follow=tk.BooleanVar(value=False), trail=tk.BooleanVar(value=False),
            speed=tk.StringVar(value="1x"), mesh=tk.BooleanVar(value=True), joints=tk.BooleanVar(value=True),
            layout=tk.StringVar(value="1"),
            # frame settings of the open file; "" means: as it is in the file
            fps_as=tk.StringVar(), fps_to=tk.StringVar(), start_at=tk.StringVar(),
            range_a=tk.StringVar(), range_b=tk.StringVar(), outer_a=tk.StringVar(), outer_b=tk.StringVar(),
        )
        # As in Maya: the outer range is what the range slider spans, the inner one is what the timeline
        # shows and what is played, refined and exported. Both count from the clip's first frame.
        self.range, self.outer, self.refined_range = (0, 0), (0, 0), None
        self.slide = None  # the drag in progress on the range slider
        self.scale_updates = []
        self.style()
        self.build_menu()
        self.build_panel()
        left = ttk.Frame(root)
        left.pack(side="left", fill="both", expand=True)
        self.build_topbar(left)
        self.build_bottom(left)
        self.canvas = tk.Canvas(left, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        c = self.canvas
        c.bind("<Configure>", lambda e: self.rebuild())
        c.bind("<ButtonPress-1>", self.grab)
        c.bind("<B1-Motion>", self.drag)
        c.bind("<MouseWheel>", self.wheel)
        for b, move in ((2, self.pan), (3, self.dolly)):
            c.bind(f"<ButtonPress-{b}>", self.grab)
            c.bind(f"<B{b}-Motion>", move)
        for key in ("<Alt-v>", "<Alt-V>"):
            root.bind(key, lambda e: (self.toggle(), "break")[1])
        root.bind("<f>", lambda e: None if isinstance(e.widget, (ttk.Entry, tk.Text)) else self.frame_view())
        self.draw_slider()
        for key, fn in (("<KeyPress-space>", self.space_down), ("<KeyRelease-space>", self.space_up),
                        ("<Left>", lambda: self.step(-1)), ("<Right>", lambda: self.step(1)),
                        ("<Home>", lambda: self.set_frame(0)), ("<End>", lambda: self.set_frame(10 ** 9))):
            root.bind(key, lambda e, fn=fn: None if isinstance(e.widget, (ttk.Entry, tk.Text)) else fn())
        # a button or slider that has the keyboard focus would swallow the space bar (or press itself too)
        for cls in ("TButton", "TCheckbutton", "TRadiobutton", "TCombobox", "TScale", "Canvas", "Button", "TMenubutton"):
            root.bind_class(cls, "<KeyPress-space>", lambda e: (self.space_down(), "break")[1])
            root.bind_class(cls, "<KeyRelease-space>", lambda e: (self.space_up(), "break")[1])
        root.bind("<FocusOut>", lambda e: self.space_lost() if e.widget is root else None)
        blender = refine.find_blender()
        self.say(f"Blender: {blender}" if blender else "Blender was not found. Install it or set BLENDER_EXE.")
        root.update_idletasks()
        theme.dark_title_bar(root)
        quiet_alt(root)
        self.can_drop = all([enable_drop(w, lambda files: self.q.put(("drop", files))) for w in (self.canvas, self.timeline)])
        root.after(100, self.pump)
        root.after(30, self.tick)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ------------------------------------------------------------------ layout
    def style(self):
        self.status_colours = theme.apply(self.root, self.k, FONT)

    def build_menu(self):
        """Menu bar: the same actions as the buttons, plus recent files and housekeeping."""
        root, v = self.root, self.v
        head = self.header = ttk.Frame(root, padding=(int(6 * self.k), int(4 * self.k)))
        head.pack(side="top", fill="x")
        tk.Frame(root, bg=theme.C["line"], height=1).pack(side="top", fill="x")

        def menu(label, **kw):
            button = ttk.Menubutton(head, text=label, takefocus=False)
            button.pack(side="left")
            m = tk.Menu(button, tearoff=False, **kw)
            theme.style_menu(m)
            button["menu"] = m
            return m

        def sub(parent):
            m = tk.Menu(parent, tearoff=False)
            theme.style_menu(m)
            return m

        m = self.file_menu = menu("File", postcommand=self.refresh_menus)
        m.add_command(label="New", accelerator="Ctrl+N", command=self.new_scene)
        m.add_command(label="Open…", accelerator="Ctrl+O", command=self.pick_input)
        self.recent_menu = sub(m)
        m.add_cascade(label="Recent Files", menu=self.recent_menu)
        m.add_separator()
        m.add_command(label="Frame Settings…", command=self.frame_settings)
        m.add_command(label="Export…", accelerator="Ctrl+E", command=self.export)
        m.add_command(label="Open Output Folder", command=self.open_folder)
        m.add_separator()
        m.add_command(label="Clear Temporary Files…", command=self.clear_cache)
        m.add_separator()
        m.add_command(label="Quit", accelerator="Ctrl+Q", command=self.close)

        m = self.run_menu = menu("Refine", postcommand=self.refresh_menus)
        m.add_command(label="Run Refine", accelerator="F5", command=self.start)
        m.add_command(label="Stop", accelerator="Esc", command=self.stop)
        m.add_separator()
        m.add_command(label="Reset Options", command=self.reset_options)

        m = self.view_menu = menu("View", postcommand=self.refresh_menus)
        for key, text in MODES:
            m.add_radiobutton(label=text, variable=v["mode"], value=key, command=self.rebuild)
        m.add_separator()
        m.add_checkbutton(label="Mesh", variable=v["mesh"], command=self.rebuild)
        m.add_checkbutton(label="Joints", variable=v["joints"], command=self.rebuild)
        m.add_checkbutton(label="Foot Trails", variable=v["trail"], command=self.rebuild)
        m.add_separator()
        split = sub(m)
        m.add_cascade(label="Layout", menu=split)
        for key, text in LAYOUTS:
            split.add_radiobutton(label=text, variable=v["layout"], value=key, command=self.set_layout)
        look = sub(m)
        m.add_cascade(label="View of Selected Panel", menu=look)
        for key, text in VIEWS:
            look.add_command(label=text, command=lambda key=key: self.set_view(key))
        m.add_separator()
        m.add_checkbutton(label="Follow Camera", variable=v["follow"], command=self.draw)
        m.add_command(label="Frame", accelerator="F", command=self.frame_view)
        m.add_command(label="Show Whole Path", command=lambda: (self.clip and (self.fit_path(), self.draw())))
        m.add_separator()
        m.add_command(label="Compare in Blender", command=self.open_blender)

        m = menu("Help")
        m.add_command(label="Controls", command=self.show_help)

        typing = lambda e: isinstance(e.widget, (ttk.Entry, tk.Text))
        for key, fn in (("<Control-n>", self.new_scene), ("<Control-o>", self.pick_input), ("<Control-e>", self.export), ("<Control-q>", self.close),
                        ("<F5>", self.start), ("<Escape>", self.stop)):
            root.bind(key, lambda e, fn=fn: None if typing(e) and key != "<Escape>" else fn())

    def unsaved(self):
        """True if there is a refinement on screen that has not been exported."""
        return bool(self.result) and not self.exported

    def new_scene(self):
        """Back to the empty window. The option settings stay as they are."""
        if self.busy:
            return messagebox.showinfo("Lissom Motion Refine", "Try again when the current job has finished.")
        if self.clip is None:
            return
        ask = ("The refined result has not been exported yet.\nStart over without exporting?" if self.unsaved()
               else "Close the open motion and start over?")
        if not messagebox.askyesno("New", ask, default="no", icon="warning" if self.unsaved() else "question"):
            return
        self.clip, self.key, self.result, self.exported = None, None, None, None
        self.frame, self.playing, self.has_mesh, self.toast = 0, False, False, None
        self.v["input"].set("")
        self.play_btn.configure(text="▶ Play")
        self.set_modes(False)
        self.mesh_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self.jump_btn.configure(state="disabled")
        self.file_label.configure(text="Open a motion file to refine.")
        self.info.configure(text="")
        self.set_status("Idle")
        self.rebuild()
        self.draw_timeline()

    def refresh_menus(self):
        """Grey out what cannot be used right now and list the recent files."""
        on = lambda ok: "normal" if ok else "disabled"
        loaded, refined = self.clip is not None, self.clip is not None and self.clip.refined
        self.file_menu.entryconfigure("Export…", state=on(bool(self.result) and not self.busy))
        self.file_menu.entryconfigure("Open…", state=on(not self.busy))
        self.file_menu.entryconfigure("New", state=on(not self.busy))
        self.run_menu.entryconfigure("Run Refine", state=on(loaded and not self.busy))
        self.run_menu.entryconfigure("Stop", state=on(self.busy))
        self.run_menu.entryconfigure("Reset Options", state=on(not self.busy))
        for key, text in MODES:
            self.view_menu.entryconfigure(text, state=on(refined or (loaded and key == "before")))
        self.view_menu.entryconfigure("Mesh", state=on(self.has_mesh))
        self.recent_menu.delete(0, "end")
        recent = [f for f in self.recent() if os.path.isfile(f)]
        for f in recent:
            self.recent_menu.add_command(label=f, command=lambda f=f: self.open_input(f))
        if not recent:
            self.recent_menu.add_command(label="(none)", state="disabled")

    def recent(self, add=None):
        path = os.path.join(CACHE, "recent.json")
        try:
            with open(path, encoding="utf-8") as f:
                files = [x for x in json.load(f) if isinstance(x, str)]
        except (OSError, ValueError):
            files = []
        if add:
            files = ([add] + [x for x in files if os.path.normcase(x) != os.path.normcase(add)])[:8]
            try:
                os.makedirs(CACHE, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(files, f, ensure_ascii=False)
            except OSError:
                pass
        return files

    def clear_cache(self):
        """Delete the display data this program keeps so that files reopen quickly."""
        if self.busy:
            return
        files = [os.path.join(CACHE, f) for f in os.listdir(CACHE) if f.endswith(".npz") or f.endswith("_report.json")] \
            if os.path.isdir(CACHE) else []
        keep = {self.key + e for e in (".npz", "_refined.npz", "_result.npz", "_result_report.json")} if self.key else set()
        files = [f for f in files if f not in keep]
        size = sum(os.path.getsize(f) for f in files) / 1e6
        if not files:
            return messagebox.showinfo("Lissom Motion Refine", "There are no temporary files to clear.")
        if not messagebox.askyesno("Lissom Motion Refine", f"Clear {len(files)} temporary files ({size:.0f} MB)?\n\n"
                                   "These are display data of loaded files and refined results that were not exported. "
                                   "Source files and exported files are not touched. Data of the file that is open now is kept."):
            return
        for f in files:
            try:
                os.remove(f)
            except OSError:
                pass
        self.say(f"Cleared {len(files)} temporary files.")

    def reset_options(self):
        if self.busy:
            return
        for key, value in (("smooth", 0.25), ("finger_motion", 1.0), ("despike", True), ("footlock", True),
                           ("fingers", True), ("adapt", True), ("physics", False), ("ai", False), ("prior", False)):
            self.v[key].set(value)
        for update in self.scale_updates:
            update()

    def show_help(self):
        messagebox.showinfo("Controls", "\n".join([
            "Open a file: File > Open, or drop it on the viewport",
            "",
            "Viewport (as in Maya)",
            "  Alt + left drag: tumble",
            "  Alt + middle drag: pan",
            "  Alt + right drag, wheel: zoom",
            "  F: frame the character where it is now",
            "  Space (tap): maximize the panel under the mouse ↔ split layout",
            "  Space (hold): hotbox (closes on release)",
            "    Press the centre button and drag: ↑ Persp  ← Top  ↓ Front  → Side",
            "    Other views and layouts: the buttons in the hotbox",
            "",
            "Playback",
            "  Alt+V: play / pause",
            "  ← →: step one frame",
            "  Home / End: first / last frame",
            "  Click or drag on the timeline: go to a frame",
            "",
            "Refine",
            "  F5: run refine (shown in the viewport only)",
            "  Ctrl+E: export when you like the result",
            "  Esc: stop"]))

    def build_topbar(self, parent):
        k = self.k
        bar = ttk.Frame(parent, padding=(int(10 * k), int(7 * k)))
        bar.pack(side="top", fill="x")
        ttk.Button(bar, text="Open File", command=self.pick_input).pack(side="left")
        self.file_label = ttk.Label(bar, text="Open a motion file to refine.", style="File.TLabel")
        # on the right: which motion to show, then what to draw, then the camera
        chip = lambda text, var, cmd: ttk.Checkbutton(bar, text=text, variable=self.v[var], command=cmd,
                                                      style="Toggle.TCheckbutton", takefocus=False)
        ttk.Button(bar, text="Frame", command=self.frame_view).pack(side="right")
        chip("Follow Camera", "follow", self.draw).pack(side="right", padx=(0, int(10 * k)))
        chip("Foot Trails", "trail", self.rebuild).pack(side="right", padx=(0, int(3 * k)))
        chip("Joints", "joints", self.rebuild).pack(side="right", padx=(0, int(3 * k)))
        self.mesh_btn = chip("Mesh", "mesh", self.rebuild)
        self.mesh_btn.configure(state="disabled")
        self.mesh_btn.pack(side="right", padx=(0, int(3 * k)))
        tk.Frame(bar, bg=theme.C["line"], width=1).pack(side="right", fill="y", padx=int(10 * k), pady=int(3 * k))
        self.mode_btns = {}
        for key, text in reversed(MODES):
            b = ttk.Radiobutton(bar, text=text, variable=self.v["mode"], value=key, command=self.rebuild,
                                style="Toggle.TRadiobutton", takefocus=False)
            b.pack(side="right", padx=int(2 * k))
            self.mode_btns[key] = b
        self.file_label.pack(side="left", padx=int(12 * k))  # last: it is the one that gives way when space is short
        self.set_modes(False)

    def build_bottom(self, parent):
        box = ttk.Frame(parent)
        box.pack(side="bottom", fill="x")
        k = self.k
        row = tk.Frame(box, bg=TL_BG, padx=int(8 * k), pady=int(5 * k))
        row.pack(side="bottom", fill="x")

        def field(key, side, hint):
            e = ttk.Entry(row, textvariable=self.v[key], width=7, justify="center")
            e.pack(side=side, padx=int(2 * k))
            e.bind("<Return>", lambda ev: (self.entered_range(), self.canvas.focus_set(), "break")[2])
            e.bind("<FocusOut>", lambda ev: self.entered_range())
            e.bind("<Escape>", lambda ev: (self.show_range(), self.canvas.focus_set(), "break")[2])
            tip(e, hint)

        field("outer_a", "left", "First frame of the outer range")
        field("range_a", "left", "Range start: timeline, playback, refine and export begin at this frame")
        field("outer_b", "right", "Last frame of the outer range")
        field("range_b", "right", "Range end: timeline, playback, refine and export stop at this frame")
        s = self.slider = tk.Canvas(row, bg=TL_BG, height=int(24 * k), highlightthickness=0)
        s.pack(side="left", fill="x", expand=True, padx=int(6 * k))
        s.bind("<Configure>", lambda e: self.draw_slider())
        s.bind("<ButtonPress-1>", self.slider_press)
        s.bind("<B1-Motion>", self.slider_drag)
        s.bind("<ButtonRelease-1>", lambda e: setattr(self, "slide", None))
        s.bind("<Double-Button-1>", lambda e: self.full_range())
        tip(s, "Drag the bar to move the range, drag its ends to resize, double-click for the whole clip")
        self.timeline = tk.Canvas(box, bg=TL_BG, height=int(96 * self.k), highlightthickness=0)
        self.timeline.pack(side="bottom", fill="x")
        self.timeline.bind("<Configure>", lambda e: self.draw_timeline())
        self.timeline.bind("<ButtonPress-1>", self.scrub)
        self.timeline.bind("<B1-Motion>", self.scrub)
        k = self.k
        bar = ttk.Frame(box, padding=(int(10 * k), int(6 * k)))
        bar.pack(side="bottom", fill="x")
        tk.Frame(box, bg=theme.C["line"], height=1).pack(side="bottom", fill="x")
        small = lambda text, cmd, hint: (lambda b: (tip(b, hint), b)[1])(
            ttk.Button(bar, text=text, width=3, command=cmd, style="Flat.TButton", takefocus=False))
        small("⏮", lambda: self.set_frame(0), "Go to start (Home)").pack(side="left")
        small("◀", lambda: self.step(-1), "Step back one frame (←)").pack(side="left")
        self.play_btn = ttk.Button(bar, text="▶ Play", width=8, command=self.toggle, takefocus=False)
        tip(self.play_btn, "Play / pause (Alt+V)")
        self.play_btn.pack(side="left", padx=int(6 * k))
        small("▶", lambda: self.step(1), "Step forward one frame (→)").pack(side="left")
        small("⏭", lambda: self.set_frame(10 ** 9), "Go to end (End)").pack(side="left")
        ttk.Combobox(bar, values=SPEEDS, textvariable=self.v["speed"], width=6, state="readonly",
                     takefocus=False).pack(side="left", padx=int(14 * k))
        self.info = ttk.Label(bar, text="", style="File.TLabel")
        self.info.pack(side="left", padx=6)
        self.info.pack_forget()
        self.jump_btn = ttk.Button(bar, text="Go to Largest Change", command=self.jump, state="disabled", takefocus=False)
        self.jump_btn.pack(side="right")
        b = ttk.Button(bar, text="Frame Settings", command=self.frame_settings, takefocus=False)
        b.pack(side="right", padx=int(6 * k))
        tip(b, "Frame rate (interpret / convert), range, start number on export")
        self.info.pack(side="left", padx=6)  # last: it gives way when the bar is narrow

    def build_panel(self):
        v = self.v
        k = self.k
        panel = ttk.Frame(self.root, padding=(int(16 * k), int(10 * k)), width=int(360 * k))
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        tk.Frame(self.root, bg=theme.C["line"], width=1).pack(side="right", fill="y")
        wrap = int(296 * k)
        indent = (int(26 * k), 0)  # under the text of a check box

        def section(text):
            ttk.Separator(panel).pack(fill="x", pady=(int(9 * k), int(6 * k)))
            ttk.Label(panel, text=text, style="Head.TLabel").pack(anchor="w", pady=(0, int(2 * k)))

        ttk.Label(panel, text="Refine Options", style="Title.TLabel").pack(anchor="w")
        section("Basic")
        ttk.Checkbutton(panel, text="Remove pops", variable=v["despike"]).pack(anchor="w", pady=1)
        ttk.Checkbutton(panel, text="Lock feet (remove sliding)", variable=v["footlock"]).pack(anchor="w", pady=1)
        ttk.Checkbutton(panel, text="Loosen stiff fingers", variable=v["fingers"]).pack(anchor="w", pady=1)
        ttk.Checkbutton(panel, text="Adapt strength to data quality", variable=v["adapt"]).pack(anchor="w", pady=1)
        ttk.Label(panel, text="Clean mocap is left almost untouched; only rough motion (e.g. from video) is refined strongly.",
                  style="Hint.TLabel", wraplength=wrap, justify="left").pack(anchor="w", padx=indent)
        self.scale(panel, "Jitter removal", v["smooth"], 0.0, 0.6, "{:.2f} s")
        self.scale(panel, "Finger motion", v["finger_motion"], 0.0, 2.0, "x{:.1f}")

        section("Extra Steps")
        for key, text in (("physics", "Physics simulation"), ("ai", "AI filter"), ("prior", "Motion prior")):
            ttk.Checkbutton(panel, text=text, variable=v[key]).pack(anchor="w", pady=(4, 0))
            ttk.Label(panel, text=HELP[key], style="Hint.TLabel", wraplength=wrap, justify="left").pack(anchor="w", padx=indent)

        ttk.Separator(panel).pack(fill="x", pady=(int(9 * k), 0))
        self.run_btn = ttk.Button(panel, text="Run Refine", style="Accent.TButton", command=self.start, takefocus=False)
        self.run_btn.pack(fill="x", pady=(int(10 * k), int(6 * k)))
        bg, fg = self.status_colours["idle"]
        self.status = tk.Label(panel, text="Idle", anchor="w", padx=int(12 * k), pady=int(8 * k), font=(FONT, 10, "bold"),
                               bg=bg, fg=fg, wraplength=wrap, justify="left")
        self.status.pack(fill="x", pady=(0, int(6 * k)))
        row = ttk.Frame(panel)
        row.pack(fill="x")
        self.stop_btn = ttk.Button(row, text="Stop", command=self.stop, state="disabled", takefocus=False)
        self.stop_btn.pack(side="left")
        self.progress = ttk.Progressbar(row, mode="determinate", maximum=1000)
        self.progress.pack(side="left", fill="x", expand=True, padx=(int(10 * k), 0))
        self.export_btn = ttk.Button(panel, text="Export…", style="Big.TButton", command=self.export, state="disabled",
                                     takefocus=False)
        self.export_btn.pack(fill="x", pady=(int(8 * k), int(3 * k)))
        ttk.Label(panel, text="Refining only changes the view. Export when you like it.",
                  style="Hint.TLabel", wraplength=wrap + int(26 * k), justify="left").pack(anchor="w")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(int(8 * k), 0))
        ttk.Button(row, text="Compare in Blender", command=self.open_blender, takefocus=False).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Output Folder", command=self.open_folder, takefocus=False).pack(
            side="left", fill="x", expand=True, padx=(int(6 * k), 0))

        # Everything that sets how the refinement runs. It is locked while one is running: what the
        # panel shows must be what the result on screen was made with.
        def walk(w):
            for c in w.winfo_children():
                yield c
                yield from walk(c)
        self.option_widgets = [w for w in walk(panel) if isinstance(w, (ttk.Checkbutton, ttk.Scale))]

        section("Log")
        box = ttk.Frame(panel)
        box.pack(fill="both", expand=True)
        self.log = tk.Text(box, height=6, wrap="word", state="disabled", font=("Consolas", 8), relief="flat",
                           bg=theme.C["field"], fg="#a9afba", padx=int(8 * k), pady=int(6 * k), highlightthickness=0,
                           selectbackground=theme.C["accent"], selectforeground="#ffffff")
        sb = ttk.Scrollbar(box, command=self.log.yview)
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.configure(yscrollcommand=sb.set)

    def lock_options(self, locked):
        for w in self.option_widgets:
            w.state(["disabled" if locked else "!disabled"])

    def scale(self, parent, text, var, lo, hi, fmt):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(int(5 * self.k), 0))
        ttk.Label(row, text=text, width=13).pack(side="left")
        shown = ttk.Label(row, width=6, style="Value.TLabel", anchor="e")
        shown.pack(side="right")
        update = lambda *_: shown.configure(text=fmt.format(var.get()))
        self.scale_updates.append(update)
        ttk.Scale(row, from_=lo, to=hi, variable=var, command=update).pack(side="left", fill="x", expand=True, padx=6)
        update()

    def set_modes(self, refined):
        for key, b in self.mode_btns.items():
            b.configure(state="normal" if refined or key == "before" else "disabled")
        if not refined:
            self.v["mode"].set("before")

    # ------------------------------------------------------------------ files
    def pick_input(self):
        path = filedialog.askopenfilename(title="Open Motion File", filetypes=OPEN_FILTER)
        if path:
            self.open_input(os.path.normpath(path))

    def dropped(self, files):
        fbx = [f for f in files if f.lower().endswith(IMPORT_TYPES)]
        if not fbx:
            return messagebox.showinfo("Lissom Motion Refine", "Supported formats: " + ", ".join(IMPORT_TYPES))
        if self.busy:
            return messagebox.showinfo("Lissom Motion Refine", "Drop it again when the current job has finished.")
        if len(fbx) > 1:
            self.say(f"Opening only the first of several files: {os.path.basename(fbx[0])}")
        self.open_input(os.path.normpath(fbx[0]))

    @staticmethod
    def number(text, whole=False):
        """A positive number typed into a field, or None."""
        try:
            x = float(str(text).strip())
        except ValueError:
            return None
        if whole:
            return int(x) if x == int(x) else None
        return x if x > 0 else None

    def frame_args(self):
        """Frame rate settings, for every Blender run on this file: they change what its frames are."""
        out = []
        for key, flag in (("fps_as", "--fps-as"), ("fps_to", "--fps-to")):
            x = self.number(self.v[key].get())
            if x:
                out += [flag, f"{x:g}"]
        return out

    def range_args(self):
        clip = self.clip
        if clip is None or self.range == (0, clip.F - 1):
            return []
        return ["--range", str(self.range[0] + clip.frame_start), str(self.range[1] + clip.frame_start)]

    def show_range(self):
        """Put the ranges in use back into their fields and onto the slider."""
        fs = self.clip.frame_start if self.clip is not None else 0
        for key, value in (("range_a", self.range[0]), ("range_b", self.range[1]),
                           ("outer_a", self.outer[0]), ("outer_b", self.outer[1])):
            self.v[key].set(str(value + fs) if self.clip is not None else "")
        self.draw_slider()

    # ---- the range slider under the timeline
    def slider_x(self, f):
        w = max(self.slider.winfo_width(), 10)
        a, b = self.outer
        return 2 + (w - 4) * (f - a) / max(b - a, 1)

    def slider_frame(self, x):
        w = max(self.slider.winfo_width(), 10)
        a, b = self.outer
        return a + (x - 2) / max(w - 4, 1) * (b - a)

    def draw_slider(self):
        s = self.slider
        s.delete("all")
        w, h = max(s.winfo_width(), 10), max(s.winfo_height(), 4)
        s.create_rectangle(0, 0, w, h, fill=theme.C["field"], outline="")
        if self.clip is None:
            return
        fs, k = self.clip.frame_start, self.k
        x0, x1 = self.slider_x(self.range[0]), self.slider_x(self.range[1])
        x1 = max(x1, x0 + 2 * 12 * k)  # room for the two handles even when the range is tiny
        if x1 > w - 2:
            x0, x1 = x0 - (x1 - (w - 2)), w - 2
        s.create_rectangle(x0, 2, x1, h - 2, fill="#3a3e46", outline="")
        g = 10 * k
        for x in (x0 + 3, x1 - 3 - g):
            s.create_rectangle(x, (h - g) / 2, x + g, (h + g) / 2, fill="#8f96a3", outline="")
        if x1 - x0 > 110 * k:
            s.create_text(x0 + g + 9, h / 2, anchor="w", text=str(self.range[0] + fs), fill=TEXT, font=("Consolas", 9))
            s.create_text(x1 - g - 9, h / 2, anchor="e", text=str(self.range[1] + fs), fill=TEXT, font=("Consolas", 9))
        self.slider_bar = (x0, x1)

    def slider_press(self, e):
        if self.clip is None:
            return
        self.canvas.focus_set()
        x0, x1 = getattr(self, "slider_bar", (0, 0))
        grip = 16 * self.k
        if not x0 - 2 <= e.x <= x1 + 2:  # beside the bar: bring the bar there
            half = (self.range[1] - self.range[0]) / 2
            mid = self.slider_frame(e.x)
            self.move_range(mid - half)
            x0, x1 = self.slider_bar
        part = "a" if e.x - x0 <= grip else "b" if x1 - e.x <= grip else "both"
        self.slide = (part, self.slider_frame(e.x), self.range)

    def slider_drag(self, e):
        if not self.slide or self.clip is None:
            return
        part, start, (a, b) = self.slide
        d = self.slider_frame(e.x) - start
        if part == "both":
            self.move_range(a + d)
        elif part == "a":
            self.set_range(min(max(round(a + d), self.outer[0]), b - 1), b)
        else:
            self.set_range(a, max(min(round(b + d), self.outer[1]), a + 1))

    def move_range(self, first):
        """Slide the range along, keeping its length, inside the outer range."""
        n = self.range[1] - self.range[0]
        a = int(round(min(max(first, self.outer[0]), self.outer[1] - n)))
        self.set_range(a, a + n)

    def set_outer(self, a, b):
        """The span of the range slider; the range in use stays inside it."""
        clip = self.clip
        if clip is None:
            return
        a, b = int(np.clip(a, 0, clip.F - 1)), int(np.clip(b, 0, clip.F - 1))
        if b - a < 1:
            a, b = (a, a + 1) if a + 1 <= clip.F - 1 else (max(b - 1, 0), b)
        self.outer = (a, b)
        self.set_range(max(self.range[0], a), min(self.range[1], b))
        self.show_range()

    def set_range(self, a, b):
        """Work on frames a..b (counted from the clip's first): timeline, playback, refinement, export."""
        clip = self.clip
        if clip is None:
            return
        a, b = int(np.clip(a, 0, clip.F - 1)), int(np.clip(b, 0, clip.F - 1))
        if b - a < 1:
            a, b = (a, a + 1) if a + 1 <= clip.F - 1 else (max(b - 1, 0), b)
        self.outer = (min(self.outer[0], a), max(self.outer[1], b))  # a range typed beyond the outer one widens it
        changed = (a, b) != self.range
        self.range = (a, b)
        self.show_range()
        self.frame = int(np.clip(self.frame, a, b))
        if changed:
            self.draw_timeline()
            self.draw()
            done = self.refined_range
            if self.result and done and not (done[0] <= a and b <= done[1]):
                self.say("The range goes beyond the refined frames. Run refine again to export this range.")

    def entered_range(self):
        clip = self.clip
        if clip is None:
            return self.show_range()
        read = lambda key: self.number(self.v[key].get(), whole=True)
        a, b, oa, ob = read("range_a"), read("range_b"), read("outer_a"), read("outer_b")
        if None in (a, b, oa, ob):
            return self.show_range()
        fs = clip.frame_start
        if (oa - fs, ob - fs) != self.outer:
            self.set_outer(min(oa, ob) - fs, max(oa, ob) - fs)
        else:
            self.set_range(min(a, b) - fs, max(a, b) - fs)

    def full_range(self):
        """Double click on the slider: the whole clip, or back to the range that was set before."""
        if self.clip is None:
            return
        self.slide = None
        whole = (0, self.clip.F - 1)
        if self.range == self.outer == whole and getattr(self, "range_was", None):
            (a, b), self.range_was = self.range_was, None
            return self.set_range(a, b)
        self.range_was = self.range if self.range != whole else None
        self.outer = whole
        self.set_range(*whole)
        self.show_range()

    def open_input(self, path, keep=False):
        """Show a motion: Blender reads the FBX once, the joint positions are cached for next time.

        keep: the same file again with new frame settings; otherwise the settings start afresh.
        """
        if self.busy:
            return
        if not os.path.isfile(path):
            messagebox.showerror("Lissom Motion Refine", "The file could not be found.")
            return
        if self.unsaved() and not messagebox.askyesno(
                "Lissom Motion Refine", "The refined result has not been exported yet.\nOpen another file without exporting?"):
            return
        blender = refine.find_blender()
        if not blender:
            messagebox.showerror("Lissom Motion Refine", "Blender was not found.")
            return
        if not keep:
            for key in ("fps_as", "fps_to", "start_at"):
                self.v[key].set("")
        self.v["input"].set(path)
        self.recent(add=path)
        self.result = self.exported = self.refined_range = None
        self.export_btn.configure(state="disabled")
        self.file_label.configure(text=os.path.basename(path) + "  loading…")
        st = os.stat(path)
        key = hashlib.sha1(f"v4|{path}|{st.st_size}|{st.st_mtime_ns}|{' '.join(self.frame_args())}".encode()).hexdigest()[:16]
        os.makedirs(CACHE, exist_ok=True)
        self.key = os.path.join(CACHE, key)
        data = self.key + ".npz"
        if os.path.isfile(data):
            return self.show(data)
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
               os.path.join(HERE, "blender_entry.py"), "--", path, "--analyze-only", "--view-data", data, *self.frame_args()]
        self.begin([("Loading", cmd)], lambda: self.show(data))

    def show(self, data):
        try:
            clip = Clip(data)
        except Exception as e:
            self.file_label.configure(text="Could not load the file.")
            return messagebox.showerror("Lissom Motion Refine", f"The motion cannot be displayed. {e}")
        same = self.clip is not None and self.clip.F == clip.F and clip.refined
        self.clip = clip
        self.playing = False
        self.play_btn.configure(text="▶ Play")
        self.set_modes(clip.refined)
        if clip.refined:
            self.v["mode"].set("side")
        self.jump_btn.configure(state="normal" if clip.refined else "disabled")
        self._seen = []
        if not same:
            self.frame = 0
            self.range = self.outer = (0, clip.F - 1)
            self.fit_path()
        self.show_range()
        self.setup_mesh(fresh=not same)
        self.file_label.configure(text=f"{os.path.basename(self.v['input'].get())}   "
                                       f"{clip.F} frames · {clip.fps:g} fps · {clip.F / clip.fps:.1f} s · {len(clip.names)} bones")
        self.rebuild()
        self.draw_timeline()

    def setup_mesh(self, fresh=True):
        """Hand the clip's mesh to the OpenGL renderer; without one the viewport shows bones."""
        clip = self.clip
        usable = False
        if clip.mesh is not None and not self.gl_failed:
            try:
                if self.gl is None:
                    import glview
                    self.gl = glview.Renderer()
                self.gl.set_mesh(clip.mesh["tris"], len(clip.mesh["verts"]))
                usable = True
            except Exception as e:
                self.gl, self.gl_failed = None, True
                self.say(f"The mesh cannot be displayed; showing bones instead. ({e})")
        self.has_mesh = usable
        self.mesh_btn.configure(state="normal" if usable else "disabled")
        if fresh:
            self.v["mesh"].set(usable)
            self.v["joints"].set(True)
        if fresh and clip.stand_in and usable:
            self.say("This file has no mesh; showing a stand-in mannequin. (Turn it off with 'Mesh' at the top)")
        elif fresh and not usable:
            self.say("This file has no skinned mesh; showing joints only.")

    def use_gl(self):
        return self.clip is not None and self.has_mesh and self.v["mesh"].get()

    def open_folder(self):
        folder = os.path.dirname(self.exported or self.v["input"].get())
        if os.path.isdir(folder):
            os.startfile(folder)

    def fit_path(self):
        """A fixed camera that keeps the whole route of the character in view."""
        xy = self.clip.centre[:, :2]
        lo, hi = xy.min(0), xy.max(0)
        self.cam, self.cam_z = 0.5 * (lo + hi), 0.0
        span = float(np.linalg.norm(hi - lo))
        for pane in self.panes:
            pane["zoom"] = float(np.clip(2.2 * self.clip.height / (span + 2.2 * self.clip.height), 0.3, 1.0))

    def frame_view(self, redraw=True):
        """Point the camera at the character where it is now."""
        if self.clip is None:
            return
        self.cam, self.cam_z = self.clip.centre[self.frame, :2].copy(), 0.0
        for pane in self.panes:
            pane["zoom"] = 1.0
        if redraw:
            self.draw()

    # ------------------------------------------------------------------ viewport
    def pane_rects(self):
        """Pixel rectangles (x0, y0, x1, y1) of the panes of the current layout."""
        w, h = max(self.canvas.winfo_width(), 10), max(self.canvas.winfo_height(), 10)
        return [(int(a * w), int(b * h), int(c * w), int(d * h)) for a, b, c, d in LAYOUT_RECTS[self.v["layout"].get()]]

    def views(self):
        """Every picture to draw: (rectangle, which motions, pane). Side by side splits each pane in two."""
        mode, out = self.v["mode"].get(), []
        for i, (x0, y0, x1, y1) in enumerate(self.pane_rects()):
            if mode == "side":
                mid = (x0 + x1) // 2
                out += [((x0, y0, mid, y1), (0,), i), ((mid, y0, x1, y1), (1,), i)]
            else:
                out.append(((x0, y0, x1, y1), {"before": (0,), "after": (1,), "over": (0, 1)}[mode], i))
        return out

    def basis(self, pane):
        """Camera axes of a pane in the world: right, forward, up."""
        yaw, pitch = (pane["yaw"], pane["pitch"]) if pane["kind"] == "persp" else np.radians(VIEW_ANGLE[pane["kind"]])
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        return np.array([cy, sy, 0.0]), np.array([-sy * cp, cy * cp, -sp]), np.array([-sy * sp, cy * sp, cp])

    def set_layout(self, key=None):
        """Switch the split. One pane shows the pane that was in use; going back puts it where it was."""
        key = key or self.v["layout"].get()
        self.v["layout"].set(key)
        if self.layout_now == "1" and self.swap:
            self.panes[0], self.panes[self.swap] = self.panes[self.swap], self.panes[0]
            self.active, self.swap = self.swap, 0
        if key == "1":
            if self.active:
                self.panes[0], self.panes[self.active] = self.panes[self.active], self.panes[0]
                self.swap = self.active
            self.active = 0
        else:
            self.multi = key
            self.active = min(self.active, len(LAYOUT_RECTS[key]) - 1)
        self.layout_now = key
        self.rebuild()
        self.refresh_hotbox()

    def tap_space(self):
        """Space tapped, as in Maya: the pane under the pointer full size, or back to the split."""
        if self.clip is None:
            return
        if self.layout_now == "1":
            return self.set_layout(self.multi)
        self.pick_pane_at_pointer()
        self.set_layout("1")

    def pick_pane_at_pointer(self):
        c = self.canvas
        x, y = c.winfo_pointerx() - c.winfo_rootx(), c.winfo_pointery() - c.winfo_rooty()
        inside = 0 <= x < c.winfo_width() and 0 <= y < c.winfo_height()
        if inside:
            self.active = self.pane_at(x, y)
            self.mark_active()
        return (x, y) if inside else (c.winfo_width() // 2, c.winfo_height() // 2)

    def set_view(self, kind):
        self.panes[self.active]["kind"] = kind
        self.rebuild()
        self.refresh_hotbox()

    def rebuild(self):
        c = self.canvas
        c.delete("all")
        self.items = {}
        w, h = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        if self.clip is None:
            c.create_text(w / 2, h / 2 - 14, fill=DIM, font=(FONT, 16),
                          text="Drop a motion file here, or click Open File")
            c.create_text(w / 2, h / 2 + 18, fill="#666666", font=(FONT, 10),
                          text="Alt+drag: tumble / pan (middle) / zoom (right)   F: frame   "
                               "Space: maximize ↔ split   Hold Space: hotbox   Alt+V: play")
            return
        clip, gl = self.clip, self.use_gl()
        if gl:
            self.photo = None
            self.items["gl"] = c.create_image(0, 0, anchor="nw")
        views = self.items["views"] = []
        thin = max(1.5, 1.6 * self.k)
        for rect, which, pane in self.views():
            it = dict(rect=rect, which=which, pane=pane, grid=[], trail=[], bones={}, dots={})
            if not gl:
                it["grid"] = [c.create_line(0, 0, 0, 0, fill=GRID) for _ in range(42)]
                if self.v["trail"].get():
                    it["trail"] = [c.create_line(0, 0, 0, 0, fill=(BEFORE, AFTER)[k], dash=(2, 3))
                                   for k in which for _ in clip.feet]
            for k in which if self.v["joints"].get() else ():
                col = SKEL_COLOUR[k] if clip.refined else SKEL_PLAIN
                it["bones"][k] = [c.create_line(0, 0, 0, 0, fill=col, width=thin) for _ in clip.bones]
                it["dots"][k] = [c.create_oval(0, 0, 0, 0, fill=col, outline="#101010") for _ in clip.joints]
            views.append(it)
        rects = self.pane_rects()
        for it in views:
            x0, y0, x1, y1 = it["rect"]
            which = it["which"]
            if x0 != rects[it["pane"]][0]:
                c.create_line(x0, y0, x0, y1, fill="#1c1c1c", width=2)
            label = "Original + Refined" if len(which) == 2 else ("Original", "Refined")[which[0]]
            c.create_text(x0 + 14, y0 + 12, anchor="nw", text=label, font=(FONT, 12, "bold"),
                          fill=TEXT if len(which) == 2 else (BEFORE, AFTER)[which[0]])
        self.items["frames"] = []
        for i, (x0, y0, x1, y1) in enumerate(rects):
            if len(rects) > 1:
                c.create_text(x1 - 12, y0 + 12, anchor="ne", text=VIEW_NAMES[self.panes[i]["kind"]], fill="#b8b8b8",
                              font=(FONT, 10))
                self.items["frames"].append(c.create_rectangle(x0, y0, x1 - 1, y1 - 1, width=2))
        self.mark_active()
        self.draw_toast()
        self.draw()

    def mark_active(self):
        for i, item in enumerate(self.items.get("frames", [])):
            self.canvas.itemconfigure(item, outline=PANE_ACTIVE if i == self.active else PANE_EDGE)
            if i == self.active:
                self.canvas.tag_raise(item)

    def project(self, pts, target, rect, pane):
        x0, y0, x1, y1 = rect
        right, fwd, up = self.basis(pane)
        r = pts - target
        s = 0.55 * (y1 - y0) * pane["zoom"] / self.clip.height
        if pane["kind"] == "persp":
            dist = 4.2 * self.clip.height
            s = s * dist / np.maximum(dist + r @ fwd, 0.1 * dist)
            mid = y0 + 0.60 * (y1 - y0)
        else:
            mid = y0 + 0.55 * (y1 - y0)
        return np.stack([(x0 + x1) / 2 + s * (r @ right), mid - s * (r @ up)], axis=-1)

    @staticmethod
    def clip_line(seg, rect):
        """The part of a 2D segment inside rect, as four numbers; off screen if none of it is."""
        (ax, ay), (bx, by) = seg
        x0, y0, x1, y1 = rect
        t0, t1, dx, dy = 0.0, 1.0, bx - ax, by - ay
        for p_, q_ in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            if abs(p_) < 1e-12:
                if q_ < 0:
                    return -9, -9, -9, -9
                continue
            t = q_ / p_
            if p_ < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
        if t0 >= t1:
            return -9, -9, -9, -9
        return ax + t0 * dx, ay + t0 * dy, ax + t1 * dx, ay + t1 * dy

    def draw(self):
        clip, c, f = self.clip, self.canvas, self.frame
        if clip is None or not self.items:
            return
        if self.v["follow"].get():
            self.cam = clip.centre[f, :2].copy()
        target = np.array([*self.cam, clip.floor + 0.5 * clip.height + self.cam_z])
        step = 0.5 * clip.unit
        gx, gy = np.round(target[0] / step) * step, np.round(target[1] / step) * step
        n = 10
        lines = np.array([[[gx + i * step, gy - n * step, clip.floor], [gx + i * step, gy + n * step, clip.floor]]
                          for i in range(-n, n + 1)] +
                         [[[gx - n * step, gy + i * step, clip.floor], [gx + n * step, gy + i * step, clip.floor]]
                          for i in range(-n, n + 1)])
        if "gl" in self.items:
            self.draw_gl(target, lines)
        a, b = [p for p, _ in clip.bones], [j for _, j in clip.bones]
        r = 2.6 * self.k
        for it in self.items["views"]:
            rect, pane = it["rect"], self.panes[it["pane"]]
            x0, y0, x1, y1 = rect
            for item, seg in zip(it["grid"], self.project(lines, target, rect, pane)):
                c.coords(item, *self.clip_line(seg, rect))
            for k, items in it["bones"].items():
                p = self.project(clip.P[k][f], target, rect, pane)
                # keep each picture inside its own pane
                inside = (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
                for item, i, j in zip(items, a, b):
                    if inside[i] and inside[j]:
                        c.coords(item, p[i, 0], p[i, 1], p[j, 0], p[j, 1])
                    else:
                        c.coords(item, -9, -9, -9, -9)
                for item, j in zip(it["dots"][k], clip.joints):
                    if inside[j]:
                        c.coords(item, p[j, 0] - r, p[j, 1] - r, p[j, 0] + r, p[j, 1] + r)
                    else:
                        c.coords(item, -9, -9, -9, -9)
            if it["trail"]:
                lo, i = max(0, f - int(2 * clip.fps)), 0
                for k in it["which"]:
                    for j in clip.feet:
                        t = self.project(clip.P[k][lo:f + 1, j], target, rect, pane)
                        t = t[(t[:, 0] >= x0) & (t[:, 0] <= x1) & (t[:, 1] >= y0) & (t[:, 1] <= y1)]
                        c.coords(it["trail"][i], *(t.ravel() if len(t) > 1 else (-9, -9, -9, -9)))
                        i += 1
        self.draw_info()

    def draw_gl(self, target, grid):
        from PIL import Image, ImageTk
        clip, c, f, gl = self.clip, self.canvas, self.frame, self.gl
        w, h = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        dist = 4.2 * clip.height
        near, far = 0.05 * dist, 30.0 * dist
        gl.begin(w, h, (0.17, 0.17, 0.17))
        skinned = {}
        for it in self.items["views"]:
            (x0, y0, x1, y1), which, pane = it["rect"], it["which"], self.panes[it["pane"]]
            right, fwd, up = self.basis(pane)
            eye = target - fwd * dist
            view = np.eye(4)
            view[0, :3], view[1, :3], view[2, :3] = right, up, -fwd
            view[:3, 3] = -right @ eye, -up @ eye, fwd @ eye
            px = 0.55 * (y1 - y0) * pane["zoom"] / clip.height  # pixels per unit at the target
            proj = np.zeros((4, 4))
            if pane["kind"] == "persp":
                proj[0, 0], proj[1, 1], proj[1, 2] = 2 * px * dist / (x1 - x0), 2 * px * dist / (y1 - y0), 0.2
                proj[2, 2], proj[2, 3], proj[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1.0
            else:
                proj[0, 0], proj[1, 1], proj[1, 3] = 2 * px / (x1 - x0), 2 * px / (y1 - y0), -0.1
                proj[2, 2], proj[2, 3], proj[3, 3] = 2 / (near - far), (far + near) / (near - far), 1.0
            gl.viewport(it["rect"], view, proj)
            gl.lines(grid, (0.26, 0.26, 0.26, 1.0))
            for k in which:
                if k not in skinned:
                    skinned[k] = clip.skin(k, f)
                gl.mesh(*skinned[k], MESH_COLOUR[k] if clip.refined else MESH_PLAIN,
                        0.55 if len(which) == 2 and k == 0 else 1.0)
            if self.v["trail"].get():
                lo = max(0, f - int(2 * clip.fps))
                for k in which:
                    for j in clip.feet:
                        gl.lines(clip.P[k][lo:f + 1, j], (*TRAIL_COLOUR[k], 1.0), strip=True, depth=False)
        img = Image.frombuffer("RGB", (w, h), gl.end(), "raw", "RGB", 0, -1)  # -1: the rows come bottom-up
        if self.photo is None or (self.photo.width(), self.photo.height()) != (w, h):
            self.photo = ImageTk.PhotoImage(img)
            c.itemconfigure(self.items["gl"], image=self.photo)
        else:
            self.photo.paste(img)

    def draw_info(self):
        clip, f = self.clip, self.frame
        text = f"Frame {f + clip.frame_start} / {self.range[1] + clip.frame_start}    {f / clip.fps:.2f} s"
        if clip.refined:
            text += f"    Joint diff {clip.diff[f]:.1f} cm"
        self.info.configure(text=text)
        self.move_head()

    # ------------------------------------------------------------------ timeline
    def tl_x(self, f):
        w = max(self.timeline.winfo_width(), 10)
        a, b = self.range
        return 12 + (w - 24) * (f - a) / max(b - a, 1)

    def draw_timeline(self):
        t = self.timeline
        t.delete("all")
        clip = self.clip
        w = max(t.winfo_width(), 10)
        if clip is None:
            t.create_text(w / 2, 48, text="Timeline", fill="#555555", font=(FONT, 10))
            return
        a, b = self.range  # the timeline shows the range in use, edge to edge
        lo, hi = clip.frame_start + a, clip.frame_start + b
        x0, x1 = self.tl_x(a), self.tl_x(b)
        # ruler
        per = (x1 - x0) / max(b - a, 1)
        nice = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10 ** 6) if s * per >= 70)
        first = -(-lo // nice) * nice
        for label in range(first, hi + 1, nice):
            x = self.tl_x(label - clip.frame_start)
            t.create_line(x, 16, x, 24, fill=DIM)
            t.create_text(x + 3, 2, anchor="nw", text=str(label), fill=DIM, font=("Consolas", 8))
        minor = max(1, nice // 5)
        for label in range(-(-lo // minor) * minor, hi + 1, minor):
            x = self.tl_x(label - clip.frame_start)
            t.create_line(x, 20, x, 24, fill="#555555")
        # keys: this kind of capture has a key on every frame
        t.create_text(x0, 27, anchor="nw", text="Keys", fill=DIM, font=(FONT, 8))
        if per >= 4:
            for f in range(a, b + 1):
                x = self.tl_x(f)
                t.create_line(x, 42, x, 54, fill=TL_KEY, width=2)
        else:
            t.create_rectangle(x0, 42, x1, 54, fill=TL_KEY, outline="")
        # foot contacts
        y = 58
        for side, mask in sorted(clip.contact.items()):
            t.create_text(x0 - 10, y + 4, text=side, fill=DIM, font=("Consolas", 7))
            edge = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
            for s, e in zip(edge[::2], edge[1::2]):
                s, e = max(int(s), a), min(int(e), b + 1)
                if e <= s:
                    continue
                t.create_rectangle(self.tl_x(s), y, max(self.tl_x(e - 1), self.tl_x(s) + 1), y + 7, fill=TL_CONTACT, outline="")
            y += 10
        # how much the refinement changed each frame
        if clip.refined:
            cols = int(x1 - x0)
            d = np.interp(np.linspace(a, b, max(cols, 2)), np.arange(clip.F), clip.diff)
            top = max(np.percentile(clip.diff[a:b + 1], 99), 1e-6)
            pts = [x0, 94]
            for i, val in enumerate(d):
                pts += [x0 + i, 94 - 14 * min(val / top, 1.0)]
            pts += [x1, 94]
            t.create_polygon(*pts, fill="#3f6fa8", outline="")
        t.scale("all", 0, 0, 1.0, self.k)  # heights follow the display scaling, frames keep their x
        self.head_item = t.create_line(0, 0, 0, 96 * self.k, fill=TL_HEAD, width=2)
        self.move_head()

    def move_head(self):
        if self.clip is not None and getattr(self, "head_item", None):
            x = self.tl_x(self.frame)
            try:
                self.timeline.coords(self.head_item, x, 0, x, 96 * self.k)
            except tk.TclError:
                pass

    def scrub(self, e):
        if self.clip is None:
            return
        w = max(self.timeline.winfo_width(), 10)
        self.pause()
        a, b = self.range
        self.set_frame(a + round((e.x - 12) / max(w - 24, 1) * (b - a)))

    # ------------------------------------------------------------------ playback
    def set_frame(self, f):
        if self.clip is None:
            return
        self.frame = int(np.clip(f, *self.range))
        self.draw()

    def pause(self):
        self.playing = False
        self.play_btn.configure(text="▶ Play")

    def step(self, d):
        self.pause()
        self.set_frame(self.frame + d)

    def toggle(self):
        if self.clip is None:
            return
        self.playing = not self.playing
        self.play_btn.configure(text="⏸ Pause" if self.playing else "▶ Play")
        self.acc, self.last_tick = 0.0, time.perf_counter()
        if self.playing and self.frame >= self.range[1]:
            self.set_frame(self.range[0])

    def tick(self):
        now = time.perf_counter()
        if self.playing and self.clip is not None:
            self.acc += (now - self.last_tick) * self.clip.fps * float(self.v["speed"].get()[:-1])
            n = int(self.acc)
            if n:
                self.acc -= n
                if self.frame + n >= self.range[1]:
                    self.pause()
                self.set_frame(self.frame + n)
        self.last_tick = now
        self.root.after(15, self.tick)

    def jump(self):
        """Go to the next stretch where the refinement changed the motion most."""
        clip = self.clip
        if clip is None or not clip.refined:
            return
        win = int(clip.fps)
        score = np.convolve(clip.diff, np.ones(win) / win, mode="same")
        seen = getattr(self, "_seen", [])
        for f in np.argsort(-score):
            if all(abs(int(f) - s) > 3 * win for s in seen):
                self._seen = seen + [int(f)]
                self.pause()
                return self.set_frame(max(0, int(f) - win // 2))
        self._seen = []

    def pane_at(self, x, y):
        for i, (x0, y0, x1, y1) in enumerate(self.pane_rects()):
            if x0 <= x < x1 and y0 <= y < y1:
                return i
        return self.active

    def grab(self, e):
        self.last = (e.x, e.y)
        self.canvas.focus_set()
        self.active = self.pane_at(e.x, e.y)
        self.mark_active()

    def moved(self, e):
        """Mouse travel since the last event, or None when Alt is not held (the camera only moves with Alt)."""
        dx, dy = e.x - self.last[0], e.y - self.last[1]
        self.last = (e.x, e.y)
        return (dx, dy) if e.state & ALT and self.clip is not None else None

    def drag(self, e):
        """Alt + left drag: tumble the camera, all the way round, also to below the floor.

        A flat view (top, front, ...) that is tumbled becomes a perspective view and starts turning
        from where it was looking, so there is no need to go through the menu to leave it.
        """
        d, pane = self.moved(e), self.panes[self.active]
        if d is None or not (d[0] or d[1]):
            return
        turned = pane["kind"] != "persp"
        if turned:
            pane["yaw"], pane["pitch"] = (float(a) for a in np.radians(VIEW_ANGLE[pane["kind"]]))
            pane["kind"] = "persp"
        pane["yaw"] -= d[0] * 0.008
        pane["pitch"] = float(np.clip(pane["pitch"] + d[1] * 0.006, np.radians(-89), np.radians(89)))
        if turned:
            self.rebuild()
            self.refresh_hotbox()
        self.draw()

    def pan(self, e):
        """Alt + middle drag: track. All panes look at the same spot, so they move together."""
        d = self.moved(e)
        if d is None:
            return
        pane = self.panes[self.active]
        x0, y0, x1, y1 = self.pane_rects()[self.active]
        px = 0.55 * (y1 - y0) * pane["zoom"] / self.clip.height
        right, fwd, up = self.basis(pane)
        if pane["kind"] == "persp":
            self.cam = self.cam - d[0] / px * right[:2]
            self.cam_z += d[1] / px
        else:
            move = -d[0] / px * right + d[1] / px * up
            self.cam = self.cam + move[:2]
            self.cam_z += move[2]
        self.draw()

    def dolly(self, e):
        """Alt + right drag: closer when dragging right or up, further when dragging left or down."""
        d = self.moved(e)
        if d is None:
            return
        pane = self.panes[self.active]
        pane["zoom"] = float(np.clip(pane["zoom"] * np.exp((d[0] - d[1]) * 0.006), 0.3, 8.0))
        self.draw()

    def wheel(self, e):
        pane = self.panes[self.pane_at(e.x, e.y)]
        pane["zoom"] = float(np.clip(pane["zoom"] * (1.1 if e.delta > 0 else 1 / 1.1), 0.3, 8.0))
        self.draw()

    # ------------------------------------------------------------------ space bar, as in Maya: tap or hold
    def space_down(self):
        if self.space_job is not None:  # the release of a moment ago was only the keyboard repeating
            self.root.after_cancel(self.space_job)
            self.space_job = None
            return
        if self.space_at is None:
            self.space_at = time.perf_counter()
            self.hot_job = self.root.after(HOLD_MS, self.show_hotbox)

    def space_up(self):
        if self.space_at is not None and self.space_job is None:
            self.space_job = self.root.after(40, self.space_done)

    def space_done(self):
        self.space_job, self.space_at = None, None
        if self.hot_job is not None:
            self.root.after_cancel(self.hot_job)
            self.hot_job = None
        if self.hotbox is not None:
            self.hide_hotbox()
        else:
            self.tap_space()

    def space_lost(self):
        """The window lost the keyboard while space was down: forget the press."""
        for job in (self.space_job, self.hot_job):
            if job is not None:
                self.root.after_cancel(job)
        self.space_job = self.hot_job = self.space_at = None
        self.hide_hotbox()

    def show_hotbox(self):
        """Space held down: the hotbox, at the pointer, for the pane under it.

        The middle button is a marking menu (press, drag towards a view, let go). The rows around
        it hold the splits and all seven views as plain buttons.
        """
        self.hot_job = None
        if self.clip is None or self.hotbox is not None:
            return
        c = self.canvas
        x, y = self.pick_pane_at_pointer()
        w, h = c.winfo_width(), c.winfo_height()
        box = self.hotbox = tk.Frame(c, bg=HOT_BG, highlightthickness=1, highlightbackground="#6a6a6a", padx=10, pady=8)
        self.hot_buttons, self.marks = [], []

        def row(title, choices, command, kind):
            tk.Label(box, text=title, bg=HOT_BG, fg="#9a9a9a", font=(FONT, 9)).pack(pady=(2, 3))
            line = tk.Frame(box, bg=HOT_BG)
            line.pack(pady=(0, 6))
            for key, text in choices:
                b = tk.Button(line, text=text, command=lambda key=key: command(key), relief="flat", bd=0, takefocus=0,
                              bg=HOT_BTN, fg="#eeeeee", activebackground="#5a5a5a", activeforeground="#ffffff",
                              font=(FONT, 10), padx=9, pady=4, cursor="hand2")
                b.pack(side="left", padx=2)
                self.hot_buttons.append((kind, key, b))
        row("Layout", LAYOUTS, self.set_layout, "layout")
        mid = self.hot_mid = tk.Label(box, text="VIEW", bg="#555555", fg="#ffffff", font=(FONT, 11, "bold"),
                                      padx=26, pady=9, cursor="fleur")
        mid.pack(pady=(6, 2))
        tk.Label(box, text="Press and drag:  ↑ Persp   ← Top   ↓ Front   → Side", bg=HOT_BG, fg="#9a9a9a",
                 font=(FONT, 8)).pack(pady=(0, 8))
        mid.bind("<ButtonPress-1>", self.mark_start)
        mid.bind("<B1-Motion>", self.mark_move)
        mid.bind("<ButtonRelease-1>", self.mark_end)
        row("View of This Panel", VIEWS, self.set_view, "view")
        self.refresh_hotbox()
        box.update_idletasks()
        bw, bh = box.winfo_reqwidth(), box.winfo_reqheight()
        box.place(x=int(np.clip(x - bw // 2, 4, max(4, w - bw - 4))), y=int(np.clip(y - bh // 2, 4, max(4, h - bh - 4))))

    # the marking menu of the middle button: Maya's four views, by direction
    def mark_start(self, e):
        self.mark_end()
        c = self.canvas
        self.mark_from, self.mark_pick = (e.x_root, e.y_root), None
        m = self.hot_mid  # the labels sit around the button, wherever on it the press landed
        x = m.winfo_rootx() + m.winfo_width() // 2 - c.winfo_rootx()
        y = m.winfo_rooty() + m.winfo_height() // 2 - c.winfo_rooty()
        for kind, text, dx, dy in MARKS:
            lab = tk.Label(c, text=text, bg="#1e1e1e", fg="#ffffff", font=(FONT, 10), padx=10, pady=5,
                           highlightthickness=1, highlightbackground="#777777")
            lab.place(x=x + dx * self.k, y=y + dy * self.k, anchor="center")
            lab.lift()
            self.marks.append((kind, lab))

    def mark_move(self, e):
        if not self.marks:
            return
        dx, dy = e.x_root - self.mark_from[0], e.y_root - self.mark_from[1]
        self.mark_pick = None
        if dx * dx + dy * dy > (18 * self.k) ** 2:
            self.mark_pick = ("right" if dx > 0 else "top") if abs(dx) > abs(dy) else ("front" if dy > 0 else "persp")
        for kind, lab in self.marks:
            lab.configure(bg=HOT_ON if kind == self.mark_pick else "#1e1e1e")

    def mark_end(self, e=None):
        marks, self.marks = getattr(self, "marks", []), []
        for _, lab in marks:
            lab.destroy()
        if e is not None and marks and self.mark_pick:
            self.set_view(self.mark_pick)

    def refresh_hotbox(self):
        if self.hotbox is None:
            return
        now = dict(layout=self.v["layout"].get(), view=self.panes[self.active]["kind"])
        for kind, key, b in self.hot_buttons:
            b.configure(bg=HOT_ON if now[kind] == key else HOT_BTN)

    def hide_hotbox(self):
        self.mark_end()
        if self.hotbox is not None:
            self.hotbox.destroy()
            self.hotbox = None

    # ------------------------------------------------------------------ jobs
    def say(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def pump(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "progress":
                    self.span = payload[:2]
                    self.stage = STEP_NAMES.get(payload[2], self.stage)
                    continue
                if kind == "drop":
                    self.dropped(payload)
                    continue
                if kind == "log":
                    self.say(payload)
                else:
                    self.finish(*payload)
        except queue.Empty:
            pass
        self.root.after(100, self.pump)

    def arguments(self):
        v = self.v
        args = [v["input"].get(), "--no-export", "--save-result", self.key + "_result.npz",
                "--view-data", self.key + "_refined.npz", "--smooth",
                f"{v['smooth'].get():.3f}", "--finger-motion", f"{v['finger_motion'].get():.2f}"]
        for key, flag in (("despike", "--no-despike"), ("footlock", "--no-footlock"), ("fingers", "--no-fingers"),
                          ("adapt", "--no-adapt")):
            if not v[key].get():
                args.append(flag)
        for key in ("physics", "ai", "prior"):
            if v[key].get():
                args.append("--" + key)
        return args

    def start(self):
        if self.busy:
            return
        inp = self.v["input"].get().strip('" ')
        if not os.path.isfile(inp) or self.clip is None or not self.key:
            messagebox.showerror("Lissom Motion Refine", "Open a motion file first.")
            return
        blender = refine.find_blender()
        if not blender:
            messagebox.showerror("Lissom Motion Refine", "Blender was not found.")
            return
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
               os.path.join(HERE, "blender_entry.py"), "--", *self.arguments(), *self.frame_args(), *self.range_args()]
        data, result = self.key + "_refined.npz", self.key + "_result.npz"
        self.result = None
        self.export_btn.configure(state="disabled")
        ran_on = self.range

        def done():
            self.say(self.summary(result))
            if os.path.isfile(data) and os.path.isfile(result):
                self.result = result
                self.refined_range = ran_on
                self.export_btn.configure(state="normal")
                self.show(data)
        self.begin([("Refining", cmd)], done)

    def export(self):
        """Write the refinement that is on screen to a file the user picks."""
        inp = self.v["input"].get().strip('" ')
        blender = refine.find_blender()
        if self.busy or not blender or not self.result:
            return
        done_on = self.refined_range
        if done_on and not (done_on[0] <= self.range[0] and self.range[1] <= done_on[1]):
            return messagebox.showinfo("Lissom Motion Refine", "The current range contains frames that were not refined.\n"
                                                "Run refine again, then export.")
        stem, ext = os.path.splitext(os.path.basename(inp))
        ext = ext.lower() if ext.lower() in EXPORT_TYPES else ".fbx"
        order = sorted(SAVE_FILTER, key=lambda t: t[1] != "*" + ext)
        out = filedialog.asksaveasfilename(title="Export Refined Motion", initialdir=os.path.dirname(inp),
                                           initialfile=stem + "_refined" + ext, defaultextension=ext, filetypes=order)
        if not out:
            return
        out = os.path.normpath(out)
        if os.path.abspath(out) == os.path.abspath(inp):
            return messagebox.showerror("Lissom Motion Refine", "The source file cannot be overwritten. Choose another name.")
        if not out.lower().endswith(EXPORT_TYPES):
            return messagebox.showerror("Lissom Motion Refine", "Export formats: " + ", ".join(EXPORT_TYPES))
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
               os.path.join(HERE, "blender_entry.py"), "--", inp, out, "--apply", self.result,
               *self.frame_args(), *self.range_args()]
        first = self.number(self.v["start_at"].get(), whole=True)
        if first is not None:
            cmd += ["--start-at", str(first)]

        def done():
            self.exported = out
            try:
                import shutil
                shutil.copyfile(os.path.splitext(self.result)[0] + "_report.json", os.path.splitext(out)[0] + "_report.json")
            except OSError:
                pass
        self.begin([("Exporting", cmd)], done)

    def open_blender(self):
        """Build a scene with the original and the result side by side and open it in Blender."""
        inp, out = self.v["input"].get().strip('" '), self.exported or ""
        blender = refine.find_blender()
        if self.busy or not blender:
            return
        if not (os.path.isfile(inp) and os.path.isfile(out) and inp.lower().endswith(".fbx") and out.lower().endswith(".fbx")):
            messagebox.showerror("Lissom Motion Refine", "Compare in Blender needs an exported FBX. Export first.")
            return
        name = os.path.splitext(os.path.basename(out))[0] + "_compare"
        blend = os.path.join(os.path.dirname(out), name + ".blend")
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
               os.path.join(HERE, "tools", "make_compare.py"), "--", os.path.dirname(out),
               "15", name, f"ORIGINAL={inp}", f"REFINED={out}", "render=0"]
        self.begin([("Building Blender scene", cmd)], lambda: (subprocess.Popen([blender, blend]), self.say("Blender opened.")))

    def frame_settings(self):
        """A small window for the frame settings of the open file."""
        clip = self.clip
        if self.busy:
            return messagebox.showinfo("Lissom Motion Refine", "Try again when the current job has finished.")
        if clip is None:
            return messagebox.showinfo("Lissom Motion Refine", "Open a motion file first.")
        k, v = self.k, self.v
        win = tk.Toplevel(self.root, bg=theme.C["bg"])
        win.title("Frame Settings")
        win.transient(self.root)
        win.resizable(False, False)
        box = ttk.Frame(win, padding=(int(18 * k), int(14 * k)))
        box.pack(fill="both", expand=True)
        wrap = int(380 * k)
        rates = ["24", "25", "30", "48", "50", "60", "100", "120"]
        ttk.Label(box, text=f"Now: {clip.F} frames · {clip.fps:g} fps · {clip.F / clip.fps:.1f} s   "
                            f"(frames {clip.frame_start} – {clip.frame_start + clip.F - 1})", style="File.TLabel").pack(anchor="w")

        def field(title, hint):
            ttk.Separator(box).pack(fill="x", pady=(int(10 * k), int(8 * k)))
            row = ttk.Frame(box)
            row.pack(fill="x")
            ttk.Label(row, text=title).pack(side="left")
            ttk.Label(box, text=hint, style="Hint.TLabel", wraplength=wrap, justify="left").pack(anchor="w", pady=(int(3 * k), 0))
            return row

        as_file, no_change, keep_no = "As in file", "No conversion", "Keep original"
        row = field("Interpret frame rate", "For files whose fps is wrong. Keys stay where they are and only the fps changes, "
                                      "so playback speed and length in seconds change.")
        fps_as = tk.StringVar(value=v["fps_as"].get() or as_file)
        ttk.Combobox(row, values=[as_file] + rates, textvariable=fps_as, width=12).pack(side="right")
        row = field("Convert frame rate", "Keeps length in seconds and speed, changes the number of frames. E.g. 60 fps to 30 fps. "
                                      "Frames are resampled, so the file is read again.")
        fps_to = tk.StringVar(value=v["fps_to"].get() or no_change)
        ttk.Combobox(row, values=[no_change] + rates, textvariable=fps_to, width=12).pack(side="right")
        row = field("Range", "Only this range is played, refined and exported. Same values as the range fields under the timeline.")
        b = tk.StringVar(value=v["range_b"].get())
        a = tk.StringVar(value=v["range_a"].get())
        ttk.Entry(row, textvariable=b, width=7, justify="center").pack(side="right")
        ttk.Label(row, text="–", style="File.TLabel").pack(side="right", padx=int(4 * k))
        ttk.Entry(row, textvariable=a, width=7, justify="center").pack(side="right")
        row = field("Start frame number on export", "The number given to the first exported frame. The motion is unchanged; only the numbers shift.")
        start_at = tk.StringVar(value=v["start_at"].get() or keep_no)
        ttk.Combobox(row, values=[keep_no, "0", "1"], textvariable=start_at, width=12).pack(side="right")

        def apply():
            new = {}
            for key, var, none, label in (("fps_as", fps_as, as_file, "Interpret frame rate"), ("fps_to", fps_to, no_change, "Convert frame rate")):
                text = var.get().strip()
                if text in ("", none):
                    new[key] = ""
                elif self.number(text) and 1 <= self.number(text) <= 1000:
                    new[key] = f"{self.number(text):g}"
                else:
                    return messagebox.showerror("Frame Settings", f"{label}: enter a number between 1 and 1000.", parent=win)
            text = start_at.get().strip()
            if text in ("", keep_no):
                new["start_at"] = ""
            elif self.number(text, whole=True) is not None:
                new["start_at"] = str(self.number(text, whole=True))
            else:
                return messagebox.showerror("Frame Settings", "Start frame number: enter a whole number.", parent=win)
            first, last = self.number(a.get(), whole=True), self.number(b.get(), whole=True)
            if first is None or last is None or first == last:
                return messagebox.showerror("Frame Settings", "Range: enter two different frame numbers.", parent=win)
            reload = (new["fps_as"], new["fps_to"]) != (v["fps_as"].get(), v["fps_to"].get())
            if reload and self.unsaved() and not messagebox.askyesno(
                    "Frame Settings", "Changing the frame rate reloads the file, and a refined result that was not exported is lost.\nContinue?",
                    parent=win):
                return
            win.destroy()
            v["start_at"].set(new["start_at"])
            if reload:
                v["fps_as"].set(new["fps_as"])
                v["fps_to"].set(new["fps_to"])
                self.result = self.exported = None  # already confirmed
                self.open_input(v["input"].get(), keep=True)  # the frames change, so the range starts over
            else:
                self.set_range(min(first, last) - clip.frame_start, max(first, last) - clip.frame_start)

        row = ttk.Frame(box)
        row.pack(fill="x", pady=(int(16 * k), 0))
        ttk.Button(row, text="Apply", style="Accent.TButton", command=apply).pack(side="right")
        ttk.Button(row, text="Cancel", style="Big.TButton", command=win.destroy).pack(side="right", padx=int(8 * k))
        win.bind("<Return>", lambda e: apply())
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        theme.dark_title_bar(win)
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 3
        win.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        win.grab_set()
        self.frame_window = win

    def set_status(self, text, kind="idle"):
        bg, fg = self.status_colours[kind]
        self.status.configure(text=text, bg=bg, fg=fg)

    def show_toast(self, text, seconds=8.0):
        """A banner over the viewport that goes away by itself."""
        self.toast = (text, time.perf_counter() + seconds)
        self.draw_toast()
        self.root.after(int(seconds * 1000) + 100, self.draw_toast)

    def draw_toast(self):
        c = self.canvas
        c.delete("toast")
        if not self.toast or time.perf_counter() > self.toast[1]:
            self.toast = None
            return
        w = max(c.winfo_width(), 10)
        t = c.create_text(w / 2, 34 * self.k, text=self.toast[0], fill="#ffffff", font=(FONT, 13, "bold"), tags="toast")
        x0, y0, x1, y1 = c.bbox(t)
        pad = 14 * self.k
        box = c.create_rectangle(x0 - pad, y0 - pad * 0.6, x1 + pad, y1 + pad * 0.6, fill="#238636", outline="", tags="toast")
        c.tag_raise(t, box)

    def elapsed(self):
        """While a job runs: fill the bar and say which step is under way.

        The engine reports where each step starts and ends. Inside a long step that reports
        nothing (the simulation, the AI stages) the bar keeps creeping towards the end of that
        step, ever more slowly, so that it never stands still and never overshoots.
        """
        if not self.busy:
            return
        lo, hi = self.span
        self.shown = max(self.shown, lo)
        self.shown += (hi - self.shown) * 0.012
        self.progress["value"] = 1000 * self.shown
        self.set_status(f"{self.job_title}…  {100 * self.shown:.0f}%  ({time.perf_counter() - self.started:.0f} s)"
                        + (f"\n{self.stage}" if self.stage else ""), "busy")
        self.root.after(100, self.elapsed)

    def begin(self, jobs, done):
        self.job_title, self.stage, self.started = jobs[0][0], "", time.perf_counter()
        self.span, self.shown = (0.0, 0.03), 0.0
        self.progress["value"] = 0
        self.root.after(0, self.elapsed)
        self.busy, self.cancelled = True, False
        self.run_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.lock_options(True)
        threading.Thread(target=self.work, args=(jobs, done), daemon=True).start()

    def work(self, jobs, done):
        for title, cmd in jobs:
            self.q.put(("log", f"--- {title}: start"))
            tail = []
            try:
                self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                             encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
                for raw in self.proc.stdout:
                    text = raw.rstrip()
                    tail = (tail + [text])[-25:]
                    if text.startswith("[refine] progress "):
                        part = text.split()
                        self.q.put(("progress", (float(part[2]), float(part[3]), part[4])))
                    elif text.startswith("[refine]"):
                        self.q.put(("log", text[9:]))
                code = self.proc.wait()
            except OSError as e:
                code, tail = 1, [str(e)]
            if self.cancelled:
                return self.q.put(("done", ("Stopped.", None)))
            if code:
                self.q.put(("log", "\n".join(tail)))
                return self.q.put(("done", (f"{title} failed. See the log.", None)))
        self.q.put(("done", (None, done)))

    def finish(self, text, done):
        self.busy, self.proc = False, None
        self.run_btn.configure(state="normal")
        self.export_btn.configure(state="normal" if self.result else "disabled")
        self.stop_btn.configure(state="disabled")
        self.lock_options(False)
        took = time.perf_counter() - self.started
        self.progress["value"] = 1000 if done else 0
        if text:
            self.say(text)
            self.set_status(("■ " if "Stopped" in text else "✖ ") + text, "idle" if "Stopped" in text else "fail")
            if self.clip is None:
                self.file_label.configure(text="Could not load the file. See the log.")
        if done:
            done()
            stamp = time.strftime("%H:%M:%S")
            if self.job_title == "Refining" and self.result:
                self.set_status(f"✔ Refine done  ({took:.0f} s, {stamp})\nNot saved yet. Click Export when you like it.", "ok")
                self.show_toast("✔ Refine done · check the result, then click Export")
                self.root.bell()
                flash(self.root)
            elif self.job_title == "Exporting":
                self.set_status(f"✔ Export done  ({stamp})\n{os.path.basename(self.exported)}", "ok")
                self.say(f"Saved: {self.exported}")
                self.show_toast("✔ Export done · " + os.path.basename(self.exported))
                self.root.bell()
                flash(self.root)
            else:
                self.set_status("Idle" if self.job_title != "Loading" else "Loaded · choose options and click Run Refine")

    def summary(self, out):
        lines = ["Refine result (not saved yet)"]
        try:
            with open(os.path.splitext(out)[0] + "_report.json", encoding="utf-8") as f:  # next to the kept result
                r = json.load(f)
            b, a = r["before"], r["after"]
            lines.append(f"  Jitter {b['jitter']:.2f} -> {a['jitter']:.2f}")
            if "foot_slide_mean" in b:
                lines.append(f"  Foot sliding in contact {b['foot_slide_mean']:.3f} -> {a['foot_slide_mean']:.3f}")
            if r.get("noise_mm") is not None:
                s_ = r.get("strength", 1.0)
                kind = "clean capture" if s_ < 0.15 else "rough capture" if s_ > 0.85 else "medium quality"
                lines.append(f"  Data quality: {kind} (jitter about {r['noise_mm']:.2f} mm) → strength {100 * s_:.0f}%")
                if s_ < 0.15:
                    lines.append("    The source is already clean: jitter removal and foot locking were skipped.")
                    if isinstance(r.get("physics"), dict):
                        lines.append("    Physics simulation was on and was applied. On a clean capture it can be less")
                        lines.append("    accurate than the source: keep it off unless the body lies on the floor.")
            if "moved_mean_pct" in r:
                lines.append(f"  Change from source: joints moved {r['moved_mean_pct'] * 17:.1f} mm on average (for a 1.7 m body)")
            if r.get("knee_change_deg") is not None:
                lines.append(f"  Knee angle change: up to {r['knee_change_deg']:.0f}° (within the pose limit)")
            if "bone_stretch_mm" in r:
                lines.append(f"  Bone length change: up to {r['bone_stretch_mm']:.3f} mm (kept as in the source)")
            if "jumps_left" in r:
                fixed = f", {r['jumps_smoothed']} fixed automatically" if r.get("jumps_smoothed") else ""
                lines.append(f"  New pops caused by refining: {r['jumps_left']}{fixed}")
            for key, label in (("physics", "Physics simulation"), ("motion_prior", "Motion prior")):
                if isinstance(r.get(key), str) and r[key].startswith("skipped"):
                    lines.append(f"  {label}: skipped ({r[key][9:]})")
        except (OSError, KeyError, ValueError):
            pass
        return "\n".join(lines)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.cancelled = True
            self.proc.terminate()

    def close(self):
        self.stop()
        self.root.destroy()


def selftest(app, root, args):
    """python gui.py in.fbx --selftest shot.png [--run] [--frame N] [--mode M] [--physics]"""
    shot = args[args.index("--selftest") + 1]
    state = dict(ran="--run" not in args)

    def watch():
        if app.busy or app.clip is None:
            return root.after(300, watch)
        if "--fps-to" in args and not state.get("fps"):
            state["fps"] = True
            app.v["fps_to"].set(args[args.index("--fps-to") + 1])
            app.open_input(app.v["input"].get(), keep=True)
            return root.after(300, watch)
        if "--range" in args and not state.get("range"):
            state["range"] = True
            i = args.index("--range")
            app.v["range_a"].set(args[i + 1])
            app.v["range_b"].set(args[i + 2])
            app.entered_range()
        if "--start-at" in args:
            app.v["start_at"].set(args[args.index("--start-at") + 1])
        if "--frame-settings" in args and not state.get("dialog"):
            state["dialog"] = True
            app.frame_settings()
            app.frame_window.grab_release()
        if not state["ran"]:
            state["ran"] = True
            app.v["physics"].set("--physics" in args)
            app.start()
            return root.after(300, watch)
        if "--export" in args and not state.get("exported"):
            state["exported"] = True
            out = args[args.index("--export") + 1]
            filedialog.asksaveasfilename = lambda **kw: out  # no dialog in the self test
            app.export()
            return root.after(300, watch)
        if "--mode" in args:
            app.v["mode"].set(args[args.index("--mode") + 1])
            app.v["trail"].set(True)
            app.rebuild()
        if "--frame" in args:
            app.set_frame(int(args[args.index("--frame") + 1]) - app.clip.frame_start)
        if "--layout" in args:
            app.set_layout(args[args.index("--layout") + 1])
        if "--hotbox" in args:
            app.show_hotbox()
        if "--fit" in args:
            app.frame_view()
        root.attributes("-topmost", True)
        root.update()
        try:
            from PIL import ImageGrab
            x, y = root.winfo_rootx(), root.winfo_rooty()
            ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(shot)
        except Exception as e:
            print("no screenshot:", e)
        print(app.log.get("1.0", "end"))
        root.destroy()
    root.after(500, watch)


def main():
    try:  # sharp text on scaled displays, and window coordinates in real pixels
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:  # an identity of its own, so that the taskbar shows the program's icon and not Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Lissom.MotionRefine")
    except Exception:
        pass
    root = tk.Tk()
    app = App(root)
    args = sys.argv[1:]
    if args and not args[0].startswith("--"):
        root.after(200, lambda: app.open_input(os.path.abspath(args[0])))
    if "--selftest" in args:
        selftest(app, root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
