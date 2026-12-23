"""The look of the window: a dark theme for ttk, drawn with small generated images.

apply(root, k, font) sets everything up; k is the display scaling. The shapes (rounded buttons,
check boxes, slider) are painted with Pillow at four times their size and scaled down, which gives
smooth edges. Without Pillow the same colours are used with square corners.
"""
import tkinter as tk
from tkinter import ttk

import bar_icons

C = dict(
    bg="#1c1c1c",         # panels and bars
    surface="#383838",    # buttons, fields
    hover="#4a4a4a",
    press="#2a2a2a",
    line="#383838",       # separators and outlines
    text="#c8c8c8",
    muted="#808080",
    faint="#5a5a5a",      # disabled
    accent="#0070e0",
    accent_hi="#1a85f0",
    accent_lo="#005bb8",
    accent_dim="#0070e0", # a selected toggle
    field="#0f0f0f",      # log, troughs
    menu="#242424",
    play="#1a1a1a",       # playback bar
    # the options panel: rows of "name | value" under category headers
    row="#242424",
    row_hover="#2a2a2a",
    row_line="#1b1b1b",
    header="#2f2f2f",
    header_hover="#3a3a3a",
)
STATUS = dict(ready="#808080", busy="#9cc8ff", ok="#5ec26a", fail="#ff6b6b")


def dark_title_bar(root):
    """Ask Windows 10/11 for a dark title bar."""
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE, and its number before Windows 10 2004
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass


def hide_when_full(bar, before):
    """A scroll bar that shows only when there is something to scroll, as in the other programs."""
    def place(a, b):
        bar.set(a, b)
        if float(a) <= 0.0 and float(b) >= 1.0:
            bar.pack_forget()
        elif not bar.winfo_manager():
            bar.pack(side="right", fill="y", before=before)
    return place


def soft_frames(style, px, field, edge, focus, off, off_edge, behind):
    """Fields with round corners and scroll bars with a round handle, as in the Qt programs."""
    keep = style.master.soft = []

    def photo(*args, **kw):
        keep.append(tk.PhotoImage(master=style.master, data=bar_icons.box(*args, **kw)))
        return keep[-1]
    size, r = px(24), px(3)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, background=behind)
        style.map(name, background=[])
    style.element_create("Soft.field", "image", photo(size, size, r, field, edge),
                         ("disabled", photo(size, size, r, off, off_edge)), ("focus", photo(size, size, r, field, focus)),
                         ("active", photo(size, size, r, field, "#5a5a5a")), border=r + 1, padding=0, sticky="nswe")
    for name, area in (("TEntry", "Entry"), ("TCombobox", "Combobox")):
        inside = [(area + ".padding", {"expand": "1", "sticky": "nswe", "children": [(area + ".textarea", {"sticky": "nswe"})]})]
        if name == "TCombobox":
            inside.insert(0, (style.layout(name)[0][1]["children"][0][0], {"side": "right", "sticky": ""}))
        style.layout(name, [("Soft.field", {"sticky": "nswe", "children": inside})])
    wide = px(10)
    handle = lambda colour: photo(wide, px(24), px(4), colour, margin=max(1, px(1)))
    style.element_create("Soft.thumb", "image", handle("#575757"), ("pressed", handle("#808080")), ("active", handle("#808080")),
                         border=(0, px(6)), padding=0, sticky="nswe")


def style_menu(menu):
    """Colours of a drop-down menu."""
    menu.configure(font=("Segoe UI", 9), bg=C["menu"], fg=C["text"], activebackground=C["accent"], activeforeground="#ffffff",
                   disabledforeground=C["faint"], selectcolor=C["text"], bd=0, relief="flat", activeborderwidth=0)


def transport_icon(kind, size, colour=(0xec, 0xec, 0xec)):
    """A playback icon as PNG data for tk.PhotoImage: first, back, reverse, play, pause, next, last. Drawn as shapes,
    the same in every program (the characters for them come out as emoji on Windows)."""
    import base64
    import struct
    import zlib
    tri = lambda x0, x1: lambda x, y: 0 <= (x - x0) / (x1 - x0) <= 1 and abs(y - 16) <= 8 * (1 - (x - x0) / (x1 - x0))
    box = lambda x0, w: lambda x, y: x0 <= x <= x0 + w and 8 <= y <= 24
    parts = dict(play=[tri(11, 24)], reverse=[tri(21, 8)], pause=[box(10, 4), box(18, 4)], first=[box(8, 3), tri(23, 11)],
                 last=[tri(9, 21), box(21, 3)], back=[tri(19, 9), box(21, 2.5)], next=[box(8.5, 2.5), tri(13, 23)],
                 down=[lambda x, y: abs(x - 16) <= 7 and abs(y - 20 + abs(x - 16)) <= 2],
                 knob=[lambda x, y: (x - 16) ** 2 + (y - 16) ** 2 <= 256])[kind]
    n, u, rows = 4, 32.0 / size, b""
    for j in range(size):
        rows += b"\0"
        for i in range(size):
            hits = sum(any(p((i + (a + .5) / n) * u, (j + (b + .5) / n) * u) for p in parts) for a in range(n) for b in range(n))
            rows += bytes((*colour, 255 * hits // (n * n)))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class SeekBar(tk.Canvas):
    """The position in the playback bar: a click jumps there, a drag moves it. The same look as in the other programs."""

    def __init__(self, parent, k, bg, seek):
        super().__init__(parent, height=int(18 * k), width=int(60 * k), bg=bg, highlightthickness=0, bd=0)
        self.k, self.seek, self.first, self.last, self.now = k, seek, 0, 0, 0
        self.knob = tk.PhotoImage(data=transport_icon("knob", int(10 * k), (0xe6, 0xe6, 0xe6)))
        self.bind("<Configure>", lambda e: self.show())
        self.bind("<Button-1>", self.pick)
        self.bind("<B1-Motion>", self.pick)

    def show(self, now=None, first=None, last=None):
        self.now = self.now if now is None else now
        self.first = self.first if first is None else first
        self.last = self.last if last is None else last
        r, y, w = self.knob.width() / 2, self.winfo_height() / 2, max(self.winfo_width(), 20)
        x = r + (w - 2 * r) * (self.now - self.first) / max(self.last - self.first, 1)
        self.delete("all")
        for a, b, colour in ((r, w - r, "#101010"), (r, x, "#4a4a4a")):
            if b > a:
                self.create_line(a, y, b, y, fill=colour, width=int(4 * self.k), capstyle="round")
        self.create_image(x, y, image=self.knob)

    def pick(self, e):
        r = self.knob.width() / 2
        if self.last > self.first:
            part = (e.x - r) / max(self.winfo_width() - 2 * r, 1)
            self.seek(self.first + round(min(max(part, 0.0), 1.0) * (self.last - self.first)))


class Painter:
    def __init__(self, k):
        from PIL import Image, ImageDraw, ImageTk
        self.Image, self.Draw, self.Tk, self.k, self.keep = Image, ImageDraw, ImageTk, k, []

    def px(self, v):
        return max(1, int(round(v * self.k)))

    def canvas(self, w, h):
        img = self.Image.new("RGBA", (w * 4, h * 4), (0, 0, 0, 0))  # clear, to sit on any background
        return img, self.Draw.Draw(img)

    def done(self, img, w, h):
        photo = self.Tk.PhotoImage(img.resize((w, h), self.Image.LANCZOS))
        self.keep.append(photo)
        return photo

    def box(self, size, radius, fill, outline=None):
        s, r = self.px(size), self.px(radius)
        img, d = self.canvas(s, s)
        d.rounded_rectangle([0, 0, s * 4 - 1, s * 4 - 1], radius=r * 4, fill=fill, outline=outline, width=4)
        return self.done(img, s, s)

    def check(self, fill, outline, mark=None):
        """A check box with room for the gap to its label on the right."""
        s, gap = self.px(15), self.px(8)
        img, d = self.canvas(s + gap, s)
        d.rounded_rectangle([2, 2, s * 4 - 3, s * 4 - 3], radius=self.px(3) * 4, fill=fill, outline=outline, width=5)
        if mark:
            u = s * 4 / 18.0
            d.line([(4.6 * u, 9.4 * u), (7.8 * u, 12.4 * u), (13.4 * u, 6.0 * u)], fill=mark, width=int(2.0 * u), joint="curve")
        return self.done(img, s + gap, s)

    def knob(self, fill, ring):
        s = self.px(12)
        img, d = self.canvas(s, s)
        d.ellipse([2, 2, s * 4 - 3, s * 4 - 3], fill=ring)
        d.ellipse([5, 5, s * 4 - 6, s * 4 - 6], fill=fill)
        return self.done(img, s, s)

    def bar(self, fill):
        w, h = self.px(16), self.px(16)
        img, d = self.canvas(w, h)
        t = self.px(4) * 4
        d.rounded_rectangle([0, (h * 4 - t) // 2, w * 4 - 1, (h * 4 + t) // 2], radius=t // 2, fill=fill)
        return self.done(img, w, h)


def apply(root, k, font):
    """Install the theme. Returns the status colours for the caller's own labels."""
    px = lambda v: max(1, int(round(v * k)))
    s = ttk.Style(root)
    s.theme_use("clam")
    root.configure(bg=C["bg"])
    base = (font, 9)
    root.option_add("*Font", base)  # for everything that names no font; Windows would use Malgun Gothic on a Korean one
    s.configure(".", background=C["bg"], foreground=C["text"], font=base, bordercolor=C["line"],
                troughcolor=C["field"], focuscolor=C["bg"], lightcolor=C["bg"], darkcolor=C["bg"],
                selectbackground=C["accent"], selectforeground="#ffffff", insertcolor=C["text"])
    s.map(".", foreground=[("disabled", C["faint"])])
    for name in ("TFrame", "TLabel"):
        s.configure(name, background=C["bg"])
    s.configure("Title.TLabel", font=("Segoe UI Semibold", 11))
    s.configure("Head.TLabel", font=("Segoe UI Semibold", 9), foreground=C["muted"])
    s.configure("Hint.TLabel", foreground=C["muted"], font=(font, 9))
    s.configure("Value.TLabel", foreground=C["accent_hi"], font=("Segoe UI Semibold", 9))
    s.configure("File.TLabel", foreground=C["muted"])
    s.configure("TSeparator", background=C["line"])

    try:
        p = Painter(k)
    except Exception:
        p = None
    root._theme_images = p.keep if p else []

    def element(name, normal, *states, **kw):
        s.element_create(name, "image", normal, *states, **kw)

    edge = px(8)
    if p:
        b = lambda fill, outline=None, radius=3: p.box(24, radius, fill, outline)
        t = lambda fill, outline: b(fill, outline, 2)  # viewport header and playback bar, as in the other programs
        element("Mo.button", b(C["surface"], C["line"]), ("disabled", b(C["bg"], C["line"])),
                ("pressed", b(C["press"], C["line"])), ("active", b(C["hover"], "#4a4a4a")), border=edge, padding=0, sticky="nsew")
        element("Mo.accent", b(C["accent"]), ("disabled", b(C["surface"], C["line"])),
                ("pressed", b(C["accent_lo"])), ("active", b(C["accent_hi"])), border=edge, padding=0, sticky="nsew")
        element("Mo.toggle", t("#2c2c2c", "#1a1a1a"), ("disabled", "selected", t("#242424", "#1a1a1a")), ("disabled", t("#242424", "#1a1a1a")),
                ("selected", "active", t(C["accent_hi"], "#005bb8")), ("selected", t(C["accent_dim"], "#005bb8")),
                ("active", t("#3a3a3a", "#1a1a1a")), border=edge, padding=0, sticky="nsew")
        element("Mo.tool", t(C["surface"], "#1a1a1a"), ("disabled", t("#242424", "#1a1a1a")),
                ("pressed", t(C["press"], "#1a1a1a")), ("active", t(C["hover"], "#1a1a1a")), border=edge, padding=0, sticky="nsew")
        element("Mo.main", b(C["accent"], "#005bb8"), ("disabled", b("#26384d", "#1f2d3d")),
                ("pressed", b(C["accent_lo"])), ("active", b(C["accent_hi"])), border=edge, padding=0, sticky="nsew")
        element("Mo.flat", b(C["bg"]), ("pressed", b(C["press"])), ("active", b(C["hover"])), border=edge, padding=0, sticky="nsew")
        element("Mo.check", p.check(C["field"], "#4a4a4a"),
                ("disabled", "selected", p.check(C["press"], C["press"], C["faint"])),
                ("disabled", p.check(C["bg"], C["line"])),
                ("selected", "active", p.check(C["accent_hi"], C["accent_hi"], "#ffffff")),
                ("selected", p.check(C["accent"], C["accent"], "#ffffff")),
                ("active", p.check(C["field"], C["accent"])), sticky="w")
        element("Mo.Scale.trough", p.bar("#101010"), ("disabled", p.bar("#1b1b1b")), border=(px(6), 0), sticky="ew")
        element("Mo.Scale.slider", p.knob("#e6e6e6", "#e6e6e6"), ("disabled", p.knob(C["faint"], C["faint"])),
                ("active", p.knob("#ffffff", "#ffffff")), sticky="")
        body = lambda el, kind: [(el, {"sticky": "nsew", "children": [
            (kind + ".padding", {"sticky": "nsew", "children": [(kind + ".label", {"sticky": ""})]})]})]
        s.layout("TButton", body("Mo.button", "Button"))
        s.layout("Accent.TButton", body("Mo.accent", "Button"))
        s.layout("Flat.TButton", body("Mo.flat", "Button"))
        s.layout("Bar.TButton", body("Mo.flat", "Button"))
        s.layout("Tool.TButton", body("Mo.tool", "Button"))
        element("Mo.head", b(C["surface"], "#1a1a1a"), ("pressed", b(C["press"], "#1a1a1a")), ("active", b(C["hover"], "#1a1a1a")),
                border=edge, padding=0, sticky="nsew")
        s.layout("Header.TButton", body("Mo.head", "Button"))
        s.layout("Play.TButton", body("Mo.tool", "Button"))
        s.layout("Bar.Accent.TButton", body("Mo.main", "Button"))
        s.layout("Toggle.TRadiobutton", body("Mo.toggle", "Radiobutton"))
        s.layout("Toggle.TCheckbutton", body("Mo.toggle", "Checkbutton"))
        s.layout("TMenubutton", body("Mo.flat", "Menubutton"))
        s.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nsew", "children": [
            ("Mo.check", {"side": "left", "sticky": ""}), ("Checkbutton.label", {"side": "left", "sticky": "nsew"})]})])
        s.layout("Horizontal.TScale", [("Mo.Scale.trough", {"sticky": "ew"}), ("Mo.Scale.slider", {"side": "left", "sticky": ""})])
    else:  # no Pillow: flat colours
        for name, col in (("TButton", C["surface"]), ("Flat.TButton", C["bg"]), ("Bar.TButton", C["bg"]), ("TMenubutton", C["bg"]),
                          ("Toggle.TRadiobutton", C["bg"]), ("Toggle.TCheckbutton", C["bg"])):
            s.configure(name, background=col, relief="flat", borderwidth=1)
            s.map(name, background=[("selected", C["accent_dim"]), ("pressed", C["press"]), ("active", C["hover"])])
        s.configure("Accent.TButton", background=C["accent"], relief="flat")
        s.map("Accent.TButton", background=[("disabled", C["surface"]), ("pressed", C["accent_lo"]), ("active", C["accent_hi"])])
        s.map("TCheckbutton", indicatorcolor=[("selected", C["accent"]), ("!selected", C["field"])])

    s.configure("TButton", padding=(px(12), px(5)), anchor="center", width=-6)
    s.configure("Header.TButton", padding=(px(9), 0), font=(font, 9), foreground="#e0e0e0", background=C["header"], width=0)
    s.map("Header.TButton", background=[("disabled", C["header"]), ("pressed", C["header"]), ("active", C["header"])])
    s.configure("Flat.TButton", padding=(px(8), px(4)), anchor="center", font=(font, 9))
    s.configure("Accent.TButton", padding=(px(12), px(7)), anchor="center", font=("Segoe UI Semibold", 9), foreground="#ffffff")
    s.map("Accent.TButton", foreground=[("disabled", C["faint"])])
    # the top bar: 10 pt, as in every program; everything else is 9 pt
    s.configure("Bar.TMenubutton", font=(font, 10))
    s.configure("Bar.TButton", space=px(6), padding=(px(10), px(4)), width=0, font=(font, 10), foreground="#d8d8d8")
    s.configure("Bar.Accent.TButton", space=px(6), padding=(px(9), px(4), px(14), px(4)), width=0, font=("Segoe UI Semibold", 10), foreground="#ffffff")
    s.map("Bar.Accent.TButton", foreground=[("disabled", "#7c8794")])
    s.configure("Big.TButton", padding=(px(12), px(7)), anchor="center", font=("Segoe UI Semibold", 9))
    s.configure("Tool.TButton", padding=(px(9), px(3)), width=0, font=(font, 9))  # viewport header and playback bar
    s.configure("Play.TButton", padding=(px(10), px(3)), width=0)  # 40 px wide, as in every program
    s.configure("Toggle.TRadiobutton", padding=(px(9), px(3)), foreground="#cfcfcf", font=(font, 9))
    s.configure("Toggle.TCheckbutton", padding=(px(9), px(3)), foreground="#cfcfcf", font=(font, 9))
    for name in ("Toggle.TRadiobutton", "Toggle.TCheckbutton"):
        s.map(name, foreground=[("disabled", C["faint"]), ("selected", "#ffffff"), ("active", "#ffffff")])
    s.configure("TMenubutton", padding=(px(10), px(4)), foreground=C["text"], width=0)
    s.configure("TCheckbutton", padding=(0, px(1)))
    s.configure("Play.TCheckbutton", background=C["play"])
    s.map("TCheckbutton", foreground=[("disabled", C["faint"])])
    if p:  # the pictures are clear around their shapes: keep what is behind them the same in every state
        kinds = ("TButton", "Accent.TButton", "Big.TButton", "Flat.TButton", "TMenubutton", "Toggle.TRadiobutton",
                 "Toggle.TCheckbutton", "TCheckbutton", "Horizontal.TScale")
        for prefix, bg in (("", C["bg"]), ("Row.", C["row"]), ("RowHover.", C["row_hover"])):
            for name in kinds:
                s.configure(prefix + name, background=bg)
                s.map(prefix + name, background=[("disabled", bg), ("pressed", bg), ("active", bg)])
        for name in ("Play.TButton", "Play.TCheckbutton"):
            s.configure(name, background=C["play"])
            s.map(name, background=[("disabled", C["play"]), ("pressed", C["play"]), ("active", C["play"])])

    s.configure("Horizontal.TProgressbar", troughcolor=C["field"], background=C["accent"], bordercolor=C["field"],
                lightcolor=C["accent"], darkcolor=C["accent"], thickness=px(8))
    root._down = [tk.PhotoImage(data=transport_icon("down", px(16), c)) for c in ((0xc8,) * 3, (0x5a,) * 3)]
    s.element_create("Mo.down", "image", root._down[0], ("disabled", root._down[1]), padding=0)
    s.layout("TCombobox", [("Combobox.field", {"sticky": "nswe", "children": [("Mo.down", {"side": "right", "sticky": ""})]})])
    soft_frames(s, px, C["field"], C["line"], C["accent"], "#1b1b1b", "#2c2c2c", C["row"])
    s.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Soft.thumb", {"expand": "1", "sticky": "nsew"})]})])
    s.configure("Vertical.TScrollbar", troughcolor="#151515", background="#575757", bordercolor="#151515",
                lightcolor="#575757", darkcolor="#575757", gripcount=0, gripsize=0, width=px(10), arrowsize=px(10))
    s.map("Vertical.TScrollbar", background=[("active", "#808080")], lightcolor=[("active", "#808080")],
          darkcolor=[("active", "#808080")])
    s.configure("TCombobox", fieldbackground=C["field"], foreground=C["text"],
                arrowcolor=C["muted"], bordercolor=C["line"], lightcolor=C["field"], darkcolor=C["field"],
                selectbackground=C["field"], selectforeground=C["text"], padding=(px(6), px(3)), arrowsize=px(12))
    s.map("TCombobox", fieldbackground=[("readonly", C["field"])],
          selectbackground=[("readonly", C["field"])], selectforeground=[("readonly", C["text"])],
          bordercolor=[("focus", C["accent"])])
    s.configure("TEntry", fieldbackground=C["field"], foreground=C["text"], bordercolor=C["line"],
                lightcolor=C["surface"], darkcolor=C["surface"], insertcolor=C["text"], padding=(px(4), px(3)))
    s.map("TEntry", bordercolor=[("focus", C["accent"])], lightcolor=[("focus", C["surface"])],
          foreground=[("disabled", C["faint"])])
    for key, value in (("background", C["menu"]), ("foreground", C["text"]), ("selectBackground", C["accent"]),
                       ("selectForeground", "#ffffff"), ("borderWidth", 0), ("font", (font, 9))):
        root.option_add("*TCombobox*Listbox." + key, value)
    return STATUS
