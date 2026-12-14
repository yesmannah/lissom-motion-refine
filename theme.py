"""The look of the window: a dark theme for ttk, drawn with small generated images.

apply(root, k, font) sets everything up; k is the display scaling. The shapes (rounded buttons,
check boxes, slider) are painted with Pillow at four times their size and scaled down, which gives
smooth edges. Without Pillow the same colours are used with square corners.
"""
import tkinter as tk
from tkinter import ttk

C = dict(
    bg="#1c1d20",         # panels and bars
    surface="#26282c",    # buttons, fields
    hover="#31343a",
    press="#3a3e45",
    line="#33363c",       # separators and outlines
    text="#e4e6ea",
    muted="#9096a0",
    faint="#5a5f68",      # disabled
    accent="#4b8bff",
    accent_hi="#66a0ff",
    accent_lo="#3a74e0",
    accent_dim="#243a63", # a selected toggle
    field="#141517",      # log, troughs
    menu="#26282c",
)
STATUS = dict(idle=("#26282c", "#9096a0"), busy=("#3a3115", "#f3c969"),
              ok=("#17382a", "#7fe0a2"), fail=("#44222a", "#ff97a5"))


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


def style_menu(menu):
    """Colours of a drop-down menu."""
    menu.configure(bg=C["menu"], fg=C["text"], activebackground=C["accent"], activeforeground="#ffffff",
                   disabledforeground=C["faint"], selectcolor=C["text"], bd=0, relief="flat", activeborderwidth=0)


class Painter:
    def __init__(self, k):
        from PIL import Image, ImageDraw, ImageTk
        self.Image, self.Draw, self.Tk, self.k, self.keep = Image, ImageDraw, ImageTk, k, []

    def px(self, v):
        return max(1, int(round(v * self.k)))

    def canvas(self, w, h):
        img = self.Image.new("RGB", (w * 4, h * 4), C["bg"])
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
        s, gap = self.px(18), self.px(8)
        img, d = self.canvas(s + gap, s)
        d.rounded_rectangle([2, 2, s * 4 - 3, s * 4 - 3], radius=self.px(5) * 4, fill=fill, outline=outline, width=5)
        if mark:
            u = s * 4 / 18.0
            d.line([(4.6 * u, 9.4 * u), (7.8 * u, 12.4 * u), (13.4 * u, 6.0 * u)], fill=mark, width=int(2.0 * u), joint="curve")
        return self.done(img, s + gap, s)

    def knob(self, fill, ring):
        s = self.px(16)
        img, d = self.canvas(s, s)
        d.ellipse([2, 2, s * 4 - 3, s * 4 - 3], fill=ring)
        d.ellipse([14, 14, s * 4 - 15, s * 4 - 15], fill=fill)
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
    base = (font, 10)
    s.configure(".", background=C["bg"], foreground=C["text"], font=base, bordercolor=C["line"],
                troughcolor=C["field"], focuscolor=C["bg"], lightcolor=C["bg"], darkcolor=C["bg"],
                selectbackground=C["accent"], selectforeground="#ffffff", insertcolor=C["text"])
    s.map(".", foreground=[("disabled", C["faint"])])
    for name in ("TFrame", "TLabel"):
        s.configure(name, background=C["bg"])
    s.configure("Title.TLabel", font=(font, 13, "bold"))
    s.configure("Head.TLabel", font=(font, 9, "bold"), foreground=C["muted"])
    s.configure("Hint.TLabel", foreground=C["muted"], font=(font, 9))
    s.configure("Value.TLabel", foreground=C["accent_hi"], font=(font, 9, "bold"))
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
        b = lambda fill, outline=None: p.box(24, 6, fill, outline)
        element("Mo.button", b(C["surface"], C["line"]), ("disabled", b(C["bg"], C["line"])),
                ("pressed", b(C["press"], C["line"])), ("active", b(C["hover"], "#454952")), border=edge, padding=0, sticky="nsew")
        element("Mo.accent", b(C["accent"]), ("disabled", b(C["surface"], C["line"])),
                ("pressed", b(C["accent_lo"])), ("active", b(C["accent_hi"])), border=edge, padding=0, sticky="nsew")
        element("Mo.toggle", b(C["bg"]), ("disabled", "selected", b(C["surface"])), ("disabled", b(C["bg"])),
                ("selected", "active", b("#2c4a80", C["accent"])), ("selected", b(C["accent_dim"], C["accent"])),
                ("active", b(C["hover"])), border=edge, padding=0, sticky="nsew")
        element("Mo.flat", b(C["bg"]), ("pressed", b(C["press"])), ("active", b(C["hover"])), border=edge, padding=0, sticky="nsew")
        element("Mo.check", p.check(C["field"], "#4a4e57"),
                ("disabled", "selected", p.check(C["press"], C["press"], C["faint"])),
                ("disabled", p.check(C["bg"], C["line"])),
                ("selected", "active", p.check(C["accent_hi"], C["accent_hi"], "#ffffff")),
                ("selected", p.check(C["accent"], C["accent"], "#ffffff")),
                ("active", p.check(C["field"], C["accent"])), sticky="w")
        element("Mo.Scale.trough", p.bar("#3a3e45"), ("disabled", p.bar(C["surface"])), border=(px(6), 0), sticky="ew")
        element("Mo.Scale.slider", p.knob(C["accent"], C["bg"]), ("disabled", p.knob(C["faint"], C["bg"])),
                ("pressed", p.knob("#ffffff", C["accent"])), ("active", p.knob(C["accent_hi"], C["bg"])), sticky="")
        body = lambda el, kind: [(el, {"sticky": "nsew", "children": [
            (kind + ".padding", {"sticky": "nsew", "children": [(kind + ".label", {"sticky": ""})]})]})]
        s.layout("TButton", body("Mo.button", "Button"))
        s.layout("Accent.TButton", body("Mo.accent", "Button"))
        s.layout("Flat.TButton", body("Mo.flat", "Button"))
        s.layout("Toggle.TRadiobutton", body("Mo.toggle", "Radiobutton"))
        s.layout("Toggle.TCheckbutton", body("Mo.toggle", "Checkbutton"))
        s.layout("TMenubutton", body("Mo.flat", "Menubutton"))
        s.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nsew", "children": [
            ("Mo.check", {"side": "left", "sticky": ""}), ("Checkbutton.label", {"side": "left", "sticky": "nsew"})]})])
        s.layout("Horizontal.TScale", [("Mo.Scale.trough", {"sticky": "ew"}), ("Mo.Scale.slider", {"side": "left", "sticky": ""})])
    else:  # no Pillow: flat colours
        for name, col in (("TButton", C["surface"]), ("Flat.TButton", C["bg"]), ("TMenubutton", C["bg"]),
                          ("Toggle.TRadiobutton", C["bg"]), ("Toggle.TCheckbutton", C["bg"])):
            s.configure(name, background=col, relief="flat", borderwidth=1)
            s.map(name, background=[("selected", C["accent_dim"]), ("pressed", C["press"]), ("active", C["hover"])])
        s.configure("Accent.TButton", background=C["accent"], relief="flat")
        s.map("Accent.TButton", background=[("disabled", C["surface"]), ("pressed", C["accent_lo"]), ("active", C["accent_hi"])])
        s.map("TCheckbutton", indicatorcolor=[("selected", C["accent"]), ("!selected", C["field"])])

    s.configure("TButton", padding=(px(12), px(5)), anchor="center", width=-6)
    s.configure("Flat.TButton", padding=(px(8), px(4)), anchor="center", font=(font, 10))
    s.configure("Accent.TButton", padding=(px(12), px(7)), anchor="center", font=(font, 11, "bold"), foreground="#ffffff")
    s.map("Accent.TButton", foreground=[("disabled", C["faint"])])
    s.configure("Big.TButton", padding=(px(12), px(7)), anchor="center", font=(font, 11, "bold"))
    s.configure("Toggle.TRadiobutton", padding=(px(11), px(4)), foreground=C["muted"])
    s.configure("Toggle.TCheckbutton", padding=(px(10), px(4)), foreground=C["muted"])
    for name in ("Toggle.TRadiobutton", "Toggle.TCheckbutton"):
        s.map(name, foreground=[("disabled", C["faint"]), ("selected", "#ffffff"), ("active", C["text"])])
    s.configure("TMenubutton", padding=(px(10), px(4)), foreground=C["text"], width=0)
    s.configure("TCheckbutton", padding=(0, px(1)))
    s.map("TCheckbutton", background=[("active", C["bg"])], foreground=[("disabled", C["faint"])])

    s.configure("Horizontal.TProgressbar", troughcolor=C["field"], background=C["accent"], bordercolor=C["field"],
                lightcolor=C["accent"], darkcolor=C["accent"], thickness=px(6))
    s.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nsew"})]})])
    s.configure("Vertical.TScrollbar", troughcolor=C["field"], background="#3a3e45", bordercolor=C["field"],
                lightcolor="#3a3e45", darkcolor="#3a3e45", gripcount=0, width=px(10), arrowsize=px(10))
    s.map("Vertical.TScrollbar", background=[("active", "#4a4f58")], lightcolor=[("active", "#4a4f58")],
          darkcolor=[("active", "#4a4f58")])
    s.configure("TCombobox", fieldbackground=C["surface"], background=C["surface"], foreground=C["text"],
                arrowcolor=C["muted"], bordercolor=C["line"], lightcolor=C["surface"], darkcolor=C["surface"],
                selectbackground=C["surface"], selectforeground=C["text"], padding=(px(6), px(3)), arrowsize=px(12))
    s.map("TCombobox", fieldbackground=[("readonly", C["surface"])], background=[("active", C["hover"])],
          selectbackground=[("readonly", C["surface"])], selectforeground=[("readonly", C["text"])],
          bordercolor=[("focus", C["accent"])])
    s.configure("TEntry", fieldbackground=C["surface"], foreground=C["text"], bordercolor=C["line"],
                lightcolor=C["surface"], darkcolor=C["surface"], insertcolor=C["text"], padding=(px(4), px(3)))
    s.map("TEntry", bordercolor=[("focus", C["accent"])], lightcolor=[("focus", C["surface"])],
          foreground=[("disabled", C["faint"])])
    for key, value in (("background", C["menu"]), ("foreground", C["text"]), ("selectBackground", C["accent"]),
                       ("selectForeground", "#ffffff"), ("borderWidth", 0), ("font", (font, 10))):
        root.option_add("*TCombobox*Listbox." + key, value)
    return STATUS
