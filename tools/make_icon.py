"""Draws the program icon (icon.ico next to gui.py): python tools/make_icon.py [preview.png]

A running figure, white on violet.
Drawn large and scaled down, so every size in the .ico has smooth edges.
"""
import math
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 1024
TOP, BOTTOM = (150, 118, 255), (88, 62, 214)


def draw():
    grad = Image.new("RGB", (N, N))
    px = grad.load()
    for y in range(N):
        t = y / (N - 1)
        row = tuple(int(a + (b - a) * t) for a, b in zip(TOP, BOTTOM))
        for x in range(N):
            px[x, y] = row
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * 0.23), fill=255)
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    white = (255, 255, 255, 255)

    def limb(points, width):
        """A chain of segments with round ends and joints."""
        r = width * N / 2
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            d.line([(x0 * N, y0 * N), (x1 * N, y1 * N)], fill=white, width=int(2 * r))
        for x, y in points:
            d.ellipse([x * N - r, y * N - r, x * N + r, y * N + r], fill=white)

    # a figure in mid stride, leaning into the run
    x, y, r = 0.615, 0.235, 0.088
    d.ellipse([(x - r) * N, (y - r) * N, (x + r) * N, (y + r) * N], fill=white)       # head
    limb([(0.555, 0.385), (0.470, 0.585)], 0.125)                                     # body
    limb([(0.560, 0.390), (0.670, 0.480), (0.790, 0.415)], 0.070)                     # arm in front
    limb([(0.540, 0.390), (0.400, 0.410), (0.315, 0.520)], 0.070)                     # arm behind
    limb([(0.480, 0.590), (0.610, 0.690), (0.560, 0.850)], 0.082)                     # leg in front
    limb([(0.460, 0.590), (0.350, 0.720), (0.185, 0.725)], 0.082)                     # leg behind
    return img


if __name__ == "__main__":
    img = draw()
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    img.resize((256, 256), Image.LANCZOS).save(os.path.join(HERE, "icon.ico"), sizes=[(s, s) for s in sizes])
    if len(sys.argv) > 1:  # the large icon and the small sizes side by side, to look at
        sheet = Image.new("RGBA", (256 + 20 + 64 + 20 + 32 + 20 + 16 + 40, 296), (28, 29, 32, 255))
        x = 20
        for s in (256, 64, 32, 16):
            small = img.resize((s, s), Image.LANCZOS)
            sheet.paste(small, (x, 20), small)
            x += s + 20
        sheet.save(sys.argv[1])
    print("wrote icon.ico")
