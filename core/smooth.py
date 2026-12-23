"""Temporal clean-up of per-channel signals shaped (F, C). Time is axis 0."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def hampel(x, k=3, nsig=4.0, eps=1e-4):
    """Replace single-frame pops with the local median.

    A sample counts as a pop when it sits more than `nsig` robust standard
    deviations from the median of its 2k+1 neighbourhood. Ramps and smooth
    peaks are left alone, so fast motion is not flattened.
    """
    if x.shape[0] < 2 * k + 1:
        return x
    pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    win = sliding_window_view(pad, 2 * k + 1, axis=0)
    med = np.median(win, -1)
    mad = np.median(np.abs(win - med[..., None]), -1)
    bad = np.abs(x - med) > nsig * 1.4826 * mad + eps
    return np.where(bad, med, x)


def find_pops(step, dist, longest, least, ratio=3.0):
    """Runs of frames that leap away and leap back: [(channel, first, end_exclusive)].

    `step` [F, C] is the change from the frame before, `dist(a, b)` [C] the distance between two frames. Real movement
    has to speed up and slow down, so the frames next to a fast one are fast too. A tracking error is there from one
    frame to the next and gone the same way, while the motion on both sides of it is calm and carries on together.
    """
    F, C = step.shape
    found, taken = [], np.zeros((F + 1, C), bool)
    if F < 7:
        return found
    big = step > least
    for n in range(1, min(longest, F - 5) + 1):
        f = np.arange(3, F - n - 2)
        calm = np.maximum(np.maximum(step[f - 1], step[f - 2]), np.maximum(step[f + n + 1], step[f + n + 2]))
        enter, leave = step[f], step[f + n]
        hit = big[f] & big[f + n] & (np.minimum(enter, leave) > ratio * calm + 0.25 * least)
        for i, c in zip(*np.nonzero(hit)):
            s, e = int(f[i]), int(f[i]) + n
            if taken[s:e, c].any():
                continue
            across = dist(s - 1, e)[c]
            away = max(max(dist(s - 1, k)[c], dist(e, k)[c]) for k in range(s, e))
            if across < 0.5 * away:
                found.append((int(c), s, e))
                taken[s:e, c] = True
    return found


def bridge(x, s, e):
    """Fill frames [s, e) of x [F, C] with a curve that carries on the movement before and after them."""
    n = e - s + 1.0
    u = ((np.arange(s, e) - s + 1.0) / n)[:, None]
    m0, m1 = (x[s - 1] - x[s - 3]) / 2 * n, (x[e + 2] - x[e]) / 2 * n
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * x[s - 1] + (u ** 3 - 2 * u ** 2 + u) * m0
            + (3 * u ** 2 - 2 * u ** 3) * x[e] + (u ** 3 - u ** 2) * m1)


def lean(x, weight, stiffness):
    """The smoothest curve through x [F, C] that heeds each frame by its `weight` [F]: frames with little weight follow
    their neighbours' movement (a curve of least bending, minimising sum w (x - y)^2 + stiffness * sum y''^2)."""
    F = len(x)
    if F < 4:
        return x
    D = np.diff(np.eye(F), 2, axis=0)
    return np.linalg.solve(np.diag(weight) + stiffness * D.T @ D, weight[:, None] * x)


def savgol(x, window, order=3):
    """Savitzky-Golay smoothing: a local polynomial fit, which keeps the
    height of peaks far better than a moving average of the same width."""
    F = x.shape[0]
    window = min(window, F if F % 2 else F - 1)
    if window <= order + 1:
        return x
    half = window // 2
    t = np.arange(-half, half + 1)
    kernel = np.linalg.pinv(np.vander(t, order + 1, increasing=True))[0]
    left = 2 * x[0] - x[half:0:-1]
    right = 2 * x[-1] - x[-2:-half - 2:-1]
    pad = np.concatenate([left, x, right], 0)
    return sliding_window_view(pad, window, axis=0) @ kernel


def gaussian(x, sigma):
    if sigma <= 0 or x.shape[0] < 3:
        return x
    half = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    pad = np.pad(x, ((half, half), (0, 0)), mode="edge")
    return sliding_window_view(pad, 2 * half + 1, axis=0) @ kernel
