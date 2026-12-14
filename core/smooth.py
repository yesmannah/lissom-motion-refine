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
