"""Rules the refinement has to keep. Run with `python -m pytest tests` or `python tests/test_pipeline.py`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import pipeline, xform as X  # noqa: E402

NAMES = ["Hips", "Spine", "LeftArm", "LeftForeArm", "LeftHand",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe", "RightUpLeg", "RightLeg", "RightFoot", "RightToe"]
PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11]
OFFSETS = np.array([[0, 0, .9], [0, 0, .5], [.2, 0, 0], [.3, 0, 0], [.25, 0, 0],
                    [.1, 0, 0], [0, 0, -.42], [0, 0, -.4], [0, -.15, -.06], [-.1, 0, 0], [0, 0, -.42], [0, 0, -.4], [0, -.15, -.06]])
FPS = 30.0


def turn(axis, angle):
    angle = np.asarray(angle, float)
    return X.axis_angle(np.broadcast_to(np.asarray(axis, float), angle.shape + (3,)), angle)


def motion(frames=150, mirror=None):
    """Somebody standing, bending the knees a little and waving an arm."""
    s = np.linspace(0, 4 * np.pi, frames)
    L = np.tile(np.eye(4), (frames, len(NAMES), 1, 1))
    L[:, :, :3, 3] = OFFSETS
    bend = 0.25 + 0.1 * np.sin(s / 2)
    for up in (5, 9):
        L[:, up, :3, :3] = turn([1, 0, 0], -bend)
        L[:, up + 1, :3, :3] = turn([1, 0, 0], 2 * bend)
        L[:, up + 2, :3, :3] = turn([1, 0, 0], -bend)
    L[:, 0, 2, 3] = 0.42 * np.cos(bend) + 0.40 * np.cos(bend) + 0.08
    L[:, 0, 1, 3] = 0.42 * np.sin(bend) - 0.40 * np.sin(bend)
    L[:, 2, :3, :3] = turn([0, 1, 0], 0.6 * np.sin(s))
    if mirror is not None:
        L[:, mirror, :3, 0] *= -1.0
    rest = np.tile(np.eye(4), (len(NAMES), 1, 1))
    rest[:, :3, 3] = OFFSETS
    return dict(names=NAMES, parents=PARENTS, rest=X.fk(rest[None], PARENTS)[0], pose=X.fk(L, PARENTS),
                obj=np.tile(np.eye(4), (frames, 1, 1)), fps=FPS)


def damaged(data, change):
    L = X.to_local(data["pose"], PARENTS)
    change(L)
    return dict(data, pose=X.fk(L, PARENTS))


def error(a, b):
    return np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1)


def refine(data, **cfg):
    return pipeline.run(data, cfg, log=lambda *_: None)


def test_a_clean_motion_is_left_alone():
    data = motion()
    out = refine(data)
    assert out["report"]["pops_repaired"] == 0
    assert error(out["pose"], data["pose"]).max() < 1e-6


def test_a_leap_is_repaired_even_in_a_clean_motion():
    data = motion()
    for length in (1, 3, 8):
        def leap(L):
            L[60:60 + length, 2, :3, :3] = L[60:60 + length, 2, :3, :3] @ turn([0, 0, 1], np.radians(50.0))
        bad = damaged(data, leap)
        assert error(bad["pose"], data["pose"]).max() > 0.2
        out = refine(bad)
        assert out["report"]["pops_repaired"] == 1
        assert error(out["pose"], data["pose"]).max() < 0.02
        kept = refine(bad, despike=False)
        assert error(kept["pose"], bad["pose"]).max() < 1e-6


def test_a_fast_strike_is_not_taken_for_a_leap():
    data = motion()

    def strike(L):
        up = np.exp(-0.5 * ((np.arange(len(L)) - 60) / 2.5) ** 2)  # there and back in a quarter of a second
        L[:, 2, :3, :3] = L[:, 2, :3, :3] @ turn([0, 0, 1], np.radians(90.0) * up)
    fast = damaged(data, strike)
    out = refine(fast)
    assert out["report"]["pops_repaired"] == 0
    assert error(out["pose"], fast["pose"]).max() < 1e-6


def test_slow_wavering_counts_as_a_rough_capture():
    data = motion()
    s = np.arange(150) / FPS

    def waver(L):
        L[:, 0, 0, 3] += 0.02 * np.sin(2 * np.pi * 2.0 * s)
        L[:, 0, 1, 3] += 0.02 * np.cos(2 * np.pi * 2.0 * s)
    bad = damaged(data, waver)
    out = refine(bad)
    assert out["report"]["strength"] > 0.9
    foot = lambda G: np.linalg.norm(np.diff(G[:, 7, :2, 3], axis=0), axis=-1).mean()
    assert foot(out["pose"]) < 0.2 * foot(bad["pose"])


def test_mirrored_bones_survive():
    data = motion(mirror=2)
    out = refine(data)
    assert error(out["pose"], data["pose"]).max() < 1e-6
    rng = np.random.default_rng(0)

    def shake(L):
        L[:, :, :3, :3] = L[:, :, :3, :3] @ X.axis_angle(X.normalize(rng.normal(size=L.shape[:2] + (3,))),
                                                         np.radians(1.5) * rng.normal(size=L.shape[:2]))
    bad = damaged(data, shake)
    out = refine(bad, footlock=False)
    assert error(out["pose"], data["pose"]).mean() < 0.7 * error(bad["pose"], data["pose"]).mean()


def test_an_arm_the_camera_did_not_see_follows_its_movement():
    data = motion()

    def slip(L):
        fade = np.sin(np.linspace(0, np.pi, 14)[1:-1])
        L[60:72, 2, :3, :3] = L[60:72, 2, :3, :3] @ turn([0, 0, 1], 0.7 * fade)
    bad = damaged(data, slip)
    seen = np.full(bad["pose"].shape[:2], 0.95)
    seen[60:72, 2] = 0.4
    told, untold = refine(dict(bad, seen=seen)), refine(bad)
    arm = lambda out: error(out["pose"], data["pose"])[60:72, 3:5].mean()
    assert told["report"]["unseen_filled"] == 12
    assert arm(told) < 0.6 * arm(untold), (arm(told), arm(untold))


def test_what_was_seen_and_unusable_visibility_change_nothing():
    data = motion()
    plain = refine(data)["pose"]
    shape = data["pose"].shape[:2]
    for seen in (np.full(shape, 0.95), np.full(shape, np.nan), np.zeros((3, 2)), np.zeros(shape)):
        assert np.abs(refine(dict(data, seen=seen))["pose"] - plain).max() < 1e-9


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
