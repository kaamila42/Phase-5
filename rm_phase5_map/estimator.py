"""The Kalman filter of the brief over x = (D, s, y2, y3), stage by stage.

Stage 2 - initialise (K6-K10)
    K6   R = sigma_rel^2
    K7   D = D_r, variance sigma_r^2           the range enters here, once
    K8   s = s_o, variance sigma_s^2           the odometry enters here, once
    K9   y_i = (D - s) tan z, z from the first halfway picture; variance 0.300^2 m^2
    K10  P = diag(sigma_r^2, sigma_s^2, 0.300^2, 0.300^2)

Stage 3 - predict (K11): x_bar = x, P_bar = P.  Nothing moves; no motion model, no Q.

Stage 4 - correct, one relative bearing at a time (K12-K24)
    K13  a = D_bar at the start, a = D_bar - s_bar at halfway
    K14  q = a^2 + y_i^2
    K15  h = atan2(y_i, a)
    K16  e = wrap(z - h)
    K17  H = [-y_i/q, +y_i/q at halfway (0 at the start), a/q for this tag, 0 for the other]
    K18  g = P_bar H^T
    K19  S = H g + R
    K20  d^2 = e^2 / S; reject the reading if d^2 > 3.84 (counted)
    K21  K = g / S
    K22  x = x_bar + K e
    K23  P = P_bar - g g^T / S
    K24  no diagonal entry of P grew, P symmetric; record x, sqrt(diag P), d^2

Stage 5 - after the last reading (K25-K29)
    K25  d12 = |y2|, d13 = |y3|, d23 = |y2 - y3|
    K26  sigma12 = sqrt(P_y2y2), sigma13 = sqrt(P_y3y3), sigma23 = sqrt(P_y2y2 + P_y3y3 - 2 P_y2y3)
    K27  D - D_r and s - s_o: how far the bearings moved the range and the odometry
    K28  mean d^2 over the accepted readings (close to 1 if sigma_rel is honest), rejections
    K29  each tag at (D, y_i) with its 95 % ellipse: semi-axes 2.448 sqrt(eigenvalues) of the
         2x2 block of P for (D, y_i)
"""
from __future__ import annotations

import math
from typing import Iterable, List, Tuple

import numpy as np

from .measure import wrap

Y_GUESS_SIGMA_M = 0.300          # K9: loose on purpose, a guess and not a measurement
GATE_D2 = 3.84                   # K20: 95 % point for one number
ELLIPSE_K = 2.448                # K29: sqrt(5.99), 95 % point for two numbers
D, S_, Y2, Y3 = 0, 1, 2, 3       # state index


def initialise(D_r: float, s_o: float, z_tag2: float, z_tag3: float,
               sigma_r: float, sigma_s: float, sigma_rel: float) -> dict:
    """K6-K10.  z_tag2, z_tag3: the relative bearings of the first halfway picture (rad)."""
    R = sigma_rel ** 2                                            # K6
    D_, s = D_r, s_o                                              # K7, K8
    y2 = (D_ - s) * math.tan(z_tag2)                              # K9
    y3 = (D_ - s) * math.tan(z_tag3)
    P = np.diag([sigma_r ** 2, sigma_s ** 2, Y_GUESS_SIGMA_M ** 2, Y_GUESS_SIGMA_M ** 2])   # K10
    return {"x": np.array([D_, s, y2, y3]), "P": P, "R": R}


def kalman_step(x: np.ndarray, P: np.ndarray, z: float, tag: int, place: str, R: float
                ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """K11-K24 for one relative bearing z (rad) of Tag `tag` (2 or 3) taken at `place`
    ('start' or 'halfway').  Returns the new x, P and the numbers of every step."""
    x_bar, P_bar = np.array(x, dtype=float), np.array(P, dtype=float)     # K11
    y = x_bar[Y2] if tag == 2 else x_bar[Y3]
    a = x_bar[D] if place == "start" else x_bar[D] - x_bar[S_]           # K13
    q = a * a + y * y                                                     # K14
    h = math.atan2(y, a)                                                  # K15
    e = wrap(z - h)                                                       # K16
    H = np.zeros(4)                                                       # K17
    H[D] = -y / q
    H[S_] = y / q if place == "halfway" else 0.0
    H[Y2 if tag == 2 else Y3] = a / q
    g = P_bar @ H                                                         # K18
    S = float(H @ g) + R                                                  # K19
    d2 = e * e / S                                                        # K20
    rec = {"tag": tag, "place": place, "z": z, "a": a, "q": q, "h": h, "e": e, "H": H, "g": g,
           "S": S, "d2": d2, "accepted": d2 <= GATE_D2}
    if not rec["accepted"]:
        return x_bar, P_bar, rec
    K = g / S                                                             # K21
    x_new = x_bar + K * e                                                 # K22
    P_new = P_bar - np.outer(g, g) / S                                    # K23
    rec["K"] = K                                                          # K24
    rec["P_grew"] = bool(np.any(np.diag(P_new) > np.diag(P_bar) + 1e-15))
    rec["P_symmetric"] = bool(np.allclose(P_new, P_new.T, rtol=0.0, atol=1e-15))
    return x_new, P_new, rec


def run_filter(x0: np.ndarray, P0: np.ndarray, R: float,
               readings: Iterable[Tuple[float, int, str]]) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Stage 3 + Stage 4 over all readings (z, tag, place), in the order given."""
    x, P, records = np.array(x0, float), np.array(P0, float), []
    for z, tag, place in readings:
        x, P, rec = kalman_step(x, P, z, tag, place, R)
        rec["x"], rec["sigma"] = x.copy(), np.sqrt(np.diag(P))
        records.append(rec)
    return x, P, records


def pairwise(x: np.ndarray, P: np.ndarray) -> dict:
    """K25, K26."""
    y2, y3 = x[Y2], x[Y3]
    return {"d12": abs(y2), "sigma12": math.sqrt(P[Y2, Y2]),
            "d13": abs(y3), "sigma13": math.sqrt(P[Y3, Y3]),
            "d23": abs(y2 - y3), "sigma23": math.sqrt(P[Y2, Y2] + P[Y3, Y3] - 2.0 * P[Y2, Y3])}


def ellipse(P: np.ndarray, i: int) -> dict:
    """K29: the 95 % ellipse of the 2x2 block of P for (D, y_i)."""
    block = P[np.ix_([D, i], [D, i])]
    values, vectors = np.linalg.eigh(block)
    values = np.clip(values, 0.0, None)
    major = int(np.argmax(values))
    return {"semi_axes_m": [ELLIPSE_K * math.sqrt(values[major]), ELLIPSE_K * math.sqrt(values[1 - major])],
            "angle_rad": math.atan2(vectors[1, major], vectors[0, major])}


def stage5(x: np.ndarray, P: np.ndarray, D_r: float, s_o: float, records: List[dict]) -> dict:
    """K25-K29 (the plot itself is drawn by plot_map)."""
    accepted = [r["d2"] for r in records if r["accepted"]]
    return {"x": {"D": x[D], "s": x[S_], "y2": x[Y2], "y3": x[Y3]},
            "sigma": {"D": math.sqrt(P[D, D]), "s": math.sqrt(P[S_, S_]),
                      "y2": math.sqrt(P[Y2, Y2]), "y3": math.sqrt(P[Y3, Y3])},
            "K25_K26": pairwise(x, P),
            "K27": {"D_r": D_r, "D": x[D], "D_minus_D_r": x[D] - D_r,
                    "s_o": s_o, "s": x[S_], "s_minus_s_o": x[S_] - s_o},
            "K28": {"readings": len(records), "accepted": len(accepted),
                    "rejected": len(records) - len(accepted),
                    "mean_d2_accepted": float(np.mean(accepted)) if accepted else None},
            "K24_checks": {"P_grew": any(r.get("P_grew", False) for r in records),
                           "P_not_symmetric": any(not r.get("P_symmetric", True) for r in records)},
            "K29": {"tag2": ellipse(P, Y2), "tag3": ellipse(P, Y3),
                    "tag1_D_95_m": ELLIPSE_K * math.sqrt(P[D, D])},
            "P": P.tolist()}


TAG_COLOURS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}      # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def map_view(x: np.ndarray, P: np.ndarray, title: str = "", status: str = "") -> dict:
    """What the map shows for an estimate x, P (K25, K26, K29)."""
    return {"title": title, "status": status, "D": x[D], "robot_s": x[S_], "robot_label": "stop at s",
            "tag1_half": ELLIPSE_K * math.sqrt(P[D, D]),
            "tags": [(2, x[Y2], ellipse(P, Y2)), (3, x[Y3], ellipse(P, Y3))],
            "pairs": pairwise(x, P)}


def draw_map(view: dict, limits=None, figsize=(7.0, 4.6), dpi=150):
    """K29 drawing: the camera at the start (origin), the robot, Tag 1 at (D, 0) with its 95 %
    range along x, Tags 2 and 3 at (D, y_i) with dotted 95 % ellipses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    dotted = (0, (1.5, 2.0))

    s = view.get("robot_s")
    ax.plot([0.0], [0.0], marker="s", markersize=7, color=INK2, linestyle="none", zorder=3,
            label="camera at the start (origin)")
    if s is not None:
        ax.plot([0.0, s], [0.0, 0.0], color=INK2, linewidth=1.0, linestyle="--", zorder=2)
        ax.plot([s], [0.0], marker="D", markersize=7, color=INK2, linestyle="none", zorder=3,
                label=f"{view.get('robot_label', 'robot')} = {s:.3f} m")
    Dx = view.get("D")
    if Dx is not None:
        half = view.get("tag1_half", 0.0)
        ax.plot([Dx - half, Dx + half], [0.0, 0.0], color=TAG_COLOURS[1], linewidth=1.8,
                linestyle=dotted, zorder=3)
        points = [(1, 0.0)]
        for tag, y, e in view.get("tags", []):
            ax.add_patch(Ellipse((Dx, y), 2 * e["semi_axes_m"][0], 2 * e["semi_axes_m"][1],
                                 angle=np.degrees(e["angle_rad"]), facecolor=TAG_COLOURS[tag], alpha=0.08,
                                 edgecolor="none", zorder=2))
            ax.add_patch(Ellipse((Dx, y), 2 * e["semi_axes_m"][0], 2 * e["semi_axes_m"][1],
                                 angle=np.degrees(e["angle_rad"]), facecolor="none", linestyle=dotted,
                                 edgecolor=TAG_COLOURS[tag], linewidth=1.8, zorder=3))
            points.append((tag, y))
        for tag, y in points:
            ax.plot([Dx], [y], marker="o", markersize=8, color=TAG_COLOURS[tag], markeredgecolor="white",
                    markeredgewidth=2, linestyle="none", zorder=4, label=f"Tag {tag}")
            ax.annotate(f"Tag {tag}  ({Dx:.3f}, {y:+.3f})", (Dx, y), xytext=(-12, 10),
                        textcoords="offset points", ha="right", fontsize=8, color=INK)
    lines = []
    d = view.get("pairs")
    if d:
        lines.append(f"d12 = {d['d12']:.3f} ± {d['sigma12']:.3f} m    d13 = {d['d13']:.3f} ± "
                     f"{d['sigma13']:.3f} m    d23 = {d['d23']:.3f} ± {d['sigma23']:.3f} m")
    if view.get("status"):
        lines.append(view["status"])
    lines.append("dotted: 95 % ellipses (2.448 sqrt of the eigenvalues of the (D, y) block of P)")
    ax.set_xlabel("x (m), forward from the camera at the start", color=INK, fontsize=9)
    ax.set_ylabel("y (m), left", color=INK, fontsize=9)
    ax.set_title(view.get("title", ""), color=INK, fontsize=10, loc="left")
    if limits is None:
        ys = [abs(y) for _, y, _ in view.get("tags", [])] or [0.6]
        limits = (-0.2, (Dx or 2.0) + 0.35, max(ys) + 0.35)
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(-limits[2], limits[2])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0.0, 0.01 + 0.027 * len(lines), 1.0, 1.0))
    fig.text(0.02, 0.015, "\n".join(lines), fontsize=7.5, color=INK2, va="bottom", ha="left")
    return fig


def map_image(view: dict, limits=None) -> np.ndarray:
    """The map as a BGR picture for an OpenCV window (live view)."""
    import cv2
    import matplotlib.pyplot as plt
    fig = draw_map(view, limits, figsize=(7.5, 5.6), dpi=100)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def plot_map(result: dict, path, title: str = ""):
    """K29 for a finished run (result of stage5) -> PNG file."""
    import matplotlib.pyplot as plt
    x = np.array([result["x"][k] for k in ("D", "s", "y2", "y3")])
    fig = draw_map(map_view(x, np.array(result["P"]), title))
    fig.savefig(path)
    plt.close(fig)
