"""Draw a recorded gesture exactly as logged -- no filter, no model.

Run from the src/ directory:  python plot_raw.py [gesture ...]

Writes a light and a dark PNG per gesture into plots/raw/, for the README's
"see the human movement first" figure. With no arguments every gesture in
GESTURES is drawn.
"""
import os
import sys

import matplotlib.pyplot as plt

from commons.mouse_logger import load_log, dt_from_times

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "plots", "raw")

# name -> (log under data/raw, title label)
GESTURES = {
    "circle": ("circle/circle.csv", "circle gesture"),
    "uturn2": ("free/uturn2.csv", "U-turn gesture"),
    "flicktopositions": ("zigzag/flicktopositions.csv", "flicks to positions"),
}

THEMES = {
    "light": dict(bg="white", fg="#1f2328", muted="#656d76",
                  axis="#d0d7de", line="#1f4fd8"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#9198a1",
                 axis="#3d444d", line="#6ea8fe"),
}


def plot_gesture(df, label, theme):
    c = THEMES[theme]
    dt = dt_from_times(df["time"], len(df))
    duration = dt[1:].sum()
    hz = (len(df) - 1) / duration if duration > 0 else float("nan")

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    ax.plot(df["x"], df["y"], color=c["line"], linewidth=2.2,
            solid_capstyle="round", solid_joinstyle="round")
    x0, y0 = df["x"].iloc[0], df["y"].iloc[0]
    ax.plot(x0, y0, "o", color=c["line"], markersize=7)
    ax.annotate("start", (x0, y0), xytext=(10, -6), textcoords="offset points",
                color=c["muted"], fontsize=11)

    ax.invert_yaxis()                 # screen coordinates: y grows downward
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (px)", color=c["muted"], fontsize=11)
    ax.set_ylabel("y (px)", color=c["muted"], fontsize=11)
    ax.tick_params(colors=c["muted"], labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["axis"])

    fig.text(0.125, 0.955, f"Raw pointer path — {label}", color=c["fg"],
             fontsize=15, ha="left")
    fig.text(0.125, 0.905, f"{len(df)} samples over {duration:.2f} s "
             f"(~{hz:.0f} Hz), unfiltered", color=c["muted"], fontsize=11,
             ha="left")
    fig.subplots_adjust(top=0.88)
    return fig


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        log, label = GESTURES[name]
        df = load_log(os.path.join(DATA_RAW, log))
        for theme in THEMES:
            fig = plot_gesture(df, label, theme)
            path = os.path.join(OUT, f"{name}_raw_{theme}.png")
            fig.savefig(path, facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"wrote {os.path.relpath(path, HERE)}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(GESTURES))
