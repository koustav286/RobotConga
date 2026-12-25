"""Plot the two-robot hardware run (tb1 leader, tb2 follower) from the rosbag.

Usage (from the team folder):
    python3 src/scripts/plot_hardware_run.py logs/tb2_follower_run.mcap results/
Reads the .mcap file directly (no ROS needed). Writes hw_trajectory.png and
hw_timeseries.png and prints the numbers used in the report.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

bag = sys.argv[1] if len(sys.argv) > 1 else "logs/tb2_follower_run.mcap"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results"); out.mkdir(exist_ok=True)

d = defaultdict(list)
with open(bag, "rb") as f:
    for _, ch, m, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if ch.topic == "/conga/leader_state":   # vector = (s_L, u_L, omega_L)
            d[ch.topic].append((stamp, msg.vector.x, msg.vector.y, m.log_time * 1e-9))
        else:                                   # PoseStamped; reference keeps s_i in z
            p = msg.pose.position
            d[ch.topic].append((stamp, p.x, p.y, p.z))

def arr(k):
    a = np.array(d[k], float); return a[np.argsort(a[:, 0])]
ls, L, F, R = arr("/conga/leader_state"), arr("/tb1/conga/pose"), arr("/tb2/conga/pose"), arr("/tb2/conga/reference")
t0 = ls[0, 0]
for a in (ls, L, F, R):
    a[:, 0] -= t0
ls[:, 3] -= t0
T = 340
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f5fa8", "#d9631e", "#555555"

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(R[:, 1], R[:, 2], "--", color=C3, lw=1, label="tb2 reference ($s_L-d$)")
ax.plot(L[:, 1], L[:, 2], color=C1, lw=1.4, label="tb1 (leader, teleop)")
ax.plot(F[:, 1], F[:, 2], color=C2, lw=1.4, label="tb2 (follower)")
ax.plot(L[0, 1], L[0, 2], "o", color=C1, ms=5); ax.plot(F[0, 1], F[0, 2], "o", color=C2, ms=5)
kw = dict(fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.6, color="k"))
ax.annotate("tb2 start", (F[0, 1], F[0, 2]), xytext=(-1.05, -0.35), **kw)
ax.annotate("tb1 start", (L[0, 1], L[0, 2]), xytext=(-0.75, 0.22), **kw)
ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=3, frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(out / "hw_trajectory.png", dpi=220); plt.close()

# distance between robots (by send time), follower error against its own reference
gap = np.hypot(np.interp(F[:, 0], L[:, 0], L[:, 1]) - F[:, 1], np.interp(F[:, 0], L[:, 0], L[:, 2]) - F[:, 2])
err = np.hypot(R[:, 1] - F[:, 1], R[:, 2] - F[:, 2])
delay = ls[:, 3] - ls[:, 0]   # arrival on tb2 minus send time on tb1

def brk(t, y):
    i = np.flatnonzero(np.diff(t) > 0.5) + 1
    return np.insert(t, i, np.nan), np.insert(y.astype(float), i, np.nan)

fig, ax = plt.subplots(4, 1, figsize=(6.4, 6.2), sharex=True)
ax[0].plot(ls[:, 0], ls[:, 2], color=C1, lw=0.9); ax[0].axhline(0.25, ls=":", color="k", lw=0.8)
ax[0].text(T - 2, 0.26, "follower speed cap", ha="right", fontsize=7); ax[0].set_ylabel("leader speed\n[m/s]")
ax[1].plot(*brk(F[:, 0], gap), color=C2, lw=0.9); ax[1].axhline(1.0, ls="--", color="k", lw=0.8)
ax[1].set_ylabel("tb1 to tb2\ndistance [m]")
ax[2].plot(*brk(R[:, 0], err * 100), color=C2, lw=0.9); ax[2].set_ylabel("tracking\nerror [cm]")
ax[3].plot(ls[:, 0], delay, ".", color=C3, ms=1.2); ax[3].set_ylabel("leader data\ndelay [s]")
ax[3].set_xlabel("time [s]")
for a in ax:
    a.set_xlim(0, T)
plt.tight_layout(); plt.savefig(out / "hw_timeseries.png", dpi=220); plt.close()

m = (R[:, 0] > 15) & (R[:, 0] < T); mg = (F[:, 0] > 15) & (F[:, 0] < T); mv = ls[:, 2] > 0.05
e = err[m] * 100; g = gap[mg]
stops = np.diff(F[:, 0]) > 0.5
print(f"Tracking error (after 15 s): median {np.median(e):.1f} cm, mean {e.mean():.1f} cm, "
      f"RMS {np.sqrt((e**2).mean()):.1f} cm, 95% below {np.percentile(e, 95):.0f} cm, max {e.max():.0f} cm")
print(f"Distance tb1-tb2: mean {g.mean():.2f} m, 5-95% {np.percentile(g, 5):.2f}-{np.percentile(g, 95):.2f} m, "
      f"range {g.min():.2f}-{g.max():.2f} m")
print(f"Leader data delay while moving: median {np.median(delay[mv]):.2f} s, "
      f"above 0.5 s {100 * (delay[mv] > 0.5).mean():.0f}% of the time, max {delay.max():.1f} s")
print(f"Follower stops: {stops.sum()}, {np.diff(F[:, 0])[stops].sum():.0f} s in total")
print(f"Leader path length: {ls[-1, 1] - ls[0, 1]:.1f} m")
print(f"Saved {out / 'hw_trajectory.png'} and {out / 'hw_timeseries.png'}")
