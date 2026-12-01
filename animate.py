import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch
from stable_baselines3 import DQN, PPO

import train_dqn
import train_ppo
import train_qlearning
from baselines import evaluate, greedy, no_rebalance
from bike_rebalance_env import DEMAND, BikeRebalanceEnv
from plot_results import FIGURES

INK, MUTED, AXIS, GRID, BACKGROUND, CARD = "#2B2733", "#5E5868", "#CFC8BC", "#E6E1D8", "#FFFFFF", "#F6F1E8"
LOST = "#D9534F"
COLORS = {"No rebalancing": "#D3CEC6", "Greedy": "#8C8680", "Q-learning": "#9FD39A", "PPO": "#B39DDB", "DQN": "#8EBDE6"}


def mix(color, other, amount):
    return tuple((1 - amount) * np.array(to_rgb(color)) + amount * np.array(to_rgb(other)))


def run_names(seed):
    return {
        "Q-learning": train_qlearning.run_name(True, False, True, seed),
        "PPO": train_ppo.run_name(False, 0.01, seed, timesteps = 3_000_000),
        "DQN": train_dqn.run_name(False, True, seed),
    }


def representative_weekday(env, seed):
    lost = {"No rebalancing": evaluate(no_rebalance)[:, 1], "Greedy": evaluate(greedy)[:, 1]}
    lost.update({n: np.load(train_dqn.RESULTS / f"{r}_test.npz")["rows"][:, 1] for n, r in run_names(seed).items()})
    weekdays = np.flatnonzero(env.weekdays)
    gaps = sum(np.abs(l[weekdays] - l[weekdays].mean()) / l[weekdays].mean() for l in lost.values())
    return int(weekdays[np.argmin(gaps)])


def policies(env, seed):
    names = run_names(seed)
    saved = np.load(train_qlearning.RESULTS / f"{names['Q-learning']}.npz")
    agent = train_qlearning.ZoneQAgent(env, saved["zones"])
    agent.q, agent.visits = saved["q"], saved["visits"]
    ppo = PPO.load(train_ppo.RESULTS / f"{names['PPO']}.zip")
    dqn = DQN.load(train_dqn.RESULTS / f"{names['DQN']}.zip")
    return {
        "No rebalancing": no_rebalance,
        "Greedy": greedy,
        "Q-learning": agent.policy,
        "PPO": train_ppo.ppo_policy(ppo),
        "DQN": train_dqn.dqn_policy(dqn),
    }


def replay(policy, env, day):
    obs, _ = env.reset(options = {"day": day})
    frames = [{"bikes": obs["bikes_per_station"], "van": obs["van_location"], "lost": np.zeros(env.N_STATIONS),
               "total_lost": 0, "km": 0.0}]
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy(obs, env))
        frames.append({"bikes": obs["bikes_per_station"], "van": obs["van_location"], "lost": info["lost_by_station"],
                       "total_lost": frames[-1]["total_lost"] + info["lost"], "km": frames[-1]["km"] + info["km"]})
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type = int, default = 4)
    p.add_argument("--day", type = int, help = "test-day index, default is the weekday where every policy is closest to its weekday average")
    args = p.parse_args()

    env = BikeRebalanceEnv(split = "test")
    day = args.day if args.day is not None else representative_weekday(env, args.seed)
    stations = pd.read_csv(DEMAND.parent / "stations.csv").set_index("station_id").loc[env.station_ids]
    x, y = stations.lon.to_numpy(), stations.lat.to_numpy()

    runs = {name: replay(policy, env, day) for name, policy in policies(env, args.seed).items()}
    steps = len(runs["DQN"])

    fig, axes = plt.subplots(3, 2, figsize = (6.3, 5.4), facecolor = BACKGROUND)
    fig.subplots_adjust(left = 0.03, right = 0.95, top = 0.87, bottom = 0.1, wspace = 0.06, hspace = 0.32)
    maps = []
    for ax, name in zip(axes.flat, runs):
        ax.set_facecolor("none")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect(1 / np.cos(np.radians(y.mean())))
        for side in ax.spines.values():
            side.set_visible(False)
        path, = ax.plot([], [], color = mix(COLORS[name], INK, 0.35), linewidth = 2.5, solid_capstyle = "round", zorder = 1)
        fill = LinearSegmentedColormap.from_list(name, [BACKGROUND, COLORS[name], mix(COLORS[name], INK, 0.5)])
        dots = ax.scatter(x, y, s = 70, c = np.zeros(len(x)), cmap = fill, vmin = 0, vmax = 1,
                          edgecolors = AXIS, linewidths = 1, zorder = 2)
        van, = ax.plot([], [], marker = "s", markersize = 6, color = INK, linestyle = "none", zorder = 3)
        box = ax.get_subplotspec().get_position(fig)
        fig.add_artist(plt.Line2D([box.x0 + 0.008], [box.y1 + 0.1 * box.height], marker = "o", markersize = 7,
                                  color = COLORS[name], transform = fig.transFigure))
        title = fig.text(box.x0 + 0.025, box.y1 + 0.1 * box.height, "", color = INK, fontsize = 9, va = "center")
        maps.append((name, dots, path, van, title))

    race = axes.flat[5]
    race.set_facecolor("none")
    for side in ("top", "right"):
        race.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        race.spines[side].set_color(AXIS)
    race.grid(axis = "y", color = GRID, linewidth = 0.75)
    race.set_axisbelow(True)
    race.tick_params(colors = MUTED, labelsize = 7, length = 0)
    hours = np.arange(steps) / 2
    lines = {n: race.plot([], [], color = COLORS[n], linewidth = 2.2)[0] for n in runs}
    race.set_xlim(0, 24)
    race.set_ylim(0, max(f[-1]["total_lost"] for f in runs.values()) * 1.1)
    race.set_xticks(range(0, 25, 6), [f"{h:02d}:00" for h in range(0, 25, 6)])
    box = race.get_subplotspec().get_position(fig)
    fig.text(box.x0, box.y1 + 0.1 * box.height, "Lost trips so far", color = INK, fontsize = 9, va = "center")
    cursor = race.axvline(0, color = AXIS, linewidth = 1)

    fig.legend(handles = [
        plt.Line2D([], [], marker = "o", linestyle = "none", markerfacecolor = BACKGROUND, markeredgecolor = AXIS, markersize = 7, label = "Empty"),
        plt.Line2D([], [], marker = "o", linestyle = "none", markerfacecolor = MUTED, markeredgecolor = AXIS, markersize = 7, label = "Fuller = darker"),
        plt.Line2D([], [], marker = "o", linestyle = "none", markerfacecolor = BACKGROUND, markeredgecolor = LOST, markeredgewidth = 2, markersize = 7, label = "Trip lost"),
        plt.Line2D([], [], marker = "s", linestyle = "none", color = INK, markersize = 6, label = "Van"),
        plt.Line2D([], [], color = MUTED, linewidth = 2.5, label = "Van route (last 2 h)"),
    ], loc = "lower center", ncol = 5, frameon = False, labelcolor = MUTED, fontsize = 7.5, bbox_to_anchor = (0.5, 0.0),
       handlelength = 1.6, handletextpad = 0.5, columnspacing = 1.0)
    for ax, name in zip(axes.flat, [*runs, None]):
        box = ax.get_subplotspec().get_position(fig)
        fig.patches.append(FancyBboxPatch((box.x0 - 0.01, box.y0 - 0.012), box.width + 0.02, box.height * 1.2 + 0.012,
                                          boxstyle = "round,pad=0,rounding_size=0.015", transform = fig.transFigure,
                                          facecolor = mix(COLORS[name], BACKGROUND, 0.7) if name else CARD,
                                          edgecolor = "none", zorder = -1))
    clock = fig.text(0.02, 0.955, "", color = INK, fontsize = 11, weight = "bold", va = "center")
    date = pd.Timestamp(env.dates[day]).strftime("%a %b %-d, %Y")

    def draw(t):
        clock.set_text(f"One representative test weekday ({date}), {t // 2:02d}:{30 * (t % 2):02d}")
        for name, dots, path, van, title in maps:
            f = runs[name][t]
            dots.set_array(f["bikes"] / env.capacity)
            dots.set_edgecolors([LOST if lost > 0 else AXIS for lost in f["lost"]])
            dots.set_linewidths([2 if lost > 0 else 1 for lost in f["lost"]])
            trail = [runs[name][i]["van"] for i in range(max(0, t - 4), t + 1)]
            path.set_data(x[trail], y[trail])
            van.set_data([x[f["van"]]], [y[f["van"]]])
            title.set_text(f"{name}: {f['total_lost']} lost, {f['km']:.0f} km")
            lines[name].set_data(hours[:t + 1], [runs[name][i]["total_lost"] for i in range(t + 1)])
        cursor.set_xdata([hours[t]])

    FuncAnimation(fig, draw, frames = steps).save(FIGURES / "day_replay.gif", writer = PillowWriter(fps = 3), dpi = 150,
                                                  savefig_kwargs = {"facecolor": BACKGROUND})
    draw(16)
    fig.savefig(FIGURES / "day_replay_0800.png", dpi = 150, facecolor = BACKGROUND)
    draw(steps - 1)
    fig.savefig(FIGURES / "day_replay_end.png", dpi = 150, facecolor = BACKGROUND)
    print(env.dates[day], {n: (f[-1]["total_lost"], round(f[-1]["km"])) for n, f in runs.items()})


if __name__ == "__main__":
    main()
