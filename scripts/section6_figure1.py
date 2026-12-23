"""
Figure 1: one realization of the MAR(1,1) process of the simulation study.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import config, output_folder, write_figure
from linproc.mar import mar_simulate


def main():
    rng = np.random.default_rng(config.FIGURE1_SEED)
    y, _ = mar_simulate(config.FIGURE1_T, [config.PHI_0], [config.THETA_0], config.F1, rng)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, y.size + 1), y, linewidth=1.2)
    ax.set_xlabel(r"Time $t$", fontsize=12)
    ax.set_ylabel(r"$y_t$", fontsize=12)
    ax.margins(x=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    write_figure(output_folder(), "figure1_simulated_yt", fig)


if __name__ == "__main__":
    main()
