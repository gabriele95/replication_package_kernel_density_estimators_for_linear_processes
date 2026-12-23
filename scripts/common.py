"""Command line, Monte Carlo driver and output files shared by the scripts."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

import config  # noqa: E402
from linproc.montecarlo import run_replications  # noqa: E402


def options(description):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--S", type=int, default=config.S, help=f"number of replications (default {config.S}, as in the paper)")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (default: all cores)")
    return p


def output_folder(args=None):
    """output/ for the results of the paper; output_S<S>/ for a trial run with a different number of replications."""
    trial = args is not None and args.S != config.S
    return os.path.join(config.ROOT, f"output_S{args.S}") if trial else config.OUTPUT


def simulations(args, name, one_replication, seed):
    """Run the replications; returns the array of results (first axis = replication), also saved in simulations/<name>.npz."""
    results = run_replications(one_replication, args.S, seed, args.n_jobs)
    folder = os.path.join(output_folder(args), "simulations")
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, name + ".npz"), results=results)
    return results


def write_text(folder, name, text):
    path = os.path.join(folder, "tables", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text.rstrip("\n") + "\n")
    print("wrote", os.path.relpath(path, config.ROOT))


def write_table(folder, name, data, tex):
    """The numbers at full precision (.csv) and the LaTeX tabular of the paper (.tex)."""
    write_text(folder, name + ".csv", data.to_csv(index=False))
    write_text(folder, name + ".tex", tex)


def write_figure(folder, name, fig):
    path = os.path.join(folder, "figures", name + ".pdf")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print("wrote", os.path.relpath(path, config.ROOT))
