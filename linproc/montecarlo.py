"""
Random streams and parallel loop of the Monte Carlo.

Replication s uses its own random stream, the s-th child of numpy's SeedSequence(seed).  Hence the
results do not depend on the number of workers, and a run with a smaller number of replications S
reproduces exactly the first S replications of the full run.
"""
import numpy as np
from joblib import Parallel, delayed


def run_replications(one_replication, S, seed, n_jobs=-1):
    """Stack one_replication(rng) over S replications."""
    streams = np.random.SeedSequence(seed).spawn(S)
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_call)(one_replication, s) for s in streams)
    return np.stack(out)


def _call(fn, stream):
    return fn(np.random.default_rng(stream))
