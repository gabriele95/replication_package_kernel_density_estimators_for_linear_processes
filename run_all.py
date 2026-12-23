"""
Reproduce the tables and figures of the paper.  The output folder is created by the scripts.

    python run_all.py --n-jobs 4      everything: about 6 hours with 4 workers, almost all for Tables 1-3
    python run_all.py --S 40          a trial run with 40 replications in Tables 1-3: a few minutes
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, *script.split("/")), *args], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--S", default="10000", help="replications of the Monte Carlo study (default 10000, as in the paper)")
    p.add_argument("--n-jobs", default="-1", help="parallel workers (default: all cores)")
    a = p.parse_args()
    monte_carlo = ("--S", a.S, "--n-jobs", a.n_jobs)

    run("tests/test_linproc.py")                          # checks of the library (seconds)
    run("scripts/section7_application.py")                # Figures 2-3, Tables 4-6 (seconds)
    run("scripts/section6_figure1.py")                    # Figure 1 (seconds)
    run("scripts/section6_table1.py", *monte_carlo)       # Table 1 (hours)
    run("scripts/section6_table2.py", *monte_carlo)       # Table 2 (hours)
    run("scripts/section6_table3.py", *monte_carlo)       # Table 3 (hours)


if __name__ == "__main__":
    main()
