"""Compares the replay benchmark of two checkouts on this machine, see `benches/README.md`.

Usage: python3 benches/compare.py <base> <new> [criterion arguments]
"""
import re
import subprocess
import sys
from math import prod
from statistics import median

ROUNDS = 10
CRITERION_ARGS = ["--output-format", "bencher", "--sample-size", "10", "--warm-up-time", "0.5", "--measurement-time", "2"]


def run(checkout, args):
    """Runs the benchmark once, returns the ns/move and the evals/move of every replay."""
    cmd = ["cargo", "bench", "--bench", "ci_bench", "--", *CRITERION_ARGS, *args]
    out = subprocess.run(cmd, cwd=checkout, stdout=subprocess.PIPE, text=True, check=True).stdout
    times = {name: int(ns.replace(",", "")) for name, ns in re.findall(r"test (\S+) \.\.\. bench:\s+([\d,]+) ns/iter", out)}
    evals = dict(re.findall(r"(\S+): \d+ moves, ([\d.]+) evals/move", out))
    return times, evals


def change(ratios):
    """The median change. Of 10 values, the 2nd and the 9th bound a 98% confidence interval of the median."""
    ratios = sorted(ratios)
    low, mid, high = (100 * (r - 1) for r in (ratios[1], median(ratios), ratios[-2]))
    return f"{mid:+.1f}% ({low:+.1f}% to {high:+.1f}%)"


def main():
    base, new, *args = sys.argv[1:]
    for checkout in (base, new):
        subprocess.run(["cargo", "bench", "--bench", "ci_bench", "--no-run"], cwd=checkout, check=True)

    # Alternate between the two, so that both suffer equally when the machine slows down.
    runs = {base: [], new: []}
    for i in range(ROUNDS):
        for checkout in (base, new) if i % 2 == 0 else (new, base):
            runs[checkout].append(run(checkout, args))
        print(f"round {i + 1}/{ROUNDS} done", file=sys.stderr)

    (base_times, base_evals), (new_times, new_evals) = (zip(*runs[checkout]) for checkout in (base, new))
    names = [name for name in new_times[0] if name in base_times[0]]
    ratios = {name: [n[name] / b[name] for b, n in zip(base_times, new_times)] for name in names}
    overall = change([prod(round_ratios) ** (1 / len(names)) for round_ratios in zip(*ratios.values())])

    print("| | base (µs/move) | new (µs/move) | change | base (evals/move) | new (evals/move) |")
    print("|---|--:|--:|--:|--:|--:|")
    for name in names:
        base_us, new_us = (median(t[name] for t in times) / 1000 for times in (base_times, new_times))
        print(f"| {name} | {base_us:.1f} | {new_us:.1f} | {change(ratios[name])} | {base_evals[0][name]} | {new_evals[0][name]} |")
    print(f"| **geometric mean** | | | **{overall}** | | |")


if __name__ == "__main__":
    main()
