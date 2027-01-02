# Replay benchmark

`ci_bench` measures how fast `sparrow` searches for new placements, on the same work for every version of the code.

In a normal run, the smallest change in floating-point math sends the search down a different path, so two versions end up solving different layouts.
This benchmark replays separation attempts recorded from real runs instead (`recordings/`).
For every recorded move it performs the real search, discards the result, and applies the recorded placement.
Every move gets a new RNG, and every attempt starts from its recorded layout with new collision weights.
A difference in the math can therefore only affect the move in which it occurs, or, through the weights, the rest of that attempt.

```bash
RUSTFLAGS='-C target-cpu=native' cargo bench --bench ci_bench
```

Add `+nightly` and `--features simd` to measure the SIMD version, and `-- swim` to run a single instance.
A full run takes about a minute and uses one thread.

For each instance there is an `early` benchmark (loose layouts from the start of a run) and a `late` one (tight layouts from the end).
- The time reported by Criterion is the **time per move**: building the evaluator, the search, applying the move and updating the weights.
- The line below it shows the evaluations per move and the time per evaluation (the same time, divided by the number of evaluations). The number of evaluations is exact: it only changes if the code does.

## Comparing versions

```bash
RUSTFLAGS='-C target-cpu=native' python3 benches/compare.py <base> <new>
```

This compares two checkouts, for example a `git worktree` of `main` and your own. It alternates between short runs of the two,
so that a slow spell of the machine affects both, and prints the median change with a 98% confidence interval.
CI does the same for every PR, on a single runner, and puts the results in the job summary.
Both versions should contain the same recordings.

## What it does not cover

- Changes to the search strategy: which items move and where they end up is fixed by the recordings.
- Solution quality: the time per move says nothing about the final density.
- Everything around the moves: multiple workers, saving and restoring solutions, and the initial layout.

## Recording

```bash
cargo run --release --example record_replays            # all instances, takes a few minutes
cargo run --release --example record_replays -- swim    # a single instance
```

Results from before and after a new recording cannot be compared, so only record again when necessary,
for example when an instance or the import of its shapes changes.
