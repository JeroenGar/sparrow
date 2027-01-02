use criterion::{Criterion, criterion_group, criterion_main};
use std::time::Duration;
use util::{INSTANCES, Replay, load_instance, load_recording};

mod util;

criterion_main!(benches);
criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(30).warm_up_time(Duration::from_secs(1));
    targets = replay_bench
}

/// Replays recorded separation attempts, the reported time is the time per move.
/// See `benches/README.md`.
fn replay_bench(c: &mut Criterion) {
    for name in INSTANCES {
        let instance = load_instance(name);
        let recording = load_recording(name);
        for (phase, attempts) in [("early", recording.early), ("late", recording.late)] {
            let mut replay = Replay::new(&instance, attempts);
            let n_moves = replay.n_moves();
            let (mut total_time, mut n_replays, mut evals) = (Duration::ZERO, 0, None);

            c.bench_function(&format!("replay_{name}_{phase}"), |b| {
                b.iter_custom(|iters| {
                    let mut time = Duration::ZERO;
                    for _ in 0..iters {
                        let (elapsed, n_evals) = replay.run();
                        time += elapsed;
                        assert_eq!(*evals.get_or_insert(n_evals), n_evals, "every replay should do the same work");
                    }
                    total_time += time;
                    n_replays += iters as usize;
                    time / n_moves as u32
                })
            });

            if let Some(evals) = evals {
                println!(
                    "replay_{name}_{phase}: {n_moves} moves, {:.2} evals/move, {:.1} ns/eval",
                    evals as f64 / n_moves as f64,
                    total_time.as_nanos() as f64 / (n_replays * evals) as f64
                );
            }
        }
    }
}
