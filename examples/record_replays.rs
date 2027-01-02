//! Records the separation attempts that are replayed by `benches/ci_bench.rs`.
//! Usage: `cargo run --release --example record_replays -- [instance]...`

use jagua_rs::geometry::DTransformation;
use jagua_rs::probs::spp::entities::SPSolution;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use sparrow::config::{DEFAULT_SPARROW_CONFIG, ShrinkDecayStrategy};
use sparrow::optimizer::optimize;
use sparrow::util::listener::{ReportType, SolutionListener};
use sparrow::util::terminator::BasicTerminator;
use std::time::Duration;
use util::{Attempt, INSTANCES, Placement, Recording, Replay, load_instance, load_recording, recording_path, to_placement};

#[allow(dead_code)]
#[path = "../benches/util/mod.rs"]
mod util;

/// Number of moves to record for the early and for the late attempts.
const N_MOVES: usize = 300;
/// Attempts are cut off after the iteration in which they reach this number of moves.
const MAX_MOVES_PER_ATTEMPT: usize = 100;
/// Shorter attempts are skipped, as the starting layout takes up most of their space.
const MIN_MOVES_PER_ATTEMPT: usize = 20;
/// An attempt can only roll back to an earlier layout after this many iterations.
const MAX_ITERATIONS: usize = DEFAULT_SPARROW_CONFIG.cmpr_cfg.separator_config.iter_no_imprv_limit;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names = if args.is_empty() { INSTANCES.map(String::from).to_vec() } else { args };
    for name in names {
        let instance = load_instance(&name);

        // Every stopping criterion is independent of time, so a run can be reproduced.
        let mut config = DEFAULT_SPARROW_CONFIG;
        config.expl_cfg.time_limit = Duration::from_secs(u32::MAX as u64);
        config.cmpr_cfg.time_limit = Duration::from_secs(u32::MAX as u64);
        config.expl_cfg.max_conseq_failed_attempts = Some(3);
        config.cmpr_cfg.shrink_decay = ShrinkDecayStrategy::FailureBased(0.7);

        let mut recorder = Recorder::default();
        let rng = Xoshiro256PlusPlus::seed_from_u64(0);
        optimize(instance.clone(), rng, &mut recorder, &mut BasicTerminator::new(), &config.expl_cfg, &config.cmpr_cfg, None)?;

        let attempts = recorder.attempts;
        let early = select(attempts.iter(), MIN_MOVES_PER_ATTEMPT);
        let late = select(attempts.iter().rev(), MAX_MOVES_PER_ATTEMPT);
        for (phase, attempts) in [("early", &early), ("late", &late)] {
            let widths: Vec<f32> = attempts.iter().map(|a| a.strip_width).collect();
            let evals = Replay::new(&instance, attempts.clone()).run().1;
            println!("{name} {phase}: {evals} evals, strip widths: {widths:?}");
        }

        let recording = Recording { early, late };
        std::fs::write(recording_path(&name), serde_json::to_string(&recording)? + "\n")?;
        assert!(load_recording(&name) == recording, "recording should survive a round trip");
    }
    Ok(())
}

/// Takes attempts of at least `min_moves` until there are `N_MOVES` moves.
fn select<'a>(attempts: impl Iterator<Item = &'a Attempt>, min_moves: usize) -> Vec<Attempt> {
    let mut n_moves = 0;
    attempts
        .filter(|attempt| attempt.n_moves() >= min_moves)
        .take_while(|attempt| {
            let needs_more = n_moves < N_MOVES;
            n_moves += attempt.n_moves();
            needs_more
        })
        .cloned()
        .collect()
}

#[derive(Default)]
struct Recorder {
    attempts: Vec<Attempt>,
    /// Whether the last attempt is still being recorded.
    recording: bool,
}

impl SolutionListener for Recorder {
    fn report_separation_start(&mut self, start: &SPSolution) {
        self.attempts.push(Attempt { strip_width: start.strip_width(), start: placements(start), iterations: vec![] });
        self.recording = true;
    }

    fn report_moves(&mut self, moves: &[(usize, DTransformation)]) {
        if let Some(attempt) = self.attempts.last_mut().filter(|_| self.recording) {
            attempt.iterations.push(moves.iter().map(|&(idx, dt)| to_placement(idx, dt)).collect());
            self.recording = attempt.n_moves() < MAX_MOVES_PER_ATTEMPT && attempt.iterations.len() < MAX_ITERATIONS;
        }
    }

    fn report(&mut self, report: ReportType, solution: &SPSolution) {
        // The solver reports its layout after an improving iteration, check that the recorded moves lead to the same one.
        if let Some(attempt) = self.attempts.last().filter(|_| self.recording && report == ReportType::ExplImproving) {
            assert!(attempt.end() == placements(solution), "recorded moves should match the run");
        }
    }
}

fn placements(solution: &SPSolution) -> Vec<Placement> {
    solution.layout_snapshot().placed_items().values().map(|pi| to_placement(pi.item().idx(), pi.d_transf())).collect()
}
