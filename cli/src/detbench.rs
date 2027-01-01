//! Deterministic throughput benchmark.
//!
//! Runs the optimizer for a fixed amount of *work* (instead of a fixed amount of time) with a fixed seed,
//! and reports how long that work took together with a fingerprint of the resulting solutions.
//! Two builds that print the same fingerprint executed exactly the same search trajectory,
//! so their wall-clock times can be compared directly.
//!
//! Usage: `detbench <instance.json> <seed> <n_expl_checks> [n_cmpr_checks] [n_workers]`
//! where the `checks` are the number of times the optimizer is allowed to poll the terminator.

use anyhow::Result;
use jagua_rs::io::import::Importer;
use jagua_rs::probs::spp::entities::SPSolution;
use jagua_rs::Instant;
use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, SeedableRng};
use sparrow::config::*;
use sparrow::consts::LBF_SAMPLE_CONFIG;
use sparrow::optimizer::compress::compression_phase;
use sparrow::optimizer::explore::exploration_phase;
use sparrow::optimizer::lbf::LBFBuilder;
use sparrow::optimizer::separator::Separator;
use sparrow::util::io;
use sparrow::util::listener::DummySolListener;
use sparrow::util::terminator::Terminator;
use std::env::args;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Terminates after being polled a fixed number of times, making a run independent of wall-clock time.
struct CountingTerminator {
    remaining: AtomicUsize,
}

impl Terminator for CountingTerminator {
    fn kill(&self) -> bool {
        self.remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_sub(1))
            .is_err()
    }
    fn new_timeout(&mut self, _timeout: Duration) {}
    fn timeout_at(&self) -> Option<Instant> {
        None
    }
}

fn fingerprint(sol: &SPSolution) -> u64 {
    // FNV-1a over the bit patterns of the strip width and all placements
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |v: u32| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    feed(sol.strip_width().to_bits());
    for (_, pi) in sol.layout_snapshot().placed_items().iter() {
        let dt = pi.d_transf();
        feed(pi.item().idx() as u32);
        feed(dt.rotation().to_bits());
        feed(dt.translation().0.to_bits());
        feed(dt.translation().1.to_bits());
        feed(dt.reflected as u32);
    }
    h
}

fn main() -> Result<()> {
    let mut config = DEFAULT_SPARROW_CONFIG;
    let arg = |n: usize| args().nth(n);
    let input = arg(1).expect("first argument must be the input file");
    let seed: u64 = arg(2).expect("second argument must be the seed").parse()?;
    let n_expl: usize = arg(3).expect("third argument must be the number of exploration checks").parse()?;
    let n_cmpr: usize = arg(4).map(|s| s.parse()).transpose()?.unwrap_or(0);
    if let Some(w) = arg(5) {
        let w = w.parse()?;
        config.expl_cfg.separator_config.n_workers = w;
        config.cmpr_cfg.separator_config.n_workers = w;
    }
    // The time-based decay depends on the wall clock, use the deterministic one instead.
    config.cmpr_cfg.shrink_decay = ShrinkDecayStrategy::FailureBased(0.9);

    let (ext_instance, _) = io::read_spp_input(Path::new(&input))?;
    let importer = Importer::new(config.cde_config, config.poly_simpl_tolerance, config.narrow_concavity_cutoff_ratio);
    let instance = jagua_rs::probs::spp::io::import_instance(&importer, &ext_instance)?;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut next_rng = || Xoshiro256PlusPlus::seed_from_u64(rng.next_u64());

    let t = Instant::now();
    let builder = LBFBuilder::new(instance, next_rng(), LBF_SAMPLE_CONFIG)?.construct()?;
    let t_lbf = t.elapsed();

    let t = Instant::now();
    let term = CountingTerminator { remaining: AtomicUsize::new(n_expl) };
    let mut sep = Separator::new(builder.prob, next_rng(), config.expl_cfg.separator_config);
    let sols = exploration_phase(&mut sep, &mut DummySolListener, &term, &config.expl_cfg);
    let expl_sol = sols.last().unwrap().clone();
    let (t_expl, expl_evals) = (t.elapsed(), sep.total_evals);

    let t = Instant::now();
    let term = CountingTerminator { remaining: AtomicUsize::new(n_cmpr) };
    let mut sep = Separator::new(sep.prob, next_rng(), config.cmpr_cfg.separator_config);
    let cmpr_sol = compression_phase(&mut sep, &expl_sol, &mut DummySolListener, &term, &config.cmpr_cfg);
    let (t_cmpr, cmpr_evals) = (t.elapsed(), sep.total_evals);

    let ns_per_eval = |t: Duration, evals: usize| t.as_secs_f64() * 1e9 / evals.max(1) as f64;
    println!(
        "{} seed={} lbf={:.3}s expl={:.3}s ({} evals, w={:.4}, fp={:016x}) cmpr={:.3}s ({} evals, w={:.4}, fp={:016x}) | {:.0} ns/eval",
        ext_instance.name, seed, t_lbf.as_secs_f64(),
        t_expl.as_secs_f64(), expl_evals, expl_sol.strip_width(), fingerprint(&expl_sol),
        t_cmpr.as_secs_f64(), cmpr_evals, cmpr_sol.strip_width(), fingerprint(&cmpr_sol),
        ns_per_eval(t_expl + t_cmpr, expl_evals + cmpr_evals),
    );
    Ok(())
}
