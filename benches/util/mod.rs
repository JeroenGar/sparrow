use jagua_rs::entities::{Layout, PItemKey};
use jagua_rs::geometry::DTransformation;
use jagua_rs::io::import::Importer;
use jagua_rs::probs::spp::entities::{SPInstance, SPPlacement, SPProblem};
use rand::rngs::Xoshiro256PlusPlus;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use sparrow::config::DEFAULT_SPARROW_CONFIG;
use sparrow::optimizer::separator::{Separator, SeparatorConfig};
use sparrow::quantify::tracker::CollisionTracker;
use sparrow::util::io;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const INSTANCES: [&str; 4] = ["swim", "trousers", "shirts", "gardeyn6"];

/// An index, followed by the rotation and the x and y translation.
pub type Placement = (usize, f32, f32, f32);

/// Attempts recorded from one optimization run, see `examples/record_replays.rs`.
#[derive(Serialize, Deserialize, PartialEq)]
pub struct Recording {
    /// Attempts from the start of the run, when the layouts are still loose.
    pub early: Vec<Attempt>,
    /// Attempts from the end of the run, when the layouts are tight.
    pub late: Vec<Attempt>,
}

/// The first iterations of one call to `Separator::separate`.
#[derive(Serialize, Deserialize, PartialEq, Clone)]
pub struct Attempt {
    pub strip_width: f32,
    /// The starting layout. Every index refers to an item of the instance.
    pub start: Vec<Placement>,
    /// The moves applied in every iteration. Every index refers to an entry of `start`.
    pub iterations: Vec<Vec<Placement>>,
}

impl Attempt {
    pub fn n_moves(&self) -> usize {
        self.iterations.iter().map(Vec::len).sum()
    }

    /// The layout after all moves, in the same form as `start`.
    pub fn end(&self) -> Vec<Placement> {
        let mut layout = self.start.clone();
        for &(idx, r, x, y) in self.iterations.iter().flatten() {
            layout[idx] = (layout[idx].0, r, x, y);
        }
        layout
    }
}

pub fn to_placement(idx: usize, dt: DTransformation) -> Placement {
    assert!(!dt.reflected, "reflections are not recorded");
    (idx, dt.rotation(), dt.translation().0, dt.translation().1)
}

pub fn recording_path(instance: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("benches/recordings/{instance}.json"))
}

pub fn load_recording(instance: &str) -> Recording {
    let json = std::fs::read_to_string(recording_path(instance)).expect("recording should exist");
    serde_json::from_str(&json).expect("recording should be valid")
}

pub fn load_instance(instance: &str) -> SPInstance {
    let config = DEFAULT_SPARROW_CONFIG;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("data/input/{instance}.json"));
    let (ext_instance, _) = io::read_spp_input(&path).expect("instance should be readable");
    let importer = Importer::new(config.cde_config, config.poly_simpl_tolerance, config.narrow_concavity_cutoff_ratio);
    jagua_rs::probs::spp::io::import_instance(&importer, &ext_instance).expect("instance should be valid")
}

/// Replays recorded attempts on a single thread.
pub struct Replay {
    /// Only its (single) worker is used.
    separator: Separator,
    attempts: Vec<(Attempt, SPProblem, CollisionTracker)>,
}

impl Replay {
    pub fn new(instance: &SPInstance, attempts: Vec<Attempt>) -> Self {
        let config = SeparatorConfig { n_workers: 1, ..DEFAULT_SPARROW_CONFIG.expl_cfg.separator_config };
        let attempts: Vec<_> = attempts.into_iter().map(|attempt| {
            let mut prob = SPProblem::new(instance.clone()).unwrap();
            prob.change_strip_width(attempt.strip_width).unwrap();
            for &(item_idx, r, x, y) in &attempt.start {
                prob.place_item(SPPlacement { item_idx, d_transf: DTransformation::new(r, (x, y)) });
            }
            let ct = CollisionTracker::new(prob.layout());
            (attempt, prob, ct)
        }).collect();
        let separator = Separator::new(attempts[0].1.clone(), Xoshiro256PlusPlus::seed_from_u64(0), config);
        Self { separator, attempts }
    }

    pub fn n_moves(&self) -> usize {
        self.attempts.iter().map(|(attempt, ..)| attempt.n_moves()).sum()
    }

    /// Replays all attempts once. Returns the time spent and the number of evaluations.
    ///
    /// Every move performs the real search, but applies the recorded placement instead of the one it found.
    /// Together with a new RNG for every move, this confines any divergence to the move in which it occurs.
    pub fn run(&mut self) -> (Duration, usize) {
        let worker = &mut self.separator.workers[0];
        let mut seeds = Xoshiro256PlusPlus::seed_from_u64(0);
        let mut elapsed = Duration::ZERO;
        let mut n_evals = 0;

        for (attempt, prob, ct) in &self.attempts {
            // Clone instead of `SeparatorWorker::load`: restoring a snapshot can reorder the hazards in the CDE.
            worker.prob = prob.clone();
            worker.ct = ct.clone();
            // Keys change with every move, the order of the items in the starting layout does not.
            let mut keys: Vec<PItemKey> = prob.layout().placed_items().keys().collect();

            let start = Instant::now();
            for moves in &attempt.iterations {
                for &(idx, r, x, y) in moves {
                    worker.rng = Xoshiro256PlusPlus::seed_from_u64(seeds.random());
                    let (placement, evals) = worker.search_placement(keys[idx]);
                    black_box(placement);
                    n_evals += evals;

                    // `SeparatorWorker::move_item` asserts that the item collides, which is not guaranteed here.
                    let old = worker.prob.remove_item(keys[idx]);
                    let new_key = worker.prob.place_item(SPPlacement { d_transf: DTransformation::new(r, (x, y)), ..old });
                    worker.ct.register_item_move(worker.prob.layout(), keys[idx], new_key);
                    keys[idx] = new_key;
                }
                worker.ct.update_weights();
            }
            elapsed += start.elapsed();

            assert!(placements(worker.prob.layout()) == attempt.end(), "replay should end in the recorded layout");
        }
        (elapsed, n_evals)
    }
}

fn placements(layout: &Layout) -> Vec<Placement> {
    layout.placed_items().values().map(|pi| to_placement(pi.item().idx(), pi.d_transf())).collect()
}
