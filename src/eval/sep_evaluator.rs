use crate::eval::collision_loss::{CollisionLossEvaluator, PendingCollision};
use crate::eval::hazard_collector::SampleHazardCollector;
use crate::eval::sample_eval::{SampleEval, SampleEvaluator};
use crate::quantify::pole_kernel::{poles_certify_collision, LargestPoles, PolesSoA, LANES};
use crate::quantify::tracker::CollisionTracker;
use crate::quantify::{calc_overlap_epsilon, calc_shape_penalty_from_areas, quantify_collision_poly_container};
use jagua_rs::collision_detection::hazards::collector::{BasicHazardCollector, HazardCollector};
use jagua_rs::collision_detection::hazards::filter::NoFilter;
use jagua_rs::collision_detection::hazards::{BasicHazardEntity, HazKey};
use jagua_rs::entities::{Item, Layout, PItemKey};
use jagua_rs::geometry::geo_traits::TransformableFrom;
use jagua_rs::geometry::primitives::{Circle, Rect, SPolygon};
use jagua_rs::geometry::DTransformation;
use std::cell::Cell;


pub struct SeparationEvaluator<'a> {
    layout: &'a Layout,
    item: &'a Item,
    ct: &'a CollisionTracker,
    current_pk: PItemKey,
    collector: SampleHazardCollector,
    loss_evaluator: CollisionLossEvaluator,
    /// All other items in the layout
    neighbors: Neighbors<'a>,
    /// The poles of the item, before any transformation
    base_poles: PolesSoA,
    /// Buffer for the transformed poles of the item
    poles_buff: PolesSoA,
    /// Buffer for the transformed shape of the item
    shape_buff: SPolygon,
    /// Buffer for the collisions of a sample that are proven, but not yet fully quantified
    pending_buff: Vec<(u32, PendingCollision)>,
    n_evals: usize,
}

impl<'a> SeparationEvaluator<'a> {
    pub fn new(
        layout: &'a Layout,
        item: &'a Item,
        current_pk: PItemKey,
        ct: &'a CollisionTracker,
    ) -> Self {
        let mut base_poles = PolesSoA::new();
        base_poles.load(&item.shape_cd().surrogate().poles);

        Self {
            layout,
            item,
            ct,
            current_pk,
            collector: SampleHazardCollector::new(),
            loss_evaluator: CollisionLossEvaluator::new(),
            neighbors: Neighbors::new(layout, item, current_pk, ct),
            poles_buff: base_poles.clone(),
            base_poles,
            shape_buff: item.shape_cd().as_ref().clone(),
            pending_buff: vec![],
            n_evals: 0,
        }
    }
}

impl<'a> SampleEvaluator for SeparationEvaluator<'a> {
    /// Evaluates a transformation. An upper bound can be provided to early terminate the process.
    /// Algorithm 7 from https://doi.org/10.48550/arXiv.2509.13329
    ///
    /// The evaluation runs in two phases:
    /// 1. Collisions that can be proven using only the poles of the items are quantified first.
    ///    This requires no exact collision detection and rejects most samples that are dominated by the upper bound.
    /// 2. The samples that remain are passed to the collision detection engine to find all other collisions.
    fn evaluate_sample(&mut self, dt: DTransformation, upper_bound: Option<SampleEval>) -> SampleEval {
        self.n_evals += 1;
        let cde = self.layout.cde();

        // Calculate an upper bound of quantification, above which samples are guaranteed to be rejected (because they are dominated by previous ones).
        let loss_bound = match upper_bound {
            Some(SampleEval::Collision { loss }) => loss,
            Some(SampleEval::Clear { .. }) => 0.0,
            _ => f32::INFINITY,
        };
        let transf = dt.compose();
        self.loss_evaluator.reload(loss_bound);

        self.collector.clear();
        // Mark the moving item's existing hazard as already collected so traversal skips it.
        let (current_hkey, current_entity) = self.neighbors.current_hazard;
        self.collector.insert(current_hkey, current_entity);
        let n_ignored_hazards = self.collector.len();

        // Phase 1: only transform the poles of the item, and quantify all collisions they can prove.
        self.poles_buff.transform_from(&self.base_poles, &transf);
        let poles = &self.poles_buff;
        if !poles.is_empty() {
            let (collector, loss_evaluator, neighbors) = (&mut self.collector, &mut self.loss_evaluator, &self.neighbors);
            let pending = &mut self.pending_buff;
            pending.clear();

            // Only the largest poles of both items are used to prove collisions.
            // These are first quantified partially, which is enough to reject most of the samples dominated by the upper bound.
            let largest_bbox = poles.bbox_of_first(LANES);
            let exceeds_bound = neighbors.any_overlapping(largest_bbox, |idx, n| {
                // Poles overlapping at least `epsilon` are also what the loss mainly consists of
                if n.largest_poles_certify_collision(largest_bbox, poles) {
                    collector.insert(n.hkey, n.entity);
                    match loss_evaluator.add_item_collision_partial(n.poles, poles, n.epsilon, n.penalty(), n.weight) {
                        Some(p) => pending.push((idx, p)),
                        None => return true,
                    }
                }
                false
            });
            if exceeds_bound {
                return SampleEval::Invalid;
            }
            // Complete the quantification of the proven collisions
            for (idx, p) in pending.drain(..) {
                let n = neighbors.get(idx as usize);
                if loss_evaluator.complete_item_collision(p, n.poles, poles, n.epsilon, n.penalty(), n.weight) {
                    return SampleEval::Invalid;
                }
            }
        }

        // Phase 2: transform the full shape and detect all collisions not yet proven.
        let shape = self.shape_buff.transform_from(self.item.shape_cd().as_ref(), &transf);
        debug_assert!(
            {
                let mut detected = BasicHazardCollector::new();
                cde.collect_poly_collisions(shape, &NoFilter, &mut detected);
                self.collector.iter().all(|(hkey, _)| hkey == current_hkey || detected.contains_key(hkey))
            },
            "collisions proven by the poles should also be detected by the collision detection engine"
        );
        let (neighbors, loss_evaluator, ct) = (&self.neighbors, &mut self.loss_evaluator, self.ct);
        let (layout, current_pk) = (self.layout, self.current_pk);
        let mut should_stop = |hazard| match hazard {
            BasicHazardEntity::PlacedItem { pk, .. } => {
                let n = neighbors.get(ct.idx(pk));
                loss_evaluator.add_item_collision(n.poles, poles, n.epsilon, n.penalty(), n.weight)
            }
            BasicHazardEntity::Exterior => {
                let loss = quantify_collision_poly_container(shape, layout.container().outer_cd().bbox());
                loss_evaluator.add_weighted_loss(loss * ct.get_container_weight(current_pk))
            }
            _ => unimplemented!("unsupported hazard entity"),
        };
        // The fail-fast (surrogate) query of the engine is skipped, phase 1 fulfills its role
        let stopped = cde.collect_poly_collisions_until(shape, &NoFilter, &mut self.collector, &mut should_stop);

        match stopped {
            true => SampleEval::Invalid,
            false if self.collector.len() == n_ignored_hazards => SampleEval::Clear { loss: 0.0 },
            false => SampleEval::Collision { loss: self.loss_evaluator.loss() },
        }
    }

    fn n_evals(&self) -> usize {
        self.n_evals
    }
}

/// All other items in the layout of an item, with everything needed to quantify a collision with them.
/// Bounding boxes are stored in flat arrays sorted by `x_min`, to quickly find the items in the vicinity of a sample.
struct Neighbors<'a> {
    x_min: Vec<f32>,
    y_min: Vec<f32>,
    x_max: Vec<f32>,
    y_max: Vec<f32>,
    /// Index in `entries` of the neighbor at each position of the sorted arrays
    order: Vec<u32>,
    /// Largest width of all bounding boxes
    max_width: f32,
    /// Indexed as in the [`CollisionTracker`], the entry of the item itself is a placeholder
    entries: Vec<Neighbor<'a>>,
    /// The hazard of the item itself
    current_hazard: (HazKey, BasicHazardEntity),
}

#[derive(Clone)]
struct Neighbor<'a> {
    hkey: HazKey,
    entity: BasicHazardEntity,
    poles: &'a [Circle],
    /// See [`calc_overlap_epsilon`]
    epsilon: f32,
    /// GLS weight of the pair of items
    weight: f32,
    /// Convex hull areas of both items
    convex_hull_areas: (f32, f32),
    /// See [`calc_shape_penalty_from_areas`], computed on first use
    penalty: Cell<f32>,
    /// The largest poles of the neighbor (used to prove collisions), gathered on first use
    largest_poles: Cell<Option<LargestPoles>>,
}

impl Neighbor<'_> {
    /// Whether the largest poles of the neighbor and those of `poles` (with bounding box `largest_bbox`) prove a collision.
    #[inline(always)]
    fn largest_poles_certify_collision(&self, largest_bbox: Rect, poles: &PolesSoA) -> bool {
        let largest = match self.largest_poles.get() {
            Some(largest) => largest,
            None => {
                let largest = LargestPoles::new(self.poles);
                self.largest_poles.set(Some(largest));
                largest
            }
        };
        let b = largest.bbox();
        let bboxes_overlap = (b.x_min <= largest_bbox.x_max) & (b.x_max >= largest_bbox.x_min) & (b.y_min <= largest_bbox.y_max) & (b.y_max >= largest_bbox.y_min);
        bboxes_overlap && poles_certify_collision(&largest, poles, self.epsilon)
    }

    #[inline(always)]
    fn penalty(&self) -> f32 {
        if self.penalty.get().is_nan() {
            let (a1, a2) = self.convex_hull_areas;
            self.penalty.set(calc_shape_penalty_from_areas(a1, a2));
        }
        self.penalty.get()
    }
}

impl<'a> Neighbors<'a> {
    fn new(layout: &'a Layout, item: &Item, current_pk: PItemKey, ct: &CollisionTracker) -> Self {
        let n = ct.size;
        let current_idx = ct.idx(current_pk);
        let item_shape = item.shape_cd();
        let mut current_hazard = None;

        let placeholder = Neighbor {
            hkey: HazKey::default(),
            entity: BasicHazardEntity::Exterior,
            poles: &[],
            epsilon: 0.0,
            weight: 1.0,
            convex_hull_areas: (0.0, 0.0),
            penalty: Cell::new(f32::NAN),
            largest_poles: Cell::new(None),
        };
        let mut entries = vec![placeholder; n];
        let mut bboxes: Vec<(Rect, u32)> = Vec::with_capacity(n);

        for (hkey, hazard) in layout.cde().hazards_map() {
            let entity = hazard.entity();
            match entity {
                BasicHazardEntity::PlacedItem { pk, .. } if pk == current_pk => {
                    current_hazard = Some((hkey, entity));
                }
                BasicHazardEntity::PlacedItem { pk, .. } => {
                    let idx = ct.idx(pk);
                    let shape: &'a SPolygon = hazard.shape();
                    bboxes.push((shape.bbox(), idx as u32));
                    let entry = &mut entries[idx];
                    entry.hkey = hkey;
                    entry.entity = entity;
                    entry.poles = &shape.surrogate().poles;
                    // Diameters and convex hull areas are invariant under the transformation of the item
                    entry.epsilon = calc_overlap_epsilon(shape.diameter(), item_shape.diameter());
                    entry.convex_hull_areas = (shape.surrogate().convex_hull_area, item_shape.surrogate().convex_hull_area);
                    entry.weight = ct.get_pair_weight_by_idx(current_idx, idx);
                }
                // Other hazards are left to the collision detection engine
                _ => {}
            }
        }
        bboxes.sort_unstable_by(|(a, i), (b, j)| a.x_min.total_cmp(&b.x_min).then(i.cmp(j)));
        let max_width = bboxes.iter().map(|(b, _)| b.x_max - b.x_min).fold(0.0, f32::max);

        // Pad to a multiple of `SCAN_WIDTH` with empty bounding boxes, which overlap with nothing
        let padded_len = bboxes.len().next_multiple_of(SCAN_WIDTH);
        let empty = Rect { x_min: f32::INFINITY, y_min: f32::INFINITY, x_max: f32::NEG_INFINITY, y_max: f32::NEG_INFINITY };
        bboxes.resize(padded_len, (empty, u32::MAX));

        Self {
            x_min: bboxes.iter().map(|(b, _)| b.x_min).collect(),
            y_min: bboxes.iter().map(|(b, _)| b.y_min).collect(),
            x_max: bboxes.iter().map(|(b, _)| b.x_max).collect(),
            y_max: bboxes.iter().map(|(b, _)| b.y_max).collect(),
            order: bboxes.iter().map(|(_, i)| *i).collect(),
            max_width,
            entries,
            current_hazard: current_hazard.expect("placed item should be registered in the CDE"),
        }
    }

    /// The neighbor with index `idx` in the [`CollisionTracker`]
    #[inline(always)]
    fn get(&self, idx: usize) -> &Neighbor<'a> {
        &self.entries[idx]
    }

    /// Calls `f` for every neighbor (and its index) whose bounding box overlaps `r`, until it returns `true`.
    /// Returns whether it did.
    #[inline(always)]
    fn any_overlapping(&self, r: Rect, mut f: impl FnMut(u32, &Neighbor<'a>) -> bool) -> bool {
        let n = self.x_min.len();
        let (lo, hi) = if n <= SCAN_ALL_LIMIT {
            // Scanning everything is cheaper than searching
            (0, n)
        } else {
            // Only the neighbors in [lo, hi) can overlap: those before start too far to the left to reach `r`, those after start right of it.
            let lo = self.x_min.partition_point(|&x| x < r.x_min - self.max_width);
            let hi = lo + self.x_min[lo..].partition_point(|&x| x <= r.x_max);
            (lo - lo % SCAN_WIDTH, hi.next_multiple_of(SCAN_WIDTH))
        };
        let chunks = self.x_min[lo..hi].chunks_exact(SCAN_WIDTH)
            .zip(self.y_min[lo..hi].chunks_exact(SCAN_WIDTH))
            .zip(self.x_max[lo..hi].chunks_exact(SCAN_WIDTH))
            .zip(self.y_max[lo..hi].chunks_exact(SCAN_WIDTH));
        for (c, (((x_min, y_min), x_max), y_max)) in chunks.enumerate() {
            // Byte `j` is set if the bounding box at position `lo + c * SCAN_WIDTH + j` overlaps `r`
            let mut hits = [0u8; SCAN_WIDTH];
            for j in 0..SCAN_WIDTH {
                hits[j] = u8::from((x_min[j] <= r.x_max) & (x_max[j] >= r.x_min) & (y_min[j] <= r.y_max) & (y_max[j] >= r.y_min));
            }
            let mut mask = u64::from_le_bytes(hits);
            while mask != 0 {
                let i = lo + c * SCAN_WIDTH + (mask.trailing_zeros() / 8) as usize;
                mask &= mask - 1;
                let idx = self.order[i];
                if f(idx, &self.entries[idx as usize]) {
                    return true;
                }
            }
        }
        false
    }
}

/// Number of bounding boxes that are tested at a time
const SCAN_WIDTH: usize = 8;

/// Up to this many neighbors, all of them are scanned
const SCAN_ALL_LIMIT: usize = 64;
