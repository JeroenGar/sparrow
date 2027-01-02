use crate::consts::OVERLAP_PROXY_EPSILON_DIAM_RATIO;
use crate::eval::collision_loss::CollisionLossEvaluator;
use crate::eval::hazard_collector::SampleHazardCollector;
use crate::eval::sample_eval::{SampleEval, SampleEvaluator};
use crate::quantify::overlap_proxy_soa::{PolesSoA, LANES};
use crate::quantify::tracker::CollisionTracker;
use jagua_rs::collision_detection::hazards::collector::{BasicHazardCollector, HazardCollector};
use jagua_rs::collision_detection::hazards::filter::NoFilter;
use jagua_rs::collision_detection::hazards::{BasicHazardEntity, HazKey};
use jagua_rs::entities::{Item, Layout, PItemKey};
use jagua_rs::geometry::geo_traits::TransformableFrom;
use jagua_rs::geometry::primitives::{Circle, Rect, SPolygon};
use jagua_rs::geometry::DTransformation;
use std::array::from_fn;

pub struct SeparationEvaluator<'a> {
    layout: &'a Layout,
    item: &'a Item,
    collector: SampleHazardCollector,
    current_hazard: (HazKey, BasicHazardEntity),
    loss_evaluator: CollisionLossEvaluator<'a>,
    /// Poles of the item, before any transformation
    base_poles: PolesSoA,
    neighbors: Neighbors<'a>,
    shape_buff: SPolygon,
    n_evals: usize,
}

impl<'a> SeparationEvaluator<'a> {
    pub fn new(
        layout: &'a Layout,
        item: &'a Item,
        current_pk: PItemKey,
        ct: &'a CollisionTracker,
    ) -> Self {
        let current_entity = BasicHazardEntity::from((current_pk, &layout.placed_items()[current_pk]));
        let current_haz_key = layout
            .cde()
            .haz_key(&current_entity)
            .expect("placed item should be registered in the CDE");
        let current_hazard = (current_haz_key, current_entity);

        let mut base_poles = PolesSoA::default();
        base_poles.load(&item.shape_cd().surrogate().poles);

        Self {
            layout,
            item,
            collector: SampleHazardCollector::default(),
            current_hazard,
            loss_evaluator: CollisionLossEvaluator::new(layout, ct, current_pk),
            base_poles,
            neighbors: Neighbors::new(layout, item, current_haz_key),
            shape_buff: item.shape_cd().as_ref().clone(),
            n_evals: 0,
        }
    }
}

impl<'a> SampleEvaluator for SeparationEvaluator<'a> {
    /// Evaluates a transformation. An upper bound can be provided to early terminate the process.
    /// Algorithm 7 from https://doi.org/10.48550/arXiv.2509.13329
    fn evaluate_sample(&mut self, dt: DTransformation, upper_bound: Option<SampleEval>) -> SampleEval {
        self.n_evals += 1;
        let cde = self.layout.cde();

        // Calculate an upper bound of quantification, above which samples are guaranteed to be rejected (because they are dominated by previous ones).
        let loss_bound = match upper_bound {
            Some(SampleEval::Collision { loss }) => loss,
            Some(SampleEval::Clear { .. }) => 0.0,
            _ => f32::INFINITY,
        };
        let base_shape = self.item.shape_cd().as_ref();
        let transf = dt.compose();
        self.collector.clear();
        // Mark the moving item's existing hazard as already collected so traversal skips it.
        self.collector.insert(self.current_hazard.0, self.current_hazard.1);
        let n_ignored_hazards = self.collector.len();
        self.loss_evaluator.reload(loss_bound, &self.base_poles, &transf);

        // First only consider collisions that the largest poles can prove.
        // This rejects most samples, without transforming the full shape or inspecting any edges.
        let stopped_by_poles = self.neighbors.any_overlapping(self.loss_evaluator.poles.largest_bbox(), |n| {
            self.loss_evaluator.poles.largest_collide(n.poles, n.margin) && {
                self.collector.insert(n.hkey, n.entity);
                self.loss_evaluator.add(n.entity, base_shape)
            }
        });
        if stopped_by_poles {
            return SampleEval::Invalid;
        }

        // Then detect all remaining collisions with the full shape.
        let shape = &*self.shape_buff.transform_from(base_shape, &transf);
        debug_assert!({
            let mut detected = BasicHazardCollector::new();
            cde.collect_poly_collisions(shape, &NoFilter, &mut detected);
            self.collector.iter().all(|(hkey, _)| hkey == self.current_hazard.0 || detected.contains_key(hkey))
        }, "collisions proven by the poles should also be detected by the engine");
        let stopped = cde.collect_poly_collisions_until(shape, &NoFilter, &mut self.collector, |hazard| {
            self.loss_evaluator.add(hazard, shape)
        });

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

/// All other items in the layout.
struct Neighbors<'a> {
    items: Vec<Neighbor<'a>>,
    /// Bounding boxes of `items`, in chunks that can be tested at once
    bboxes: Vec<BboxChunk>,
}

struct Neighbor<'a> {
    hkey: HazKey,
    entity: BasicHazardEntity,
    poles: &'a [Circle],
    /// Poles that penetrate each other less than this contribute little to the loss
    margin: f32,
}

struct BboxChunk {
    x_min: [f32; LANES],
    y_min: [f32; LANES],
    x_max: [f32; LANES],
    y_max: [f32; LANES],
}

impl<'a> Neighbors<'a> {
    fn new(layout: &'a Layout, item: &Item, current_hkey: HazKey) -> Self {
        let (items, bboxes): (Vec<_>, Vec<_>) = layout.cde().hazards_map().iter()
            .filter(|(hkey, h)| *hkey != current_hkey && matches!(h.entity(), BasicHazardEntity::PlacedItem { .. }))
            .map(|(hkey, h)| {
                let shape: &'a SPolygon = h.shape();
                let margin = f32::max(shape.diameter(), item.shape_cd().diameter()) * OVERLAP_PROXY_EPSILON_DIAM_RATIO;
                (Neighbor { hkey, entity: h.entity(), poles: &shape.surrogate().poles, margin }, shape.bbox())
            })
            .unzip();
        let bboxes = bboxes.chunks(LANES).map(|c| BboxChunk {
            // Unused lanes never overlap with anything
            x_min: from_fn(|l| c.get(l).map_or(f32::INFINITY, |b| b.x_min)),
            y_min: from_fn(|l| c.get(l).map_or(f32::INFINITY, |b| b.y_min)),
            x_max: from_fn(|l| c.get(l).map_or(f32::NEG_INFINITY, |b| b.x_max)),
            y_max: from_fn(|l| c.get(l).map_or(f32::NEG_INFINITY, |b| b.y_max)),
        }).collect();
        Self { items, bboxes }
    }

    /// Calls `f` for every item whose bounding box overlaps `r`, until it returns `true`. Returns whether it did.
    #[inline(always)]
    fn any_overlapping(&self, r: Rect, mut f: impl FnMut(&Neighbor<'a>) -> bool) -> bool {
        self.bboxes.iter().zip(self.items.chunks(LANES)).any(|(b, items)| {
            let hits: [u8; LANES] = from_fn(|l| {
                ((b.x_min[l] <= r.x_max) & (b.x_max[l] >= r.x_min) & (b.y_min[l] <= r.y_max) & (b.y_max[l] >= r.y_min)) as u8
            });
            let mut mask = u64::from_le_bytes(hits);
            while mask != 0 {
                if f(&items[mask.trailing_zeros() as usize / 8]) {
                    return true;
                }
                mask &= mask - 1;
            }
            false
        })
    }
}
