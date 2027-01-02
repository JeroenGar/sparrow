use crate::quantify::quantify_collision_poly_container;
use crate::quantify::overlap_proxy_soa::PolesSoA;
use crate::quantify::quantify_collision_poly_poly_bounded;
use crate::quantify::tracker::CollisionTracker;
use jagua_rs::collision_detection::hazards::BasicHazardEntity;
use jagua_rs::entities::{Layout, PItemKey};
use jagua_rs::geometry::primitives::SPolygon;
use jagua_rs::geometry::Transformation;

/// Computes Sparrow's collision loss as `jagua-rs` discovers hazards.
pub(super) struct CollisionLossEvaluator<'a> {
    layout: &'a Layout,
    ct: &'a CollisionTracker,
    current_pk: PItemKey,
    loss: f32,
    loss_bound: f32,
    /// Poles of the shape being evaluated
    pub(super) poles: PolesSoA,
}

impl<'a> CollisionLossEvaluator<'a> {
    pub(super) fn new(layout: &'a Layout, ct: &'a CollisionTracker, current_pk: PItemKey) -> Self {
        Self {
            layout,
            ct,
            current_pk,
            loss: 0.0,
            loss_bound: f32::INFINITY,
            poles: PolesSoA::default(),
        }
    }

    pub(super) fn reload(&mut self, loss_bound: f32, base_poles: &PolesSoA, t: &Transformation) {
        self.loss = 0.0;
        self.loss_bound = loss_bound;
        self.poles.transform_from(base_poles, t);
    }

    pub(super) fn add(&mut self, hazard: BasicHazardEntity, shape: &SPolygon) -> bool {
        // An unbounded evaluation stays unbounded even if accumulated loss overflows.
        // The slack prevents rounding errors from triggering an early exit, only the final comparison decides in close calls.
        let remaining = if self.loss_bound == f32::INFINITY {
            f32::INFINITY
        } else {
            self.loss_bound * (1.0 + 1e-5) - self.loss
        };
        let Some(extra_loss) = self.calc_weighted_loss_bounded(hazard, shape, remaining) else {
            return true;
        };
        self.loss += extra_loss;
        self.loss > self.loss_bound
    }

    pub(super) fn loss(&self) -> f32 {
        self.loss
    }

    fn calc_weighted_loss_bounded(
        &self,
        hazard: BasicHazardEntity,
        shape: &SPolygon,
        max_loss: f32,
    ) -> Option<f32> {
        match hazard {
            BasicHazardEntity::PlacedItem { pk: other_pk, .. } => {
                let other_shape = self.layout.placed_items()[other_pk].shape();
                let weight = self.ct.get_pair_weight(self.current_pk, other_pk);

                quantify_collision_poly_poly_bounded(other_shape, shape, &self.poles, max_loss / weight)
                    .map(|loss| loss * weight)
            }
            BasicHazardEntity::Exterior => Some(
                quantify_collision_poly_container(shape, self.layout.container().outer_cd().bbox())
                    * self.ct.get_container_weight(self.current_pk),
            ),
            _ => unimplemented!("unsupported hazard entity"),
        }
    }
}
