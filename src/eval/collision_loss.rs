use crate::quantify::pole_kernel::PolesSoA;
use crate::quantify::{quantify_collision_poles_bounded, quantify_collision_poles_finish, quantify_collision_poles_partial, PartialQuantification};
use jagua_rs::geometry::primitives::Circle;

/// Slack applied when comparing losses that were not summed in the same order or were converted from a weighted into an unweighted loss.
/// Makes sure rounding errors can never cause a sample within the bound to be rejected early.
const BOUND_SLACK: f32 = 1.001;

/// Accumulates Sparrow's collision loss of a single sample, hazard by hazard, against an upper bound.
///
/// Collisions can be added in two steps: first only partially, which is cheap and yields a lower bound for their loss.
/// As soon as the losses and lower bounds combined exceed the upper bound, the sample is rejected, without completing them.
pub(super) struct CollisionLossEvaluator {
    /// Sum of the (weighted) loss of all completed collisions
    loss: f32,
    loss_bound: f32,
    /// Sum of the (weighted) lower bounds of all pending collisions
    pending_lower_bound: f32,
    n_pending: usize,
}

/// A collision which has only been partially quantified
#[derive(Clone, Copy)]
pub(super) struct PendingCollision {
    partial: PartialQuantification,
    weighted_lower_bound: f32,
}

impl CollisionLossEvaluator {
    pub(super) fn new() -> Self {
        Self {
            loss: 0.0,
            loss_bound: f32::INFINITY,
            pending_lower_bound: 0.0,
            n_pending: 0,
        }
    }

    /// Starts the evaluation of a new sample
    pub(super) fn reload(&mut self, loss_bound: f32) {
        self.loss = 0.0;
        self.loss_bound = loss_bound;
        self.pending_lower_bound = 0.0;
        self.n_pending = 0;
    }

    /// What a single extra collision can add to the loss before the bound is exceeded.
    /// An unbounded evaluation stays unbounded even if accumulated loss overflows.
    #[inline(always)]
    fn remaining(&self, pending_lower_bound: f32) -> f32 {
        if self.loss_bound == f32::INFINITY {
            f32::INFINITY
        } else {
            self.loss_bound - self.loss - pending_lower_bound
        }
    }

    /// Partially quantifies a collision with another item, represented by its poles.
    /// `poles` are those of the sample, `epsilon`, `penalty` and `weight` are those of the pair of items.
    /// Returns `None` if the loss bound is certain to be exceeded.
    #[inline(always)]
    pub(super) fn add_item_collision_partial(&mut self, other_poles: &[Circle], poles: &PolesSoA, epsilon: f32, penalty: f32, weight: f32) -> Option<PendingCollision> {
        let partial = quantify_collision_poles_partial(other_poles, poles, epsilon, penalty);
        let weighted_lower_bound = partial.loss_lower_bound * weight;
        self.pending_lower_bound += weighted_lower_bound;
        self.n_pending += 1;
        match self.loss + self.pending_lower_bound > self.loss_bound * BOUND_SLACK {
            true => None,
            false => Some(PendingCollision { partial, weighted_lower_bound }),
        }
    }

    /// Completes a pending collision (with the same arguments as it was created with).
    /// Returns `true` if the loss bound is now exceeded.
    #[inline(always)]
    pub(super) fn complete_item_collision(&mut self, pending: PendingCollision, other_poles: &[Circle], poles: &PolesSoA, epsilon: f32, penalty: f32, weight: f32) -> bool {
        // The lower bounds of the other pending collisions remain reserved
        self.n_pending -= 1;
        self.pending_lower_bound = match self.n_pending {
            0 => 0.0, // leave no rounding errors behind
            _ => f32::max(self.pending_lower_bound - pending.weighted_lower_bound, 0.0),
        };
        let remaining = self.remaining(self.pending_lower_bound / BOUND_SLACK);
        // The bound applies to the weighted loss, the early exit operates on the unweighted one
        let max_unweighted_loss = (remaining / weight) * BOUND_SLACK;
        match quantify_collision_poles_finish(pending.partial, other_poles, poles, epsilon, penalty, max_unweighted_loss) {
            Some(loss) if loss * weight <= remaining => self.add_weighted_loss(loss * weight),
            _ => true,
        }
    }

    /// Adds the loss of a collision with another item, represented by its poles.
    /// `poles` are those of the sample, `epsilon`, `penalty` and `weight` are those of the pair of items.
    /// Returns `true` if the loss bound is now exceeded.
    #[inline(always)]
    pub(super) fn add_item_collision(&mut self, other_poles: &[Circle], poles: &PolesSoA, epsilon: f32, penalty: f32, weight: f32) -> bool {
        debug_assert!(self.n_pending == 0, "pending collisions should be completed first");
        let remaining = self.remaining(0.0);
        // The bound applies to the weighted loss, the early exit operates on the unweighted one
        let max_unweighted_loss = (remaining / weight) * BOUND_SLACK;
        match quantify_collision_poles_bounded(other_poles, poles, epsilon, penalty, max_unweighted_loss) {
            Some(loss) if loss * weight <= remaining => self.add_weighted_loss(loss * weight),
            _ => true,
        }
    }

    /// Adds an already weighted loss. Returns `true` if the loss bound is now exceeded.
    #[inline(always)]
    pub(super) fn add_weighted_loss(&mut self, weighted_loss: f32) -> bool {
        self.loss += weighted_loss;
        self.loss > self.loss_bound
    }

    pub(super) fn loss(&self) -> f32 {
        self.loss
    }
}
