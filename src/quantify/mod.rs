use crate::consts::OVERLAP_PROXY_EPSILON_DIAM_RATIO;
use crate::quantify::overlap_proxy::overlap_area_proxy;
use crate::quantify::pole_kernel::{overlap_area_proxy_bounded, overlap_area_proxy_finish, overlap_area_proxy_head, OverlapHead, PolesSoA};
use jagua_rs::geometry::geo_traits::DistanceTo;
use jagua_rs::geometry::primitives::{Circle, Rect, SPolygon};

pub mod overlap_proxy;
pub mod pole_kernel;
mod pair_matrix;
pub mod tracker;

/// Quantifies a collision between two simple polygons.
/// Algorithm 4 from https://doi.org/10.48550/arXiv.2509.13329
///
/// `poles2` should contain the poles of `s2`.
#[inline(always)]
pub fn quantify_collision_poly_poly(s1: &SPolygon, s2: &SPolygon, poles2: &PolesSoA) -> f32 {
    quantify_collision_poly_poly_bounded(s1, s2, poles2, f32::INFINITY)
        .expect("unbounded quantification always returns a loss")
}

/// Slack on the early-exit threshold of [`quantify_collision_poly_poly_bounded`], to absorb rounding errors
/// in converting the loss bound to an overlap bound. Ensures the early exit never rejects a loss below the bound.
const EARLY_EXIT_SLACK: f32 = 1.001;

/// Same as [`quantify_collision_poly_poly`], but returns `None` if the loss exceeds `max_loss`.
/// Most of the work is skipped once it is certain that the bound will be exceeded.
#[inline(always)]
pub fn quantify_collision_poly_poly_bounded(s1: &SPolygon, s2: &SPolygon, poles2: &PolesSoA, max_loss: f32) -> Option<f32> {
    let epsilon = calc_overlap_epsilon(s1.diameter(), s2.diameter());
    let penalty = calc_shape_penalty(s1, s2);
    quantify_collision_poles_bounded(&s1.surrogate().poles, poles2, epsilon, penalty, max_loss)
}

/// Core of [`quantify_collision_poly_poly_bounded`], operating directly on the poles of both shapes.
/// `epsilon` and `penalty` are those of the pair of shapes, see [`calc_overlap_epsilon`] and [`calc_shape_penalty`].
#[inline(always)]
pub fn quantify_collision_poles_bounded(poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, penalty: f32, max_loss: f32) -> Option<f32> {
    let max_overlap = max_overlap_for_loss(max_loss, epsilon, penalty);
    let overlap_proxy = overlap_area_proxy_bounded(poles1, poles2, epsilon, max_overlap)?;
    let loss = loss_from_overlap(overlap_proxy, epsilon, penalty);
    (loss <= max_loss).then_some(loss)
}

/// A collision of which only the largest poles of both shapes have been quantified.
/// Cheap to compute and provides a lower bound for the loss of the collision.
#[derive(Debug, Clone, Copy)]
pub struct PartialQuantification {
    head: OverlapHead,
    /// A lower bound for the loss of the collision
    pub loss_lower_bound: f32,
}

/// First part of [`quantify_collision_poles_bounded`], which can be completed with [`quantify_collision_poles_finish`].
#[inline(always)]
pub fn quantify_collision_poles_partial(poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, penalty: f32) -> PartialQuantification {
    let head = overlap_area_proxy_head(poles1, poles2, epsilon);
    PartialQuantification {
        head,
        loss_lower_bound: loss_from_overlap(head.lower_bound(), epsilon, penalty),
    }
}

/// Completes a [`PartialQuantification`] (for the same arguments). Returns `None` if the loss exceeds `max_loss`.
#[inline(always)]
pub fn quantify_collision_poles_finish(partial: PartialQuantification, poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, penalty: f32, max_loss: f32) -> Option<f32> {
    let max_overlap = max_overlap_for_loss(max_loss, epsilon, penalty);
    let overlap_proxy = overlap_area_proxy_finish(partial.head, poles1, poles2, epsilon, max_overlap)?;
    let loss = loss_from_overlap(overlap_proxy, epsilon, penalty);
    (loss <= max_loss).then_some(loss)
}

/// loss = sqrt(overlap + epsilon^2) * penalty
#[inline(always)]
fn loss_from_overlap(overlap_proxy: f32, epsilon: f32, penalty: f32) -> f32 {
    let overlap_proxy = overlap_proxy + epsilon.powi(2);
    debug_assert!(overlap_proxy.is_normal());
    overlap_proxy.sqrt() * penalty
}

/// Translates a bound on the loss into a (conservative) bound on the overlap proxy.
#[inline(always)]
fn max_overlap_for_loss(max_loss: f32, epsilon: f32, penalty: f32) -> f32 {
    let max_sqrt = max_loss / penalty;
    let max_overlap = (max_sqrt * max_sqrt - epsilon.powi(2)) * EARLY_EXIT_SLACK;
    // An unusable bound (NaN or infinite) disables the early exit
    if max_overlap.is_finite() { max_overlap } else { f32::INFINITY }
}

/// Poles that penetrate each other less than this distance only contribute marginally to the loss of a pair of shapes.
pub fn calc_overlap_epsilon(diameter1: f32, diameter2: f32) -> f32 {
    f32::max(diameter1, diameter2) * OVERLAP_PROXY_EPSILON_DIAM_RATIO
}

/// Scalar reference implementation of [`quantify_collision_poly_poly`].
pub fn quantify_collision_poly_poly_reference(s1: &SPolygon, s2: &SPolygon) -> f32 {
    let epsilon = calc_overlap_epsilon(s1.diameter(), s2.diameter());
    let overlap_proxy = overlap_area_proxy(s1.surrogate(), s2.surrogate(), epsilon) + epsilon.powi(2);
    overlap_proxy.sqrt() * calc_shape_penalty(s1, s2)
}

pub fn calc_shape_penalty(s1: &SPolygon, s2: &SPolygon) -> f32 {
    calc_shape_penalty_from_areas(s1.surrogate().convex_hull_area, s2.surrogate().convex_hull_area)
}

/// See [`calc_shape_penalty`]
pub fn calc_shape_penalty_from_areas(convex_hull_area1: f32, convex_hull_area2: f32) -> f32 {
    // The shape-based penalty between two shapes is defined as the geometric mean of the square roots of their convex hull areas.
    let p1 = f32::sqrt(convex_hull_area1);
    let p2 = f32::sqrt(convex_hull_area2);
    (p1 * p2).sqrt()
}

/// Quantifies a collision between a simple polygon and the exterior of the container.
#[inline(always)]
pub fn quantify_collision_poly_container(s: &SPolygon, c_bbox: Rect) -> f32 {
    let s_bbox = s.bbox();
    let overlap = match Rect::intersection(s_bbox, c_bbox) {
        Some(r) => {
            //intersection exist, calculate the area of the intersection (+ a small value to ensure it is never zero)
            (s_bbox.area() - r.area()) + 0.0001 * s_bbox.area()
        }
        None => {
            //no intersection, guide towards intersection with container
            s_bbox.area() + s_bbox.centroid().distance_to(&c_bbox.centroid())
        }
    };
    debug_assert!(overlap.is_normal());

    let penalty = calc_shape_penalty(s, s);

    2.0 * overlap.sqrt() * penalty
}
