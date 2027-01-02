use jagua_rs::geometry::primitives::{Circle, Rect};
use jagua_rs::geometry::Transformation;
use std::array::from_fn;
use std::f32::consts::PI;

/// Number of poles processed at a time.
pub(crate) const LANES: usize = 8;

/// Up to [`LANES`] poles in a structure of arrays layout, padded with poles of radius 0 (which contribute nothing).
#[derive(Debug, Clone)]
struct PoleChunk {
    x: [f32; LANES],
    y: [f32; LANES],
    r: [f32; LANES],
}

/// Collection of poles with a memory layout that allows the compiler to vectorize [`overlap_area_proxy_bounded`].
#[derive(Debug, Clone, Default)]
pub struct PolesSoA(Vec<PoleChunk>);

impl PolesSoA {
    pub fn load(&mut self, poles: &[Circle]) {
        self.0.clear();
        self.0.extend(poles.chunks(LANES).map(|c| {
            let pole = |l: usize| c.get(l).unwrap_or(&c[0]);
            PoleChunk {
                x: from_fn(|l| pole(l).center.0),
                y: from_fn(|l| pole(l).center.1),
                r: from_fn(|l| c.get(l).map_or(0.0, |p| p.radius)),
            }
        }));
    }

    /// Loads the poles of `reference`, transformed by `t`.
    pub fn transform_from(&mut self, reference: &PolesSoA, t: &Transformation) {
        let m = t.matrix().map(|row| row.map(|v| v.into_inner()));
        self.0.clear();
        self.0.extend(reference.0.iter().map(|c| PoleChunk {
            x: from_fn(|l| m[0][0] * c.x[l] + m[0][1] * c.y[l] + m[0][2]),
            y: from_fn(|l| m[1][0] * c.x[l] + m[1][1] * c.y[l] + m[1][2]),
            r: c.r,
        }));
    }

    /// Bounding box of the largest poles (the first [`LANES`])
    #[inline(always)]
    pub fn largest_bbox(&self) -> Rect {
        let c = &self.0[0];
        let min = |v: [f32; LANES]| v.into_iter().fold(f32::INFINITY, f32::min);
        let max = |v: [f32; LANES]| v.into_iter().fold(f32::NEG_INFINITY, f32::max);
        Rect {
            x_min: min(from_fn(|l| c.x[l] - c.r[l])),
            y_min: min(from_fn(|l| c.y[l] - c.r[l])),
            x_max: max(from_fn(|l| c.x[l] + c.r[l])),
            y_max: max(from_fn(|l| c.y[l] + c.r[l])),
        }
    }

    /// Whether any of the largest poles penetrates one of the largest poles of `others` by more than `margin`.
    /// Poles lie inside their shape, so `true` proves that the shapes collide. `false` is inconclusive.
    #[inline(always)]
    pub fn largest_collide(&self, others: &[Circle], margin: f32) -> bool {
        let c = &self.0[0];
        others.iter().take(LANES).any(|p| {
            let sq_dist: [f32; LANES] = from_fn(|l| (p.center.0 - c.x[l]).powi(2) + (p.center.1 - c.y[l]).powi(2));
            let reach: [f32; LANES] = from_fn(|l| (p.radius + c.r[l]) - margin);
            let hits: [bool; LANES] = from_fn(|l| (reach[l] > 0.0) & (sq_dist[l] < reach[l] * reach[l]));
            hits.into_iter().fold(false, |a, b| a | b)
        })
    }
}

/// Same as [`overlap_area_proxy`](super::overlap_proxy::overlap_area_proxy), but returns `None` as soon as the proxy exceeds `max_overlap`.
///
/// Every step is a separate loop over all lanes, which compiles to packed instructions on both x86-64 and AArch64.
#[inline(always)]
pub fn overlap_area_proxy_bounded(poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, max_overlap: f32) -> Option<f32> {
    let (epsilon_sq, two_epsilon) = (epsilon * epsilon, 2.0 * epsilon);
    let mut acc = [0.0; LANES];
    let mut total_overlap = 0.0;
    for p1 in poles1 {
        let (x1, y1, r1) = (p1.center.0, p1.center.1, p1.radius);
        for p2 in &poles2.0 {
            let sq_dist: [f32; LANES] = from_fn(|l| (x1 - p2.x[l]).powi(2) + (y1 - p2.y[l]).powi(2));
            // Penetration depth between the poles (circles)
            let pd: [f32; LANES] = from_fn(|l| (r1 + p2.r[l]) - sq_dist[l].sqrt());
            let decay: [f32; LANES] = from_fn(|l| epsilon_sq / (two_epsilon - pd[l]));
            let pd_decay: [f32; LANES] = from_fn(|l| if pd[l] >= epsilon { pd[l] } else { decay[l] });
            for l in 0..LANES {
                acc[l] += pd_decay[l] * f32::min(r1, p2.r[l]);
            }
        }
        // All contributions are positive, so the total can only grow
        total_overlap = sum_lanes(&acc) * PI;
        if total_overlap > max_overlap {
            return None;
        }
    }
    debug_assert!(total_overlap.is_normal());
    Some(total_overlap)
}

#[inline(always)]
fn sum_lanes(v: &[f32; LANES]) -> f32 {
    let h: [f32; LANES / 2] = from_fn(|l| v[l] + v[l + LANES / 2]);
    (h[0] + h[2]) + (h[1] + h[3])
}
