//! Vectorized kernel to compute the overlap proxy between two sets of poles.
//!
//! The kernel is written in plain Rust, in a shape the compiler reliably auto-vectorizes:
//! the poles of one shape are stored as a structure of arrays, padded to a multiple of [`LANES`],
//! and every lane accumulates into its own partial sum.
//! The order of all floating-point operations is fixed by the source code (not by the instruction set),
//! so results are identical across targets and vector widths.

use jagua_rs::geometry::primitives::{Circle, Rect};
use jagua_rs::geometry::Transformation;
use std::f32::consts::PI;

/// Number of independent partial sums (and the width of the vectors the kernel is written for).
pub const LANES: usize = 8;

/// Poles in a structure of arrays layout, padded with inert poles to a multiple of [`LANES`].
#[derive(Debug, Clone, Default)]
pub struct PolesSoA {
    x: Vec<f32>,
    y: Vec<f32>,
    r: Vec<f32>,
}

impl PolesSoA {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the contents with `poles`, reusing the existing allocations.
    pub fn load(&mut self, poles: &[Circle]) {
        let padded_len = poles.len().next_multiple_of(LANES);
        self.x.clear();
        self.y.clear();
        self.r.clear();
        self.x.extend(poles.iter().map(|p| p.center.0));
        self.y.extend(poles.iter().map(|p| p.center.1));
        self.r.extend(poles.iter().map(|p| p.radius));
        // Padding poles have radius 0, which makes their contribution exactly 0
        // (every contribution is multiplied by the smallest radius of the pair).
        // They are placed on top of the first pole to keep all intermediate values well-behaved.
        let (pad_x, pad_y) = poles.first().map_or((0.0, 0.0), |p| (p.center.0, p.center.1));
        self.x.resize(padded_len, pad_x);
        self.y.resize(padded_len, pad_y);
        self.r.resize(padded_len, 0.0);
    }

    /// Replaces the contents with the poles of `reference`, transformed by `t`.
    /// Yields exactly the same poles as transforming them with [`jagua_rs`](jagua_rs::geometry::geo_traits::TransformableFrom).
    #[inline]
    pub fn transform_from(&mut self, reference: &PolesSoA, t: &Transformation) {
        let n = reference.x.len();
        if self.x.len() != n {
            self.x.resize(n, 0.0);
            self.y.resize(n, 0.0);
            self.r.resize(n, 0.0);
        }
        self.r.copy_from_slice(&reference.r);
        let m = t.matrix();
        let (m00, m01, m02) = (m[0][0].into_inner(), m[0][1].into_inner(), m[0][2].into_inner());
        let (m10, m11, m12) = (m[1][0].into_inner(), m[1][1].into_inner(), m[1][2].into_inner());
        for (((x, y), &rx), &ry) in self.x.iter_mut().zip(self.y.iter_mut()).zip(&reference.x).zip(&reference.y) {
            *x = m00 * rx + m01 * ry + m02;
            *y = m10 * rx + m11 * ry + m12;
        }
    }

    /// The bounding box of the first `n` poles (rounded up to a multiple of [`LANES`]).
    /// Only meaningful if at least one pole is loaded.
    #[inline]
    pub fn bbox_of_first(&self, n: usize) -> Rect {
        let n = usize::min(n.next_multiple_of(LANES), self.x.len());
        Self::bbox_of(&self.x[..n], &self.y[..n], &self.r[..n])
    }

    /// The bounding box of all poles. Only meaningful if at least one pole is loaded.
    #[inline]
    pub fn bbox(&self) -> Rect {
        Self::bbox_of(&self.x, &self.y, &self.r)
    }

    #[inline(always)]
    fn bbox_of(xs: &[f32], ys: &[f32], rs: &[f32]) -> Rect {
        // Every lane tracks its own extremes, padding poles lie inside the first pole and have no effect
        let mut min_x = [f32::INFINITY; LANES];
        let mut min_y = [f32::INFINITY; LANES];
        let mut max_x = [f32::NEG_INFINITY; LANES];
        let mut max_y = [f32::NEG_INFINITY; LANES];
        let chunks = xs.chunks_exact(LANES)
            .zip(ys.chunks_exact(LANES))
            .zip(rs.chunks_exact(LANES));
        for ((x, y), r) in chunks {
            for l in 0..LANES {
                min_x[l] = min_x[l].min(x[l] - r[l]);
                min_y[l] = min_y[l].min(y[l] - r[l]);
                max_x[l] = max_x[l].max(x[l] + r[l]);
                max_y[l] = max_y[l].max(y[l] + r[l]);
            }
        }
        Rect {
            x_min: min_x.into_iter().fold(f32::INFINITY, f32::min),
            y_min: min_y.into_iter().fold(f32::INFINITY, f32::min),
            x_max: max_x.into_iter().fold(f32::NEG_INFINITY, f32::max),
            y_max: max_y.into_iter().fold(f32::NEG_INFINITY, f32::max),
        }
    }

    /// The first [`LANES`] poles, which are the largest
    #[inline(always)]
    fn first_lanes(&self) -> Option<(&[f32; LANES], &[f32; LANES], &[f32; LANES])> {
        Some((self.x.first_chunk()?, self.y.first_chunk()?, self.r.first_chunk()?))
    }

    /// Number of poles, including padding
    pub fn padded_len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

/// The [`LANES`] largest poles of a shape, padded with inert poles if the shape has fewer.
#[derive(Debug, Clone, Copy)]
pub struct LargestPoles {
    x: [f32; LANES],
    y: [f32; LANES],
    r: [f32; LANES],
    bbox: Rect,
}

impl LargestPoles {
    /// `poles` are expected to be sorted by decreasing radius and not be empty.
    pub fn new(poles: &[Circle]) -> Self {
        let first = poles.first().expect("a shape has at least one pole");
        // Padding poles are placed on top of the first pole with radius 0, they can only overlap something the first pole also overlaps
        let mut largest = Self {
            x: [first.center.0; LANES],
            y: [first.center.1; LANES],
            r: [0.0; LANES],
            bbox: first.bbox(),
        };
        for (l, p) in poles.iter().take(LANES).enumerate() {
            largest.x[l] = p.center.0;
            largest.y[l] = p.center.1;
            largest.r[l] = p.radius;
            largest.bbox = Rect::bounding_rect(largest.bbox, p.bbox());
        }
        largest
    }

    /// The bounding box of these poles
    pub fn bbox(&self) -> Rect {
        self.bbox
    }
}

/// Returns `true` only if one of the largest poles of a shape overlaps one of the largest poles of another (the first [`LANES`] of `poles2`)
/// by more than `margin`.
///
/// Poles are fully contained in the shape they represent.
/// A `true` therefore proves that the two shapes collide, without inspecting their edges.
/// A `false` is inconclusive.
#[inline]
pub fn poles_certify_collision(poles1: &LargestPoles, poles2: &PolesSoA, margin: f32) -> bool {
    let Some((x2, y2, r2)) = poles2.first_lanes() else {
        return false;
    };
    let mut certified = [false; LANES];
    for i in 0..LANES {
        let (x1, y1, r1) = (poles1.x[i], poles1.y[i], poles1.r[i]);
        for l in 0..LANES {
            let dx = x1 - x2[l];
            let dy = y1 - y2[l];
            // Centers are closer than the sum of radii minus the margin (compared in squared form to avoid the square root)
            let reach = (r1 + r2[l]) - margin;
            certified[l] |= (reach > 0.0) & (dx * dx + dy * dy < reach * reach);
        }
    }
    certified.iter().any(|c| *c)
}

/// Calculates a proxy for the overlap area between two sets of poles.
/// Algorithm 3 from https://doi.org/10.48550/arXiv.2509.13329
///
/// Gives up and returns `None` as soon as the proxy is certain to exceed `max_overlap`:
/// every pole pair contributes a positive amount, so the running total only grows.
#[inline]
pub fn overlap_area_proxy_bounded(poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, max_overlap: f32) -> Option<f32> {
    let head = overlap_area_proxy_head(poles1, poles2, epsilon);
    if head.lower_bound() > max_overlap {
        return None;
    }
    overlap_area_proxy_finish(head, poles1, poles2, epsilon, max_overlap)
}

/// The contribution of the largest poles of two shapes to their overlap proxy.
/// This is generally a large part of the total, for a fraction of the work.
#[derive(Debug, Clone, Copy)]
pub struct OverlapHead {
    acc: [f32; LANES],
}

impl OverlapHead {
    /// A lower bound for the overlap proxy: the remaining poles can only add to it.
    #[inline(always)]
    pub fn lower_bound(&self) -> f32 {
        sum_lanes(&self.acc) * PI
    }
}

/// Number of (largest) poles of both shapes that make up the [`OverlapHead`]
const HEAD: usize = LANES;

/// First part of [`overlap_area_proxy_bounded`]: only processes the largest poles of both shapes.
/// Poles are sorted by decreasing radius, and the largest poles of both shapes generally contribute the most.
#[inline]
pub fn overlap_area_proxy_head(poles1: &[Circle], poles2: &PolesSoA, epsilon: f32) -> OverlapHead {
    let consts = (epsilon, epsilon * epsilon, 2.0 * epsilon);
    let head1 = &poles1[..usize::min(HEAD, poles1.len())];
    let head2 = usize::min(HEAD, poles2.x.len());
    let mut acc = [0.0f32; LANES];
    for p1 in head1 {
        add_row(p1, &poles2.x[..head2], &poles2.y[..head2], &poles2.r[..head2], consts, &mut acc);
    }
    OverlapHead { acc }
}

/// Second part of [`overlap_area_proxy_bounded`]: processes all pole pairs not yet covered by `head`.
#[inline]
pub fn overlap_area_proxy_finish(head: OverlapHead, poles1: &[Circle], poles2: &PolesSoA, epsilon: f32, max_overlap: f32) -> Option<f32> {
    // The running total is compared before scaling with PI
    let max_unscaled_overlap = max_overlap / PI;
    let consts = (epsilon, epsilon * epsilon, 2.0 * epsilon);
    let mut acc = head.acc;

    let (head1, tail1) = poles1.split_at(usize::min(HEAD, poles1.len()));
    let head2 = usize::min(HEAD, poles2.x.len());
    for p1 in head1 {
        add_row(p1, &poles2.x[head2..], &poles2.y[head2..], &poles2.r[head2..], consts, &mut acc);
        if sum_lanes(&acc) > max_unscaled_overlap {
            return None;
        }
    }
    for p1 in tail1 {
        add_row(p1, &poles2.x, &poles2.y, &poles2.r, consts, &mut acc);
        if sum_lanes(&acc) > max_unscaled_overlap {
            return None;
        }
    }
    let total_overlap = sum_lanes(&acc) * PI;
    debug_assert!(total_overlap.is_normal());
    Some(total_overlap)
}

/// Adds the contributions of a pole of the first shape and a set of poles of the second shape to the partial sums.
#[inline(always)]
fn add_row(p1: &Circle, x2: &[f32], y2: &[f32], r2: &[f32], (epsilon, epsilon_sq, two_epsilon): (f32, f32, f32), acc: &mut [f32; LANES]) {
    let (x1, y1, r1) = (p1.center.0, p1.center.1, p1.radius);
    let chunks = x2.chunks_exact(LANES)
        .zip(y2.chunks_exact(LANES))
        .zip(r2.chunks_exact(LANES));
    for ((x2, y2), r2) in chunks {
        for l in 0..LANES {
            let dx = x1 - x2[l];
            let dy = y1 - y2[l];
            // Penetration depth between the two poles (circles)
            let pd = (r1 + r2[l]) - (dx * dx + dy * dy).sqrt();
            // Decays smoothly to zero for poles that are not overlapping
            let pd_decay = if pd >= epsilon { pd } else { epsilon_sq / (two_epsilon - pd) };
            acc[l] += pd_decay * f32::min(r1, r2[l]);
        }
    }
}

#[inline(always)]
fn sum_lanes(acc: &[f32; LANES]) -> f32 {
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jagua_rs::geometry::geo_traits::Transformable;
    use jagua_rs::geometry::primitives::Point;
    use jagua_rs::geometry::DTransformation;
    use rand::rngs::Xoshiro256PlusPlus;
    use rand::{RngExt, SeedableRng};

    fn random_poles(rng: &mut Xoshiro256PlusPlus, n: usize, spread: f32) -> Vec<Circle> {
        (0..n).map(|_| Circle {
            center: Point(rng.random_range(-spread..spread), rng.random_range(-spread..spread)),
            radius: rng.random_range(0.01..1.0),
        }).collect()
    }

    fn soa_of(poles: &[Circle]) -> PolesSoA {
        let mut soa = PolesSoA::new();
        soa.load(poles);
        soa
    }

    /// Straightforward implementation of the overlap proxy
    fn reference(poles1: &[Circle], poles2: &[Circle], epsilon: f32) -> f64 {
        let mut total = 0.0f64;
        for p1 in poles1 {
            for p2 in poles2 {
                let (dx, dy) = ((p1.center.0 - p2.center.0) as f64, (p1.center.1 - p2.center.1) as f64);
                let pd = (p1.radius + p2.radius) as f64 - (dx * dx + dy * dy).sqrt();
                let eps = epsilon as f64;
                let pd_decay = if pd >= eps { pd } else { eps * eps / (-pd + 2.0 * eps) };
                total += pd_decay * f32::min(p1.radius, p2.radius) as f64;
            }
        }
        total * std::f64::consts::PI
    }

    #[test]
    fn kernel_matches_reference() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        for n1 in [1, 3, 8, 17, 64] {
            for n2 in [1, 5, 8, 9, 16, 63, 64] {
                for spread in [0.5, 3.0, 50.0] {
                    let (p1, p2) = (random_poles(&mut rng, n1, spread), random_poles(&mut rng, n2, spread));
                    let soa = soa_of(&p2);
                    let epsilon = 0.05;
                    let expected = reference(&p1, &p2, epsilon);
                    let actual = overlap_area_proxy_bounded(&p1, &soa, epsilon, f32::INFINITY).unwrap() as f64;
                    assert!((actual - expected).abs() <= expected * 1e-4, "{actual} != {expected}");

                    // a bound clearly above the result must not trigger, one clearly below must
                    assert!(overlap_area_proxy_bounded(&p1, &soa, epsilon, (expected * 1.01) as f32).is_some());
                    assert!(overlap_area_proxy_bounded(&p1, &soa, epsilon, (expected * 0.99) as f32).is_none());

                    // the head is a lower bound, and all of it if both shapes have few poles
                    let head = overlap_area_proxy_head(&p1, &soa, epsilon).lower_bound() as f64;
                    assert!(head <= expected * 1.0001);
                    assert!(head >= expected * 0.9999 || n1 > LANES || n2 > LANES);
                }
            }
        }
    }

    #[test]
    fn certificate_is_sound() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let (mut n_certified, mut n_total) = (0, 0);
        for n1 in [1, 4, 16] {
            for n2 in [1, 7, 8, 20] {
                for spread in [1.0, 3.0, 10.0, 50.0] {
                    for _ in 0..20 {
                        let (p1, p2) = (random_poles(&mut rng, n1, spread), random_poles(&mut rng, n2, spread));
                        let soa = soa_of(&p2);
                        let margin = 0.05;
                        let overlaps = |a: &Circle, b: &Circle, margin: f32| {
                            let (dx, dy) = (a.center.0 - b.center.0, a.center.1 - b.center.1);
                            (dx * dx + dy * dy).sqrt() < a.radius + b.radius - margin
                        };
                        // certification implies a real overlap, and a clear overlap (of any of the poles) is certified
                        let certified = poles_certify_collision(&LargestPoles::new(&p1), &soa, margin);
                        let (l1, l2) = (&p1[..n1.min(LANES)], &p2[..n2.min(LANES)]);
                        let any_overlap = l1.iter().any(|a| l2.iter().any(|b| overlaps(a, b, margin * 0.99)));
                        let any_clear_overlap = l1.iter().any(|a| l2.iter().any(|b| overlaps(a, b, margin * 1.01)));
                        assert!(!certified || any_overlap);
                        assert!(certified || !any_clear_overlap);
                        n_certified += certified as usize;
                        n_total += 1;
                    }
                }
            }
        }
        assert!(n_certified > 0 && n_certified < n_total);
    }

    #[test]
    fn transform_and_bbox_match_jagua() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
        let mut transformed_soa = PolesSoA::new();
        for n in [1, 5, 8, 13, 64] {
            let poles = random_poles(&mut rng, n, 10.0);
            let dt = DTransformation::new(rng.random_range(-3.0..3.0), (rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0)))
                .with_reflection(n % 2 == 0);
            let t = dt.compose();
            transformed_soa.transform_from(&soa_of(&poles), &t);

            let mut transformed_poles = poles.clone();
            transformed_poles.iter_mut().for_each(|p| { p.transform(&t); });
            let expected = soa_of(&transformed_poles);
            assert_eq!(transformed_soa.x, expected.x);
            assert_eq!(transformed_soa.y, expected.y);
            assert_eq!(transformed_soa.r, expected.r);

            let bbox = transformed_soa.bbox();
            let expected_bbox = transformed_poles.iter().map(|p| p.bbox()).reduce(Rect::bounding_rect).unwrap();
            assert_eq!(bbox, expected_bbox);
            let largest = LargestPoles::new(&transformed_poles);
            assert_eq!(largest.bbox(), transformed_soa.bbox_of_first(LANES));
        }
    }
}
