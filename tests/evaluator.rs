#[cfg(test)]
mod evaluator_tests {
    use anyhow::Result;
    use jagua_rs::collision_detection::hazards::collector::BasicHazardCollector;
    use jagua_rs::collision_detection::hazards::filter::NoFilter;
    use jagua_rs::collision_detection::hazards::BasicHazardEntity;
    use jagua_rs::entities::{Layout, PItemKey};
    use jagua_rs::geometry::geo_traits::TransformableFrom;
    use jagua_rs::geometry::DTransformation;
    use jagua_rs::io::import::Importer;
    use rand::rngs::Xoshiro256PlusPlus;
    use rand::SeedableRng;
    use sparrow::config::DEFAULT_SPARROW_CONFIG;
    use sparrow::consts::LBF_SAMPLE_CONFIG;
    use sparrow::eval::sample_eval::{SampleEval, SampleEvaluator};
    use sparrow::eval::sep_evaluator::SeparationEvaluator;
    use sparrow::optimizer::lbf::LBFBuilder;
    use sparrow::quantify::tracker::CollisionTracker;
    use sparrow::quantify::{quantify_collision_poly_container, quantify_collision_poly_poly_reference};
    use sparrow::sample::uniform_sampler::UniformBBoxSampler;
    use sparrow::util::io;
    use std::path::Path;
    use test_case::test_case;

    const N_ITEMS: usize = 12;
    const N_SAMPLES_PER_ITEM: usize = 300;
    /// Relative tolerance between both evaluations, which sum the same terms in a different order
    const TOLERANCE: f32 = 1e-3;

    /// Evaluates a sample in the most straightforward way:
    /// detect all collisions with the engine and quantify each of them with the scalar reference implementation.
    fn reference_eval(layout: &Layout, ct: &CollisionTracker, pk: PItemKey, dt: DTransformation) -> SampleEval {
        let pi = &layout.placed_items()[pk];
        let item_shape = pi.item().shape_cd();
        let mut shape = item_shape.as_ref().clone();
        shape.transform_from(item_shape.as_ref(), &dt.compose());

        let mut collector = BasicHazardCollector::new();
        layout.cde().collect_poly_collisions(&shape, &NoFilter, &mut collector);
        // The item does not collide with itself
        collector.retain(|_, entity| *entity != BasicHazardEntity::from((pk, pi)));

        if collector.is_empty() {
            return SampleEval::Clear { loss: 0.0 };
        }
        let loss = collector.iter().map(|(_, entity)| match entity {
            BasicHazardEntity::PlacedItem { pk: other_pk, .. } => {
                let other_shape = layout.placed_items()[*other_pk].shape();
                quantify_collision_poly_poly_reference(other_shape, &shape) * ct.get_pair_weight(pk, *other_pk)
            }
            BasicHazardEntity::Exterior => {
                quantify_collision_poly_container(&shape, layout.container().outer_cd().bbox()) * ct.get_container_weight(pk)
            }
            _ => unimplemented!(),
        }).sum();
        SampleEval::Collision { loss }
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= TOLERANCE * f32::max(a.abs(), b.abs())
    }

    #[test_case("swim.json"; "swim")]
    #[test_case("shirts.json"; "shirts")]
    #[test_case("trousers.json"; "trousers")]
    #[test_case("albano.json"; "albano")]
    fn separation_evaluator_matches_reference(path: &str) -> Result<()> {
        let config = DEFAULT_SPARROW_CONFIG;
        let (json_instance, _) = io::read_spp_input(Path::new(&format!("data/input/{path}")))?;
        let importer = Importer::new(config.cde_config, config.poly_simpl_tolerance, config.narrow_concavity_cutoff_ratio);
        let instance = jagua_rs::probs::spp::io::import_instance(&importer, &json_instance)?;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let builder = LBFBuilder::new(instance, rng.clone(), LBF_SAMPLE_CONFIG)?.construct()?;
        let layout = builder.prob.layout();
        let ct = CollisionTracker::new(layout);
        let container_bbox = layout.container().outer_cd().bbox();

        let (mut n_clear, mut n_colliding, mut n_rejected) = (0, 0, 0);

        let n_placed = layout.placed_items().len();
        for (pk, pi) in layout.placed_items().iter().step_by(usize::max(n_placed / N_ITEMS, 1)) {
            let item = pi.item();
            let sampler = UniformBBoxSampler::new(container_bbox, item, container_bbox).expect("item should fit in the container");
            let mut evaluator = SeparationEvaluator::new(layout, item, pk, &ct);

            for _ in 0..N_SAMPLES_PER_ITEM {
                let dt = sampler.sample(&mut rng);
                let reference = reference_eval(layout, &ct, pk, dt);

                // Without an upper bound, the evaluation should match the reference
                let eval = evaluator.evaluate_sample(dt, None);
                let loss = match (eval, reference) {
                    (SampleEval::Clear { .. }, SampleEval::Clear { .. }) => {
                        n_clear += 1;
                        continue;
                    }
                    (SampleEval::Collision { loss }, SampleEval::Collision { loss: ref_loss }) => {
                        assert!(approx(loss, ref_loss), "loss {loss} does not match reference {ref_loss} for {dt}");
                        n_colliding += 1;
                        loss
                    }
                    _ => panic!("evaluation {eval:?} does not match reference {reference:?} for {dt}"),
                };

                // With an upper bound, the sample should either be rejected or evaluate exactly the same
                for factor in [0.01, 0.25, 0.5, 0.9, 0.99, 1.01, 1.1, 2.0, 100.0] {
                    let bound = loss * factor;
                    match evaluator.evaluate_sample(dt, Some(SampleEval::Collision { loss: bound })) {
                        SampleEval::Invalid => {
                            assert!(loss > bound, "sample with loss {loss} rejected for bound {bound} ({dt})");
                            n_rejected += 1;
                        }
                        SampleEval::Collision { loss: bounded_loss } => {
                            assert!(approx(bounded_loss, loss), "loss {bounded_loss} with bound {bound} does not match {loss} ({dt})");
                            // Samples that are clearly dominated should have been rejected
                            assert!(factor > 0.99, "sample with loss {loss} not rejected for bound {bound} ({dt})");
                        }
                        SampleEval::Clear { .. } => panic!("colliding sample evaluated as clear ({dt})"),
                    }
                }
                // Any collision is dominated by a clear sample
                assert!(matches!(evaluator.evaluate_sample(dt, Some(SampleEval::Clear { loss: 0.0 })), SampleEval::Invalid));
            }
        }
        println!("[TEST] {path}: {n_clear} clear, {n_colliding} colliding, {n_rejected} rejected");
        assert!(n_colliding > 100, "too few colliding samples to be meaningful");
        Ok(())
    }
}
