use jagua_rs::collision_detection::hazards::collector::HazardCollector;
use jagua_rs::collision_detection::hazards::{BasicHazardEntity, HazKey};

/// A [`HazardCollector`] for the evaluation of samples: cleared for every sample and rarely holding more than a handful of hazards.
#[derive(Debug, Default)]
pub struct SampleHazardCollector {
    detected: Vec<(HazKey, BasicHazardEntity)>,
}

impl SampleHazardCollector {
    pub fn clear(&mut self) {
        self.detected.clear();
    }
}

impl HazardCollector for SampleHazardCollector {
    type Entity = BasicHazardEntity;

    #[inline(always)]
    fn contains_key(&self, hkey: HazKey) -> bool {
        self.detected.iter().any(|(k, _)| *k == hkey)
    }

    fn insert(&mut self, hkey: HazKey, entity: BasicHazardEntity) {
        debug_assert!(!self.contains_key(hkey));
        self.detected.push((hkey, entity));
    }

    fn remove_by_key(&mut self, hkey: HazKey) {
        self.detected.retain(|(k, _)| *k != hkey);
    }

    fn len(&self) -> usize {
        self.detected.len()
    }

    fn iter(&self) -> impl Iterator<Item = (HazKey, &BasicHazardEntity)> {
        self.detected.iter().map(|(k, e)| (*k, e))
    }
}
