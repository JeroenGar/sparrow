use jagua_rs::collision_detection::hazards::collector::HazardCollector;
use jagua_rs::collision_detection::hazards::{BasicHazardEntity, HazKey};
use slotmap::Key;

/// A [`HazardCollector`] tailored to the evaluation of samples:
/// it is cleared for every sample and rarely holds more than a handful of hazards.
///
/// Membership is tracked in a bitset indexed by the slot of the keys, which makes the
/// (very frequent) negative lookups during a query and clearing practically free.
#[derive(Clone, Debug, Default)]
pub struct SampleHazardCollector {
    detected: Vec<(HazKey, BasicHazardEntity)>,
    /// Bit `i` is set if a key occupying slot `i` has been detected
    slot_bits: Vec<u64>,
}

impl SampleHazardCollector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        // Only reset the words that were touched
        for (hkey, _) in self.detected.drain(..) {
            let slot = Self::slot(hkey);
            self.slot_bits[slot / 64] = 0;
        }
    }

    /// The slot a key occupies in its slot map (the low 32 bits of its FFI representation).
    /// Keys that are valid at the same time never share a slot.
    #[inline(always)]
    fn slot(hkey: HazKey) -> usize {
        (hkey.data().as_ffi() & 0xffff_ffff) as usize
    }
}

impl HazardCollector for SampleHazardCollector {
    type Entity = BasicHazardEntity;

    #[inline(always)]
    fn contains_key(&self, hkey: HazKey) -> bool {
        let slot = Self::slot(hkey);
        match self.slot_bits.get(slot / 64) {
            // Verify hits against the actual keys, slots are reused by different keys over time
            Some(word) if (word >> (slot % 64)) & 1 == 1 => self.detected.iter().any(|(k, _)| *k == hkey),
            _ => false,
        }
    }

    #[inline(always)]
    fn insert(&mut self, hkey: HazKey, entity: BasicHazardEntity) {
        if self.contains_key(hkey) {
            return;
        }
        let slot = Self::slot(hkey);
        if slot / 64 >= self.slot_bits.len() {
            self.slot_bits.resize(slot / 64 + 1, 0);
        }
        self.slot_bits[slot / 64] |= 1 << (slot % 64);
        self.detected.push((hkey, entity));
    }

    fn remove_by_key(&mut self, hkey: HazKey) {
        self.detected.retain(|(k, _)| *k != hkey);
        // Rebuild the bits of the remaining keys, another key might share the word
        self.slot_bits.iter_mut().for_each(|w| *w = 0);
        for (k, _) in &self.detected {
            let slot = Self::slot(*k);
            self.slot_bits[slot / 64] |= 1 << (slot % 64);
        }
    }

    fn len(&self) -> usize {
        self.detected.len()
    }

    fn iter(&self) -> impl Iterator<Item = (HazKey, &BasicHazardEntity)> {
        self.detected.iter().map(|(k, e)| (*k, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::SlotMap;

    #[test]
    fn behaves_like_a_set() {
        let mut keys: SlotMap<HazKey, ()> = SlotMap::with_key();
        let all = (0..200).map(|_| keys.insert(())).collect::<Vec<_>>();
        let entity = |i: usize| BasicHazardEntity::Hole { idx: i };

        let mut collector = SampleHazardCollector::new();
        for round in 0..3 {
            assert_eq!(collector.len(), 0);
            assert!(all.iter().all(|k| !collector.contains_key(*k)));
            for (i, k) in all.iter().enumerate().filter(|(i, _)| i % (round + 2) == 0) {
                collector.insert(*k, entity(i));
                collector.insert(*k, entity(i));
            }
            for (i, k) in all.iter().enumerate() {
                assert_eq!(collector.contains_key(*k), i % (round + 2) == 0);
            }
            assert_eq!(collector.len(), all.len().div_ceil(round + 2));
            collector.remove_by_key(all[0]);
            assert!(!collector.contains_key(all[0]));
            assert_eq!(collector.contains_key(all[round + 2]), true);
            collector.clear();
        }

        // A key that reuses the slot of a collected key is not reported as collected
        collector.insert(all[5], entity(5));
        keys.remove(all[5]);
        let reused = keys.insert(());
        assert_eq!(SampleHazardCollector::slot(reused), SampleHazardCollector::slot(all[5]));
        assert!(!collector.contains_key(reused));
    }
}
