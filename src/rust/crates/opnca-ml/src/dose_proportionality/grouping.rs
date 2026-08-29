//! Shared dose-level grouping used by both curvature analysis
//! ([`super::curvature::evaluate_dose_curvature`]) and the power-model lack-of-fit test
//! ([`super::lack_of_fit::test_power_model_lack_of_fit`]) — both need the same
//! replicate-structure-by-dose grouping and previously implemented it independently.

use super::power_model::DoseObservation;

/// Groups already-filtered observations by exact dose level, returned in ascending
/// dose order. Grouping by IEEE-754 bit pattern gives stable, exact equality (no
/// floating-point tolerance issues) and preserves ascending order for the finite,
/// strictly positive doses callers are expected to have already filtered to.
pub(crate) fn group_observations_by_dose<'a>(
    observations: &[&'a DoseObservation],
) -> Vec<(f64, Vec<&'a DoseObservation>)> {
    let mut dose_map: std::collections::BTreeMap<u64, (f64, Vec<&'a DoseObservation>)> =
        std::collections::BTreeMap::new();
    for &o in observations {
        dose_map
            .entry(o.dose.to_bits())
            .or_insert_with(|| (o.dose, Vec::new()))
            .1
            .push(o);
    }
    dose_map.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_by_exact_dose_in_ascending_order() {
        let obs = [
            DoseObservation {
                subject_id: 0,
                dose: 50.0,
                metric_value: 1.0,
            },
            DoseObservation {
                subject_id: 1,
                dose: 10.0,
                metric_value: 2.0,
            },
            DoseObservation {
                subject_id: 2,
                dose: 10.0,
                metric_value: 3.0,
            },
        ];
        let refs: Vec<&DoseObservation> = obs.iter().collect();
        let grouped = group_observations_by_dose(&refs);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].0, 10.0);
        assert_eq!(grouped[0].1.len(), 2);
        assert_eq!(grouped[1].0, 50.0);
        assert_eq!(grouped[1].1.len(), 1);
    }
}
