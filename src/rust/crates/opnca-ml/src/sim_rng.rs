//! Deterministic linear-congruential PRNG shared by every `opnca-ml` fixed-seed
//! calibration/simulation assessment (morphometry, and the C-QTc / dose-proportionality /
//! metabolite-unbound calibration modules built on the same precedent). Moved here
//! verbatim from `morphometry::calibration` so every calibration module draws from the
//! identical generator rather than maintaining its own copy.

#[derive(Clone)]
pub(crate) struct Lcg {
    state: u64,
    spare_normal: Option<f64>,
}

impl Lcg {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    pub(crate) fn uniform_open(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mantissa = self.state >> 11;
        ((mantissa as f64) + 0.5) / ((1_u64 << 53) as f64)
    }

    pub(crate) fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let radius = (-2.0 * self.uniform_open().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_fixed_seed() {
        let mut a = Lcg::new(42);
        let mut b = Lcg::new(42);
        for _ in 0..50 {
            assert_eq!(a.uniform_open(), b.uniform_open());
            assert_eq!(a.normal(), b.normal());
        }
    }
}
