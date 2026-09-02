//! Information geometry, Fisher Information Matrix (FIM), and natural-gradient
//! flows on compositional pharmacokinetic manifolds.

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::fmt;

use crate::MlError;

/// Route declared by the administered dose record.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum AdministrationRoute {
    IvBolus,
    Oral,
    Infusion,
}

impl fmt::Display for AdministrationRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IvBolus => write!(f, "IV Bolus"),
            Self::Oral => write!(f, "Oral"),
            Self::Infusion => write!(f, "IV Infusion"),
        }
    }
}

/// Route metadata supplied with a profile. Infusion duration is fixed design
/// metadata, never an estimated structural parameter.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Administration {
    pub route: AdministrationRoute,
    pub infusion_duration: Option<f64>,
}

impl Administration {
    pub const fn iv_bolus() -> Self {
        Self {
            route: AdministrationRoute::IvBolus,
            infusion_duration: None,
        }
    }

    pub const fn oral() -> Self {
        Self {
            route: AdministrationRoute::Oral,
            infusion_duration: None,
        }
    }

    pub fn infusion(duration: f64) -> Result<Self, MlError> {
        if !duration.is_finite() || duration <= 0.0 {
            return Err(MlError::InvalidRequest(
                "infusion duration must be positive and finite".into(),
            ));
        }
        Ok(Self {
            route: AdministrationRoute::Infusion,
            infusion_duration: Some(duration),
        })
    }

    pub fn validate(self) -> Result<Self, MlError> {
        match (self.route, self.infusion_duration) {
            (AdministrationRoute::Infusion, Some(duration))
                if duration.is_finite() && duration > 0.0 =>
            {
                Ok(self)
            }
            (AdministrationRoute::Infusion, _) => Err(MlError::InvalidRequest(
                "IV infusion profiles require a positive fixed infusion duration".into(),
            )),
            (_, None) => Ok(self),
            (_, Some(_)) => Err(MlError::InvalidRequest(
                "infusion duration is only valid for IV infusion profiles".into(),
            )),
        }
    }
}

/// Oral input mechanism. Transit stage count is a discrete structural choice.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum OralAbsorptionStructure {
    FirstOrder,
    LaggedFirstOrder,
    ParallelFirstOrder,
    Saturable,
    DoublePeak,
    ZeroOrder,
    MixedZeroFirstOrder,
    Transit {
        stages: u8,
    },
    /// Savic et al. single-dose analytical transit input with continuous NN
    /// and mean transit time (MTT), followed by first-order absorption.
    SavicGammaTransit,
}

impl fmt::Display for OralAbsorptionStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FirstOrder => write!(f, "first-order"),
            Self::LaggedFirstOrder => write!(f, "lagged first-order"),
            Self::ParallelFirstOrder => write!(f, "parallel first-order"),
            Self::Saturable => write!(f, "saturable absorption"),
            Self::DoublePeak => write!(f, "double-peak"),
            Self::ZeroOrder => write!(f, "zero-order"),
            Self::MixedZeroFirstOrder => write!(f, "mixed zero/first-order"),
            Self::Transit { stages } => write!(f, "{stages}-stage transit"),
            Self::SavicGammaTransit => write!(f, "Savic gamma transit"),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum DispositionStructure {
    OneCompartment,
    TwoCompartment,
    ThreeCompartment,
}

impl DispositionStructure {
    pub const fn compartments(self) -> usize {
        match self {
            Self::OneCompartment => 1,
            Self::TwoCompartment => 2,
            Self::ThreeCompartment => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum EliminationStructure {
    Linear,
    MichaelisMenten,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum EhrStructure {
    None,
    MassBalancedReservoir,
}

/// A structural candidate assembled from orthogonal PK mechanisms.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelStructure {
    pub route: AdministrationRoute,
    pub absorption: Option<OralAbsorptionStructure>,
    pub disposition: DispositionStructure,
    pub elimination: EliminationStructure,
    pub ehr: EhrStructure,
}

impl ModelStructure {
    pub fn validate(self) -> Result<Self, MlError> {
        match (self.route, self.absorption) {
            (AdministrationRoute::Oral, Some(OralAbsorptionStructure::Transit { stages }))
                if !(1..=4).contains(&stages) =>
            {
                Err(MlError::InvalidRequest(
                    "transit absorption requires 1 to 4 stages".into(),
                ))
            }
            (AdministrationRoute::Oral, Some(_)) => Ok(self),
            (AdministrationRoute::Oral, None) => Err(MlError::InvalidRequest(
                "oral structures require an absorption mechanism".into(),
            )),
            (_, None) => Ok(self),
            (_, Some(_)) => Err(MlError::InvalidRequest(
                "absorption mechanisms are only valid for oral structures".into(),
            )),
        }
    }

    pub fn parameter_names(self) -> Vec<String> {
        let apparent = self.route == AdministrationRoute::Oral;
        let mut names = match self.elimination {
            EliminationStructure::Linear => {
                vec![if apparent { "CL_F" } else { "CL" }.into()]
            }
            EliminationStructure::MichaelisMenten => {
                vec![if apparent { "VMAX_F" } else { "VMAX" }.into(), "KM".into()]
            }
        };
        names.push(if apparent { "V1_F" } else { "V1" }.into());
        if self.disposition.compartments() >= 2 {
            names.push(if apparent { "Q2_F" } else { "Q2" }.into());
            names.push(if apparent { "V2_F" } else { "V2" }.into());
        }
        if self.disposition.compartments() >= 3 {
            names.push(if apparent { "Q3_F" } else { "Q3" }.into());
            names.push(if apparent { "V3_F" } else { "V3" }.into());
        }
        if let Some(absorption) = self.absorption {
            match absorption {
                OralAbsorptionStructure::FirstOrder => names.push("KA".into()),
                OralAbsorptionStructure::LaggedFirstOrder => {
                    names.extend(["KA".into(), "TLAG".into()]);
                }
                OralAbsorptionStructure::ParallelFirstOrder => {
                    names.extend(["KA_FAST".into(), "KA_SLOW".into(), "F_FAST".into()]);
                }
                OralAbsorptionStructure::Saturable => {
                    names.extend(["VMAX_ABS".into(), "KM_ABS".into()]);
                }
                OralAbsorptionStructure::DoublePeak => names.extend([
                    "KA_FAST".into(),
                    "KA_SLOW".into(),
                    "F_FAST".into(),
                    "TLAG_SECOND".into(),
                ]),
                OralAbsorptionStructure::ZeroOrder => names.push("TK0".into()),
                OralAbsorptionStructure::MixedZeroFirstOrder => {
                    names.extend(["TK0".into(), "KA".into(), "F_ZERO".into()]);
                }
                OralAbsorptionStructure::Transit { .. } => names.push("KTR".into()),
                OralAbsorptionStructure::SavicGammaTransit => {
                    names.extend(["KA".into(), "NN".into(), "MTT".into()]);
                }
            }
        }
        if self.ehr == EhrStructure::MassBalancedReservoir {
            names.extend(["F_EHR".into(), "T_EHR".into(), "K_EHR".into()]);
        }
        names
    }
}

impl fmt::Display for ModelStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-Comp {}", self.disposition.compartments(), self.route)?;
        if let Some(absorption) = self.absorption {
            write!(f, " / {absorption}")?;
        }
        if self.elimination == EliminationStructure::MichaelisMenten {
            write!(f, " / MM elimination")?;
        }
        if self.ehr == EhrStructure::MassBalancedReservoir {
            write!(f, " / EHR")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterTransform {
    Log,
    Logit,
}

/// A fitted point on a compositional PK manifold.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PkManifoldModel {
    pub structure: ModelStructure,
    pub dose: f64,
    pub infusion_duration: Option<f64>,
    pub parameter_values: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct DecodedParameters {
    linear_clearance: Option<f64>,
    vmax: Option<f64>,
    km: Option<f64>,
    v1: f64,
    q2: f64,
    v2: f64,
    q3: f64,
    v3: f64,
    absorption: [f64; 4],
    ehr_fraction: f64,
    ehr_time: f64,
    ehr_rate: f64,
}

impl PkManifoldModel {
    pub fn new(
        structure: ModelStructure,
        dose: f64,
        infusion_duration: Option<f64>,
        parameter_values: Vec<f64>,
    ) -> Result<Self, MlError> {
        structure.validate()?;
        if !dose.is_finite() || dose <= 0.0 {
            return Err(MlError::InvalidRequest(
                "dose must be positive and finite".into(),
            ));
        }
        Administration {
            route: structure.route,
            infusion_duration,
        }
        .validate()?;
        let model = Self {
            structure,
            dose,
            infusion_duration,
            parameter_values,
        };
        model.validate_parameters()?;
        Ok(model)
    }

    pub fn parameter_dim(&self) -> usize {
        self.parameter_values.len()
    }

    pub fn parameters(&self) -> Vec<f64> {
        self.parameter_values.clone()
    }

    pub fn parameter_names(&self) -> Vec<String> {
        self.structure.parameter_names()
    }

    pub fn parameter_transforms(&self) -> Vec<ParameterTransform> {
        self.parameter_names()
            .iter()
            .map(|name| {
                if name.starts_with("F_") {
                    ParameterTransform::Logit
                } else {
                    ParameterTransform::Log
                }
            })
            .collect()
    }

    /// Maps the structural parameters to an unconstrained optimization space.
    /// Positive parameters use a log transform and fractions use a logit.
    pub fn unconstrained_parameters(&self) -> Vec<f64> {
        self.parameter_values
            .iter()
            .zip(self.parameter_transforms())
            .map(|(value, transform)| match transform {
                ParameterTransform::Log => value.ln(),
                ParameterTransform::Logit => (value / (1.0 - value)).ln(),
            })
            .collect()
    }

    /// Constructs the same structural model from unconstrained log/logit
    /// coordinates.
    pub fn with_unconstrained_parameters(&self, coordinates: &[f64]) -> Result<Self, MlError> {
        if coordinates.len() != self.parameter_dim() {
            return Err(MlError::InvalidRequest(
                "unconstrained parameter dimension mismatch".into(),
            ));
        }
        let values: Vec<_> = coordinates
            .iter()
            .zip(self.parameter_transforms())
            .map(|(coordinate, transform)| match transform {
                ParameterTransform::Log => coordinate.exp(),
                ParameterTransform::Logit => {
                    if *coordinate >= 0.0 {
                        1.0 / (1.0 + (-coordinate).exp())
                    } else {
                        let exponential = coordinate.exp();
                        exponential / (1.0 + exponential)
                    }
                }
            })
            .collect();
        self.with_parameters(&values)
    }

    /// Derivative of each structural parameter with respect to its
    /// unconstrained coordinate at this model point.
    pub fn coordinate_derivative_scales(&self) -> Vec<f64> {
        self.parameter_values
            .iter()
            .zip(self.parameter_transforms())
            .map(|(value, transform)| match transform {
                ParameterTransform::Log => *value,
                ParameterTransform::Logit => value * (1.0 - value),
            })
            .collect()
    }

    pub fn with_parameters(&self, parameters: &[f64]) -> Result<Self, MlError> {
        Self::new(
            self.structure,
            self.dose,
            self.infusion_duration,
            parameters.to_vec(),
        )
    }

    fn validate_parameters(&self) -> Result<(), MlError> {
        let names = self.parameter_names();
        if names.len() != self.parameter_values.len() {
            return Err(MlError::InvalidRequest(format!(
                "{} requires {} parameters, received {}",
                self.structure,
                names.len(),
                self.parameter_values.len()
            )));
        }
        for (name, value) in names.iter().zip(&self.parameter_values) {
            if !value.is_finite() || *value <= 0.0 {
                return Err(MlError::InvalidRequest(format!(
                    "parameter {name} must be positive and finite"
                )));
            }
            if name.starts_with("F_") && *value >= 1.0 {
                return Err(MlError::InvalidRequest(format!(
                    "fraction parameter {name} must be strictly below one"
                )));
            }
        }
        Ok(())
    }

    fn decoded(&self) -> DecodedParameters {
        let p = &self.parameter_values;
        let mut index = 0;
        let (linear_clearance, vmax, km) = match self.structure.elimination {
            EliminationStructure::Linear => {
                index += 1;
                (Some(p[0]), None, None)
            }
            EliminationStructure::MichaelisMenten => {
                index += 2;
                (None, Some(p[0]), Some(p[1]))
            }
        };
        let v1 = p[index];
        index += 1;
        let (q2, v2) = if self.structure.disposition.compartments() >= 2 {
            let values = (p[index], p[index + 1]);
            index += 2;
            values
        } else {
            (0.0, 1.0)
        };
        let (q3, v3) = if self.structure.disposition.compartments() >= 3 {
            let values = (p[index], p[index + 1]);
            index += 2;
            values
        } else {
            (0.0, 1.0)
        };
        let mut absorption = [0.0; 4];
        if let Some(kind) = self.structure.absorption {
            let count = match kind {
                OralAbsorptionStructure::FirstOrder
                | OralAbsorptionStructure::ZeroOrder
                | OralAbsorptionStructure::Transit { .. } => 1,
                OralAbsorptionStructure::LaggedFirstOrder | OralAbsorptionStructure::Saturable => 2,
                OralAbsorptionStructure::ParallelFirstOrder
                | OralAbsorptionStructure::MixedZeroFirstOrder => 3,
                OralAbsorptionStructure::SavicGammaTransit => 3,
                OralAbsorptionStructure::DoublePeak => 4,
            };
            absorption[..count].copy_from_slice(&p[index..index + count]);
            index += count;
        }
        let (ehr_fraction, ehr_time, ehr_rate) =
            if self.structure.ehr == EhrStructure::MassBalancedReservoir {
                (p[index], p[index + 1], p[index + 2])
            } else {
                (0.0, f64::INFINITY, 0.0)
            };
        DecodedParameters {
            linear_clearance,
            vmax,
            km,
            v1,
            q2,
            v2,
            q3,
            v3,
            absorption,
            ehr_fraction,
            ehr_time,
            ehr_rate,
        }
    }

    fn initial_state(&self, decoded: DecodedParameters) -> [f64; 11] {
        let mut state = [0.0; 11];
        match self.structure.route {
            AdministrationRoute::IvBolus => state[6] = self.dose,
            AdministrationRoute::Infusion => {}
            AdministrationRoute::Oral => {
                match self.structure.absorption.expect("validated oral structure") {
                    OralAbsorptionStructure::ParallelFirstOrder
                    | OralAbsorptionStructure::DoublePeak
                    | OralAbsorptionStructure::MixedZeroFirstOrder => {
                        state[0] = self.dose * decoded.absorption[2];
                        state[1] = self.dose * (1.0 - decoded.absorption[2]);
                    }
                    OralAbsorptionStructure::Transit { .. } => state[2] = self.dose,
                    OralAbsorptionStructure::SavicGammaTransit => state[1] = self.dose,
                    _ => state[0] = self.dose,
                }
            }
        }
        state
    }

    fn derivative(&self, state: [f64; 11], time: f64, p: DecodedParameters) -> [f64; 11] {
        let mut d = [0.0; 11];
        let mut input = 0.0;
        if self.structure.route == AdministrationRoute::Infusion
            && time < self.infusion_duration.expect("validated infusion")
        {
            input += self.dose / self.infusion_duration.expect("validated infusion");
        }
        if let Some(absorption) = self.structure.absorption {
            match absorption {
                OralAbsorptionStructure::FirstOrder => {
                    let flux = p.absorption[0] * state[0];
                    d[0] -= flux;
                    input += flux;
                }
                OralAbsorptionStructure::LaggedFirstOrder => {
                    if time >= p.absorption[1] {
                        let flux = p.absorption[0] * state[0];
                        d[0] -= flux;
                        input += flux;
                    }
                }
                OralAbsorptionStructure::ParallelFirstOrder => {
                    let fast = p.absorption[0] * state[0];
                    let slow = p.absorption[1] * state[1];
                    d[0] -= fast;
                    d[1] -= slow;
                    input += fast + slow;
                }
                OralAbsorptionStructure::Saturable => {
                    let flux = p.absorption[0] * state[0] / (p.absorption[1] + state[0]).max(1e-12);
                    d[0] -= flux;
                    input += flux;
                }
                OralAbsorptionStructure::DoublePeak => {
                    let fast = p.absorption[0] * state[0];
                    d[0] -= fast;
                    input += fast;
                    if time >= p.absorption[3] {
                        let slow = p.absorption[1] * state[1];
                        d[1] -= slow;
                        input += slow;
                    }
                }
                OralAbsorptionStructure::ZeroOrder => {
                    if time < p.absorption[0] && state[0] > 0.0 {
                        let flux = self.dose / p.absorption[0];
                        d[0] -= flux;
                        input += flux;
                    }
                }
                OralAbsorptionStructure::MixedZeroFirstOrder => {
                    if time < p.absorption[0] && state[0] > 0.0 {
                        let flux = self.dose * p.absorption[2] / p.absorption[0];
                        d[0] -= flux;
                        input += flux;
                    }
                    let slow = p.absorption[1] * state[1];
                    d[1] -= slow;
                    input += slow;
                }
                OralAbsorptionStructure::Transit { stages } => {
                    let mut previous = 0.0;
                    for stage in 0..stages as usize {
                        let flux = p.absorption[0] * state[2 + stage];
                        d[2 + stage] += previous - flux;
                        previous = flux;
                    }
                    input += previous;
                }
                OralAbsorptionStructure::SavicGammaTransit => {
                    let appearance =
                        savic_gamma_input_rate(self.dose, time, p.absorption[1], p.absorption[2]);
                    let absorbed = p.absorption[0] * state[0];
                    d[0] += appearance - absorbed;
                    // Track analytically not-yet-arrived dose so the generic
                    // amount-state evaluator remains mass balanced.
                    d[1] -= appearance;
                    input += absorbed;
                }
            }
        }
        let central_concentration = state[6] / p.v1;
        let elimination = if let Some(clearance) = p.linear_clearance {
            clearance * central_concentration
        } else {
            p.vmax.expect("decoded MM") * central_concentration
                / (p.km.expect("decoded MM") + central_concentration).max(1e-12)
        };
        let peripheral_flux = if self.structure.disposition.compartments() >= 2 {
            p.q2 * (central_concentration - state[7] / p.v2)
        } else {
            0.0
        };
        let deep_flux = if self.structure.disposition.compartments() >= 3 {
            p.q3 * (central_concentration - state[8] / p.v3)
        } else {
            0.0
        };
        let ehr_release = if time >= p.ehr_time {
            p.ehr_rate * state[9]
        } else {
            0.0
        };
        let recycled = p.ehr_fraction * elimination;
        let irreversible = elimination - recycled;
        d[6] += input + ehr_release - elimination - peripheral_flux - deep_flux;
        d[7] += peripheral_flux;
        d[8] += deep_flux;
        d[9] += recycled - ehr_release;
        d[10] += irreversible;
        d
    }

    fn event_times(&self, p: DecodedParameters, max_time: f64) -> Vec<f64> {
        let mut events = Vec::new();
        if let Some(duration) = self.infusion_duration {
            events.push(duration);
        }
        if let Some(absorption) = self.structure.absorption {
            match absorption {
                OralAbsorptionStructure::LaggedFirstOrder => events.push(p.absorption[1]),
                OralAbsorptionStructure::DoublePeak => events.push(p.absorption[3]),
                OralAbsorptionStructure::ZeroOrder
                | OralAbsorptionStructure::MixedZeroFirstOrder => events.push(p.absorption[0]),
                _ => {}
            }
        }
        if self.structure.ehr == EhrStructure::MassBalancedReservoir {
            events.push(p.ehr_time);
        }
        events.retain(|event| event.is_finite() && *event > 0.0 && *event < max_time);
        events.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        events.dedup_by(|left, right| (*left - *right).abs() < 1e-12);
        events
    }

    fn rk4_step(&self, state: [f64; 11], time: f64, width: f64, p: DecodedParameters) -> [f64; 11] {
        let k1 = self.derivative(state, time, p);
        let k2 = self.derivative(add_scaled(state, k1, width * 0.5), time + width * 0.5, p);
        let k3 = self.derivative(add_scaled(state, k2, width * 0.5), time + width * 0.5, p);
        // Evaluate the closing RK stage on the left side of a declared event.
        // The following step starts on the right side. This prevents a half-step
        // loss/gain at infusion stops, lag times, zero-order stops, and EHR release.
        let closing_time = (time + width - 1e-12 * (1.0 + time.abs() + width)).max(time);
        let k4 = self.derivative(add_scaled(state, k3, width), closing_time, p);
        let mut out = state;
        for index in 0..out.len() {
            out[index] += width * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]) / 6.0;
            if out[index] < 0.0 && out[index] > -1e-8 * self.dose {
                out[index] = 0.0;
            }
        }
        out
    }

    fn evaluate_states(&self, times: &[f64]) -> Result<Vec<[f64; 11]>, MlError> {
        if times.is_empty() {
            return Ok(Vec::new());
        }
        if times.iter().any(|time| !time.is_finite() || *time < 0.0)
            || times.windows(2).any(|window| window[1] < window[0])
        {
            return Err(MlError::InvalidRequest(
                "sampling times must be finite, nonnegative, and sorted".into(),
            ));
        }
        let p = self.decoded();
        let mut state = self.initial_state(p);
        let max_time = *times.last().expect("nonempty times");
        let events = self.event_times(p, max_time);
        let max_step = (max_time / 1024.0).clamp(0.0025, 0.125);
        let mut now = 0.0;
        let mut states = Vec::with_capacity(times.len());
        for &target in times {
            while now + 1e-12 < target {
                let next_event = events
                    .iter()
                    .copied()
                    .find(|event| *event > now + 1e-12)
                    .unwrap_or(target);
                let next = (now + max_step).min(target).min(next_event);
                let width = next - now;
                if width <= 1e-14 {
                    now = next;
                    continue;
                }
                state = self.rk4_step(state, now, width, p);
                if state
                    .iter()
                    .any(|value| !value.is_finite() || *value < -1e-6 * self.dose)
                {
                    return Err(MlError::Reconstruction(
                        "PK ODE integration became non-finite or materially negative".into(),
                    ));
                }
                now = next;
            }
            states.push(state);
        }
        Ok(states)
    }

    pub fn evaluate_concentrations(&self, times: &[f64]) -> Result<Vec<f64>, MlError> {
        let v1 = self.decoded().v1;
        Ok(self
            .evaluate_states(times)?
            .iter()
            .map(|state| state[6] / v1)
            .collect())
    }

    pub fn evaluate_concentrations_and_jacobians(
        &self,
        times: &[f64],
    ) -> Result<(Vec<f64>, Array2<f64>), MlError> {
        let concentrations = self.evaluate_concentrations(times)?;
        let transforms = self.parameter_transforms();
        let mut jacobian = Array2::zeros((times.len(), self.parameter_dim()));
        for parameter in 0..self.parameter_dim() {
            let value = self.parameter_values[parameter];
            let mut width = (value.abs() * 1e-5).max(1e-6);
            if transforms[parameter] == ParameterTransform::Logit {
                width = width.min((1.0 - value) * 0.25).min(value * 0.25).max(1e-7);
            }
            let mut upper = self.parameter_values.clone();
            let mut lower = self.parameter_values.clone();
            upper[parameter] += width;
            lower[parameter] -= width;
            if lower[parameter] <= 0.0 {
                lower[parameter] = value * 0.5;
            }
            if transforms[parameter] == ParameterTransform::Logit {
                upper[parameter] = upper[parameter].min(1.0 - 1e-8);
            }
            let upper_model = self.with_parameters(&upper)?;
            let lower_model = self.with_parameters(&lower)?;
            let upper_concentrations = upper_model.evaluate_concentrations(times)?;
            let lower_concentrations = lower_model.evaluate_concentrations(times)?;
            let denominator = upper[parameter] - lower[parameter];
            for row in 0..times.len() {
                jacobian[[row, parameter]] =
                    (upper_concentrations[row] - lower_concentrations[row]) / denominator;
            }
        }
        Ok((concentrations, jacobian))
    }

    #[cfg(test)]
    fn total_mass_at(&self, time: f64) -> f64 {
        self.evaluate_states(&[time]).expect("state evaluation")[0]
            .iter()
            .sum()
    }
}

fn add_scaled(mut state: [f64; 11], derivative: [f64; 11], scale: f64) -> [f64; 11] {
    for index in 0..state.len() {
        state[index] += derivative[index] * scale;
    }
    state
}

/// Savic et al. (2007) single-dose gamma transit appearance rate.
///
/// `NN` is continuous and `KTR = (NN + 1) / MTT`. Evaluation on the log
/// scale avoids overflow for large NN and makes the gamma-function extension
/// of `NN!` explicit.
fn savic_gamma_input_rate(dose: f64, time: f64, nn: f64, mtt: f64) -> f64 {
    if time <= 0.0 {
        return 0.0;
    }
    let ktr = (nn + 1.0) / mtt;
    let scaled_time = ktr * time;
    let log_rate = dose.ln() + ktr.ln() + nn * scaled_time.ln() - scaled_time - ln_gamma(nn + 1.0);
    log_rate.exp()
}

fn ln_gamma(value: f64) -> f64 {
    // Lanczos approximation, g=7, coefficients from the standard 9-term
    // double-precision form. All model calls have value = NN + 1 > 1.
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let shifted = value - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (shifted + index as f64);
    }
    let t = shifted + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (shifted + 0.5) * t.ln() - t + series.ln()
}

/// Residual error structure for the observation model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "error_type", rename_all = "snake_case")]
pub enum ResidualErrorStructure {
    /// Gaussian residuals on log concentration. Positive observations use the
    /// lognormal density. Observations at or below `lloq` use its left-censored
    /// likelihood; when `lloq` is absent, a profile containing nonpositive
    /// observations resolves it to half the smallest positive observation.
    LogNormal {
        sigma_log: f64,
        lloq: Option<f64>,
    },
    Additive {
        sigma_add: f64,
    },
    Proportional {
        sigma_prop: f64,
    },
    Combined {
        sigma_add: f64,
        sigma_prop: f64,
    },
}

impl ResidualErrorStructure {
    pub fn validate(&self) -> Result<(), MlError> {
        let valid = match self {
            Self::LogNormal { sigma_log, lloq } => {
                sigma_log.is_finite()
                    && *sigma_log > 0.0
                    && lloq.is_none_or(|value| value.is_finite() && value > 0.0)
            }
            Self::Additive { sigma_add } => sigma_add.is_finite() && *sigma_add > 0.0,
            Self::Proportional { sigma_prop } => sigma_prop.is_finite() && *sigma_prop > 0.0,
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => {
                sigma_add.is_finite()
                    && *sigma_add >= 0.0
                    && sigma_prop.is_finite()
                    && *sigma_prop >= 0.0
                    && (*sigma_add > 0.0 || *sigma_prop > 0.0)
            }
        };
        if valid {
            Ok(())
        } else {
            Err(MlError::InvalidRequest(
                "residual-error scales and any LLOQ must be positive and finite".into(),
            ))
        }
    }

    pub fn variance(&self, predicted: f64) -> f64 {
        match self {
            Self::LogNormal { sigma_log, .. } => {
                (sigma_log * predicted.max(1e-12)).powi(2).max(1e-24)
            }
            Self::Additive { sigma_add } => sigma_add * sigma_add,
            Self::Proportional { sigma_prop } => (sigma_prop * predicted).powi(2).max(1e-12),
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => sigma_add * sigma_add + (sigma_prop * predicted).powi(2),
        }
    }

    /// Expected Fisher weight for a concentration sensitivity `d mu / d theta`.
    /// This includes the variance-derivative term for heteroscedastic normal
    /// models and reduces to the log-concentration metric for lognormal data.
    pub fn fisher_weight(&self, predicted: f64) -> f64 {
        let variance = self.variance(predicted).max(1e-24);
        let variance_derivative = match self {
            Self::LogNormal { .. } => return 1.0 / variance,
            Self::Additive { .. } => 0.0,
            Self::Proportional { sigma_prop } => 2.0 * sigma_prop * sigma_prop * predicted,
            Self::Combined { sigma_prop, .. } => 2.0 * sigma_prop * sigma_prop * predicted,
        };
        1.0 / variance + 0.5 * (variance_derivative / variance).powi(2)
    }
}

pub fn evaluate_fisher_information_matrix(
    model: &PkManifoldModel,
    times: &[f64],
    error_structure: &ResidualErrorStructure,
) -> Result<Array2<f64>, MlError> {
    let p_dim = model.parameter_dim();
    let (concentrations, jacobian) = model.evaluate_concentrations_and_jacobians(times)?;
    let mut fim = Array2::<f64>::zeros((p_dim, p_dim));
    for (row, concentration) in concentrations.iter().enumerate() {
        let information_weight = error_structure.fisher_weight(*concentration);
        for left in 0..p_dim {
            for right in 0..p_dim {
                fim[[left, right]] +=
                    information_weight * jacobian[[row, left]] * jacobian[[row, right]];
            }
        }
    }
    Ok(fim)
}

/// Inverts a small symmetric metric by pivoted Gauss-Jordan elimination with a
/// scale-relative Tikhonov ridge.
pub fn invert_symmetric_metric(matrix: &Array2<f64>) -> Result<Array2<f64>, MlError> {
    let (n, m) = matrix.dim();
    if n != m {
        return Err(MlError::InvalidRequest("matrix must be square".into()));
    }
    let mut a = matrix.clone();
    let max_diag = (0..n).map(|i| a[[i, i]].abs()).fold(0.0, f64::max);
    let ridge = 1e-14 * max_diag.max(1e-20);
    for i in 0..n {
        a[[i, i]] += ridge;
    }
    let mut inverse = Array2::<f64>::eye(n);
    for column in 0..n {
        let mut pivot_row = column;
        let mut max_value = a[[column, column]].abs();
        for row in column + 1..n {
            if a[[row, column]].abs() > max_value {
                max_value = a[[row, column]].abs();
                pivot_row = row;
            }
        }
        if max_value < 1e-15 * max_diag.max(1e-20) || !max_value.is_finite() {
            return Err(MlError::InvalidRequest(
                "metric tensor is singular or rank-deficient".into(),
            ));
        }
        if pivot_row != column {
            for index in 0..n {
                a.swap([column, index], [pivot_row, index]);
                inverse.swap([column, index], [pivot_row, index]);
            }
        }
        let pivot = a[[column, column]];
        for index in 0..n {
            a[[column, index]] /= pivot;
            inverse[[column, index]] /= pivot;
        }
        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = a[[row, column]];
            for index in 0..n {
                a[[row, index]] -= factor * a[[column, index]];
                inverse[[row, index]] -= factor * inverse[[column, index]];
            }
        }
    }
    Ok(inverse)
}

pub fn compute_natural_gradient(
    fim_metric: &Array2<f64>,
    euclidean_gradient: &[f64],
) -> Result<Vec<f64>, MlError> {
    let dimension = euclidean_gradient.len();
    if fim_metric.dim() != (dimension, dimension) {
        return Err(MlError::InvalidRequest("dimension mismatch".into()));
    }
    let inverse = invert_symmetric_metric(fim_metric)?;
    Ok((0..dimension)
        .map(|row| {
            (0..dimension)
                .map(|column| inverse[[row, column]] * euclidean_gradient[column])
                .sum()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn structure(
        route: AdministrationRoute,
        disposition: DispositionStructure,
        ehr: EhrStructure,
    ) -> ModelStructure {
        ModelStructure {
            route,
            absorption: (route == AdministrationRoute::Oral)
                .then_some(OralAbsorptionStructure::FirstOrder),
            disposition,
            elimination: EliminationStructure::Linear,
            ehr,
        }
    }

    #[test]
    fn simple_iv_matches_closed_form() {
        let model = PkManifoldModel::new(
            structure(
                AdministrationRoute::IvBolus,
                DispositionStructure::OneCompartment,
                EhrStructure::None,
            ),
            100.0,
            None,
            vec![5.0, 20.0],
        )
        .unwrap();
        let times = [0.0, 1.0, 4.0, 12.0];
        let concentrations = model.evaluate_concentrations(&times).unwrap();
        for (time, actual) in times.iter().zip(concentrations) {
            let expected = 5.0 * (-0.25 * time).exp();
            assert!(
                (actual - expected).abs() < 2e-6,
                "time={time}, actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn ehr_is_mass_balanced_for_every_route() {
        for administration in [
            Administration::iv_bolus(),
            Administration::oral(),
            Administration::infusion(2.0).unwrap(),
        ] {
            let mut candidate = structure(
                administration.route,
                DispositionStructure::TwoCompartment,
                EhrStructure::MassBalancedReservoir,
            );
            candidate.absorption = (administration.route == AdministrationRoute::Oral)
                .then_some(OralAbsorptionStructure::LaggedFirstOrder);
            let mut parameters = vec![4.0, 18.0, 2.0, 25.0];
            if administration.route == AdministrationRoute::Oral {
                parameters.extend([1.2, 0.5]);
            }
            parameters.extend([0.3, 4.0, 1.1]);
            let model = PkManifoldModel::new(
                candidate,
                100.0,
                administration.infusion_duration,
                parameters,
            )
            .unwrap();
            assert!((model.total_mass_at(36.0) - 100.0).abs() < 2e-3);
        }
    }

    #[test]
    fn numerical_jacobian_is_finite() {
        let model = PkManifoldModel::new(
            structure(
                AdministrationRoute::Oral,
                DispositionStructure::OneCompartment,
                EhrStructure::None,
            ),
            100.0,
            None,
            vec![5.0, 20.0, 1.2],
        )
        .unwrap();
        let (_, jacobian) = model
            .evaluate_concentrations_and_jacobians(&[0.5, 1.0, 2.0, 8.0])
            .unwrap();
        assert!(jacobian.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn savic_gamma_input_integrates_to_the_administered_dose() {
        let dose = 100.0;
        let nn = 3.4;
        let mtt = 2.2;
        let width = 0.001;
        let mut integral = 0.0;
        let mut previous = savic_gamma_input_rate(dose, 0.0, nn, mtt);
        for index in 1..=30_000 {
            let time = index as f64 * width;
            let current = savic_gamma_input_rate(dose, time, nn, mtt);
            integral += 0.5 * width * (previous + current);
            previous = current;
        }
        assert!((integral - dose).abs() < 1e-6);
    }

    #[test]
    fn savic_gamma_model_is_mass_balanced() {
        let candidate = ModelStructure {
            route: AdministrationRoute::Oral,
            absorption: Some(OralAbsorptionStructure::SavicGammaTransit),
            disposition: DispositionStructure::TwoCompartment,
            elimination: EliminationStructure::Linear,
            ehr: EhrStructure::MassBalancedReservoir,
        };
        let model = PkManifoldModel::new(
            candidate,
            100.0,
            None,
            vec![4.0, 18.0, 2.0, 25.0, 1.2, 3.4, 2.2, 0.3, 5.0, 1.0],
        )
        .unwrap();
        assert!((model.total_mass_at(36.0) - 100.0).abs() < 2e-3);
    }

    #[test]
    fn log_and_logit_coordinates_round_trip() {
        let model = PkManifoldModel::new(
            structure(
                AdministrationRoute::Oral,
                DispositionStructure::OneCompartment,
                EhrStructure::MassBalancedReservoir,
            ),
            100.0,
            None,
            vec![3.5, 20.0, 1.2, 0.35, 6.0, 0.8],
        )
        .unwrap();
        let coordinates = model.unconstrained_parameters();
        let reconstructed = model.with_unconstrained_parameters(&coordinates).unwrap();
        for (actual, expected) in reconstructed
            .parameter_values
            .iter()
            .zip(&model.parameter_values)
        {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!(reconstructed.parameter_values[3] > 0.0);
        assert!(reconstructed.parameter_values[3] < 1.0);
    }
}
