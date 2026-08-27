//! PK-informed differentiable ODE decoder for model-assisted reconstruction research.
//!
//! The solver advances every profile in a batch together and loops only over the
//! declared time axis and fixed RK4 substeps. Route semantics are structural: bolus
//! dose is an initial central-state jump, infusion is a bounded forcing term, and
//! extravascular dose enters depot/transit states.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use serde::{Deserialize, Serialize};

use crate::MlError;

pub const PK_STATE_COUNT: usize = 7;
pub const PK_PARAMETER_COUNT: usize = 14;
const LAG_TRANSITION_HOURS: f64 = 0.05;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PkOdeSolverConfig {
    /// Fixed whole-batch RK4 subdivisions within every requested output interval.
    pub substeps_per_interval: usize,
}

impl Default for PkOdeSolverConfig {
    fn default() -> Self {
        Self {
            substeps_per_interval: 8,
        }
    }
}

impl PkOdeSolverConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.substeps_per_interval == 0 {
            return Err(MlError::InvalidRequest(
                "PK ODE solver requires at least one RK4 substep per output interval".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PkParameterHeadConfig {
    pub input_features: usize,
    pub hidden_size: usize,
    pub maximum_lag_time: f32,
}

impl Default for PkParameterHeadConfig {
    fn default() -> Self {
        Self {
            input_features: 64,
            hidden_size: 64,
            maximum_lag_time: 12.0,
        }
    }
}

impl PkParameterHeadConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.input_features == 0
            || self.hidden_size == 0
            || !self.maximum_lag_time.is_finite()
            || self.maximum_lag_time <= 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid PK parameter-head dimensions or lag bound".into(),
            ));
        }
        Ok(())
    }
}

/// Neural map from a future masked-profile encoder embedding to valid PK parameters.
/// Positive quantities use softplus, bioavailability/lag use sigmoid bounds, and oral
/// input fractions use a simplex softmax.
#[derive(Module, Debug)]
pub struct PkParameterHead<B: Backend> {
    hidden: Linear<B>,
    output: Linear<B>,
    maximum_lag_time: f32,
}

impl<B: Backend> PkParameterHead<B> {
    pub fn new(config: &PkParameterHeadConfig, device: &B::Device) -> Result<Self, MlError> {
        config.validate()?;
        Ok(Self {
            hidden: LinearConfig::new(config.input_features, config.hidden_size).init(device),
            output: LinearConfig::new(config.hidden_size, PK_PARAMETER_COUNT).init(device),
            maximum_lag_time: config.maximum_lag_time,
        })
    }

    pub fn forward(&self, embedding: Tensor<B, 2>) -> PkOdeParameters<B> {
        PkOdeParameters::from_raw(self.forward_raw(embedding), self.maximum_lag_time)
    }

    /// Unconstrained population coordinates, retained for a weak population-prior
    /// training penalty and parameter diagnostics.
    pub fn forward_raw(&self, embedding: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = burn::tensor::activation::gelu(self.hidden.forward(embedding));
        self.output.forward(hidden)
    }
}

#[derive(Debug, Clone)]
pub struct PkOdeParameters<B: Backend> {
    pub clearance: Tensor<B, 2>,
    pub central_volume: Tensor<B, 2>,
    pub peripheral_clearance: Tensor<B, 2>,
    pub peripheral_volume: Tensor<B, 2>,
    pub deep_clearance: Tensor<B, 2>,
    pub deep_volume: Tensor<B, 2>,
    pub absorption_fast: Tensor<B, 2>,
    pub absorption_slow: Tensor<B, 2>,
    pub transit_rate: Tensor<B, 2>,
    pub lag_time: Tensor<B, 2>,
    /// `[batch, 3]`: fast depot, slow depot, and two-stage transit chain.
    pub absorption_fractions: Tensor<B, 2>,
    pub bioavailability: Tensor<B, 2>,
}

impl<B: Backend> PkOdeParameters<B> {
    pub fn from_raw(raw: Tensor<B, 2>, maximum_lag_time: f32) -> Self {
        // Raw zero is the center of the weak population prior, so it must map to a
        // numerically and pharmacologically representative scale. Otherwise the
        // prior and random initialization pull volumes toward softplus(0) ~= 0.69 L
        // even though the ordinary synthetic support is roughly 4--30 L.
        let positive = |index, typical: f64| {
            burn::tensor::activation::softplus(raw.clone().slice_dim(1, index..index + 1), 1.0)
                * (typical / std::f64::consts::LN_2)
                + typical * 1e-4
        };
        Self {
            clearance: positive(0, 1.0),
            central_volume: positive(1, 10.0),
            peripheral_clearance: positive(2, 1.0),
            peripheral_volume: positive(3, 15.0),
            deep_clearance: positive(4, 0.3),
            deep_volume: positive(5, 30.0),
            absorption_fast: positive(6, 1.0),
            absorption_slow: positive(7, 0.2),
            transit_rate: positive(8, 0.8),
            lag_time: burn::tensor::activation::sigmoid(raw.clone().slice_dim(1, 9..10) - 2.5)
                * maximum_lag_time,
            absorption_fractions: burn::tensor::activation::softmax(
                raw.clone().slice_dim(1, 10..13),
                1,
            ),
            bioavailability: burn::tensor::activation::sigmoid(raw.slice_dim(1, 13..14) + 2.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PkRouteBatch<B: Backend> {
    pub dose: Tensor<B, 2>,
    pub intravenous_bolus: Tensor<B, 2>,
    pub intravenous_infusion: Tensor<B, 2>,
    pub extravascular: Tensor<B, 2>,
    pub infusion_duration: Tensor<B, 2>,
}

#[derive(Debug, Clone)]
pub struct PkOdeOutput<B: Backend> {
    pub concentration: Tensor<B, 2>,
    /// Amount states `[batch, output_time, state]` in the order fast depot, slow
    /// depot, transit 1, transit 2, central, peripheral, deep.
    pub states: Tensor<B, 3>,
}

#[derive(Debug, Clone)]
pub struct StructuredPkOde {
    config: PkOdeSolverConfig,
}

impl StructuredPkOde {
    pub fn new(config: PkOdeSolverConfig) -> Result<Self, MlError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Integrate at profile-specific actual times (`[batch, output_time]`). Every RK4
    /// operation spans the complete batch; no profile is dispatched independently.
    pub fn solve<B: Backend>(
        &self,
        actual_time: Tensor<B, 2>,
        route: PkRouteBatch<B>,
        parameters: PkOdeParameters<B>,
    ) -> Result<PkOdeOutput<B>, MlError> {
        let [batch, output_times] = actual_time.dims();
        if output_times == 0 {
            return Err(MlError::InvalidRequest(
                "PK ODE output grid must contain at least one time".into(),
            ));
        }
        for (name, dims) in [
            ("dose", route.dose.dims()),
            ("intravenous_bolus", route.intravenous_bolus.dims()),
            ("intravenous_infusion", route.intravenous_infusion.dims()),
            ("extravascular", route.extravascular.dims()),
            ("infusion_duration", route.infusion_duration.dims()),
        ] {
            if dims != [batch, 1] {
                return Err(MlError::InvalidRequest(format!(
                    "PK ODE {name} must have shape [{batch}, 1], got {dims:?}"
                )));
            }
        }
        for (name, dims) in [
            ("clearance", parameters.clearance.dims()),
            ("central_volume", parameters.central_volume.dims()),
            (
                "peripheral_clearance",
                parameters.peripheral_clearance.dims(),
            ),
            ("peripheral_volume", parameters.peripheral_volume.dims()),
            ("deep_clearance", parameters.deep_clearance.dims()),
            ("deep_volume", parameters.deep_volume.dims()),
            ("absorption_fast", parameters.absorption_fast.dims()),
            ("absorption_slow", parameters.absorption_slow.dims()),
            ("transit_rate", parameters.transit_rate.dims()),
            ("lag_time", parameters.lag_time.dims()),
            ("bioavailability", parameters.bioavailability.dims()),
        ] {
            if dims != [batch, 1] {
                return Err(MlError::InvalidRequest(format!(
                    "PK ODE parameter {name} must have shape [{batch}, 1], got {dims:?}"
                )));
            }
        }
        if parameters.absorption_fractions.dims() != [batch, 3] {
            return Err(MlError::InvalidRequest(format!(
                "PK ODE absorption fractions must have shape [{batch}, 3]"
            )));
        }

        let fractions = parameters.absorption_fractions.clone();
        let oral_dose =
            route.dose.clone() * route.extravascular.clone() * parameters.bioavailability.clone();
        let zeros = Tensor::zeros_like(&route.dose);
        let fast = oral_dose.clone() * fractions.clone().slice_dim(1, 0..1);
        let slow = oral_dose.clone() * fractions.clone().slice_dim(1, 1..2);
        let transit_one = oral_dose * fractions.slice_dim(1, 2..3);
        let transit_two = zeros.clone();
        let central = route.dose.clone() * route.intravenous_bolus.clone();
        let peripheral = zeros.clone();
        let deep = zeros;
        let mut state = Tensor::cat(
            vec![
                fast,
                slow,
                transit_one,
                transit_two,
                central,
                peripheral,
                deep,
            ],
            1,
        );
        let mut states = vec![state.clone()];
        let mut concentrations = vec![central_concentration(&state, &parameters)];

        for output in 1..output_times {
            let left = actual_time.clone().slice_dim(1, output - 1..output);
            let right = actual_time.clone().slice_dim(1, output..output + 1);
            let step = (right - left.clone()) / self.config.substeps_per_interval as f64;
            for substep in 0..self.config.substeps_per_interval {
                let time = left.clone() + step.clone() * substep as f64;
                state = rk4_step(state, time, step.clone(), &route, &parameters).clamp_min(0.0);
            }
            concentrations.push(central_concentration(&state, &parameters));
            states.push(state.clone());
        }

        Ok(PkOdeOutput {
            concentration: Tensor::cat(concentrations, 1),
            states: Tensor::stack::<3>(states, 1),
        })
    }
}

fn rk4_step<B: Backend>(
    state: Tensor<B, 2>,
    time: Tensor<B, 2>,
    step: Tensor<B, 2>,
    route: &PkRouteBatch<B>,
    parameters: &PkOdeParameters<B>,
) -> Tensor<B, 2> {
    let half = step.clone() * 0.5;
    let k1 = derivative(state.clone(), time.clone(), route, parameters);
    let k2 = derivative(
        state.clone() + k1.clone() * half.clone(),
        time.clone() + half.clone(),
        route,
        parameters,
    );
    let k3 = derivative(
        state.clone() + k2.clone() * half.clone(),
        time.clone() + half,
        route,
        parameters,
    );
    let k4 = derivative(
        state.clone() + k3.clone() * step.clone(),
        time + step.clone(),
        route,
        parameters,
    );
    state + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * step / 6.0
}

fn derivative<B: Backend>(
    state: Tensor<B, 2>,
    time: Tensor<B, 2>,
    route: &PkRouteBatch<B>,
    parameters: &PkOdeParameters<B>,
) -> Tensor<B, 2> {
    let fast = state.clone().slice_dim(1, 0..1);
    let slow = state.clone().slice_dim(1, 1..2);
    let transit_one = state.clone().slice_dim(1, 2..3);
    let transit_two = state.clone().slice_dim(1, 3..4);
    let central = state.clone().slice_dim(1, 4..5);
    let peripheral = state.clone().slice_dim(1, 5..6);
    let deep = state.slice_dim(1, 6..7);

    // A hard learned delay has zero gradient with respect to lag. This narrow smooth
    // gate keeps lag trainable while the route-level initial central amount still
    // guarantees exactly zero oral concentration at the declared dose time.
    let absorption_active = burn::tensor::activation::sigmoid(
        (time.clone() - parameters.lag_time.clone()) / LAG_TRANSITION_HOURS,
    );
    let fast_flux = parameters.absorption_fast.clone() * fast.clone() * absorption_active.clone();
    let slow_flux = parameters.absorption_slow.clone() * slow.clone() * absorption_active.clone();
    let transit_one_flux =
        parameters.transit_rate.clone() * transit_one.clone() * absorption_active.clone();
    let transit_two_flux =
        parameters.transit_rate.clone() * transit_two.clone() * absorption_active;

    let infusion_active = time.clone().greater_equal_elem(0.0).float()
        * time.lower(route.infusion_duration.clone()).float();
    let infusion = route.intravenous_infusion.clone() * infusion_active * route.dose.clone()
        / route.infusion_duration.clone().clamp_min(1e-6);

    let central_concentration = central.clone() / parameters.central_volume.clone();
    let peripheral_concentration = peripheral.clone() / parameters.peripheral_volume.clone();
    let deep_concentration = deep.clone() / parameters.deep_volume.clone();
    let elimination = parameters.clearance.clone() * central_concentration.clone();
    let peripheral_flux = parameters.peripheral_clearance.clone()
        * (central_concentration.clone() - peripheral_concentration);
    let deep_flux =
        parameters.deep_clearance.clone() * (central_concentration - deep_concentration);

    Tensor::cat(
        vec![
            fast_flux.clone().neg(),
            slow_flux.clone().neg(),
            transit_one_flux.clone().neg(),
            transit_one_flux - transit_two_flux.clone(),
            fast_flux + slow_flux + transit_two_flux + infusion
                - elimination
                - peripheral_flux.clone()
                - deep_flux.clone(),
            peripheral_flux,
            deep_flux,
        ],
        1,
    )
}

fn central_concentration<B: Backend>(
    state: &Tensor<B, 2>,
    parameters: &PkOdeParameters<B>,
) -> Tensor<B, 2> {
    state.clone().slice_dim(1, 4..5) / parameters.central_volume.clone()
}

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use burn::backend::Flex;
    use burn::tensor::TensorData;

    use super::*;
    use crate::burn_model::initialize_flex_f32;

    fn column(values: Vec<f32>, device: &Device<Flex>) -> Tensor<Flex, 2> {
        let rows = values.len();
        Tensor::from_data(TensorData::new(values, [rows, 1]), device)
    }

    fn parameters(batch: usize, device: &Device<Flex>) -> PkOdeParameters<Flex> {
        let repeated = |value| column(vec![value; batch], device);
        PkOdeParameters {
            clearance: repeated(1.0),
            central_volume: repeated(10.0),
            peripheral_clearance: repeated(0.0),
            peripheral_volume: repeated(10.0),
            deep_clearance: repeated(0.0),
            deep_volume: repeated(10.0),
            absorption_fast: repeated(1.2),
            absorption_slow: repeated(0.15),
            transit_rate: repeated(0.8),
            lag_time: repeated(0.0),
            absorption_fractions: Tensor::from_data(
                TensorData::new(
                    (0..batch)
                        .flat_map(|_| [1.0f32, 0.0, 0.0])
                        .collect::<Vec<_>>(),
                    [batch, 3],
                ),
                device,
            ),
            bioavailability: repeated(1.0),
        }
    }

    fn route(
        dose: f32,
        bolus: f32,
        infusion: f32,
        oral: f32,
        duration: f32,
        device: &Device<Flex>,
    ) -> PkRouteBatch<Flex> {
        PkRouteBatch {
            dose: column(vec![dose], device),
            intravenous_bolus: column(vec![bolus], device),
            intravenous_infusion: column(vec![infusion], device),
            extravascular: column(vec![oral], device),
            infusion_duration: column(vec![duration], device),
        }
    }

    fn values(tensor: Tensor<Flex, 2>) -> Vec<f32> {
        tensor.into_data().to_vec::<f32>().unwrap()
    }

    #[test]
    fn bolus_matches_one_compartment_monoexponential() {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device).unwrap();
        let time = Tensor::from_data([[0.0f32, 1.0, 2.0, 4.0]], &device);
        let output = StructuredPkOde::new(PkOdeSolverConfig {
            substeps_per_interval: 16,
        })
        .unwrap()
        .solve(
            time,
            route(100.0, 1.0, 0.0, 0.0, 0.0, &device),
            parameters(1, &device),
        )
        .unwrap();
        let got = values(output.concentration);
        for (index, time) in [0.0f32, 1.0, 2.0, 4.0].into_iter().enumerate() {
            let expected = 10.0 * (-0.1 * time).exp();
            assert!((got[index] - expected).abs() < 2e-4);
        }
    }

    #[test]
    fn oral_route_has_structural_zero_then_absorption_peak() {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device).unwrap();
        let mut params = parameters(1, &device);
        params.lag_time = column(vec![0.5], &device);
        let time = Tensor::from_data([[0.0f32, 0.25, 0.5, 1.0, 2.0, 4.0]], &device);
        let output = StructuredPkOde::new(PkOdeSolverConfig {
            substeps_per_interval: 16,
        })
        .unwrap()
        .solve(time, route(100.0, 0.0, 0.0, 1.0, 0.0, &device), params)
        .unwrap();
        let got = values(output.concentration);
        assert_eq!(got[0], 0.0);
        assert!(got[1] < 0.01);
        assert!(got[3] > 0.0);
        assert!(got[4] > got[3]);
    }

    #[test]
    fn infusion_starts_at_zero_rises_during_input_and_declines_after_stop() {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device).unwrap();
        let time = Tensor::from_data([[0.0f32, 1.0, 2.0, 4.0, 8.0]], &device);
        let output = StructuredPkOde::new(PkOdeSolverConfig {
            substeps_per_interval: 32,
        })
        .unwrap()
        .solve(
            time,
            route(100.0, 0.0, 1.0, 0.0, 2.0, &device),
            parameters(1, &device),
        )
        .unwrap();
        let got = values(output.concentration);
        assert_eq!(got[0], 0.0);
        assert!(got[1] > 0.0);
        assert!(got[2] > got[1]);
        assert!(got[3] < got[2]);
        assert!(got[4] < got[3]);
    }

    #[test]
    fn neural_parameterization_is_positive_bounded_and_on_simplex() {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device).unwrap();
        let raw = Tensor::zeros([2, PK_PARAMETER_COUNT], &device);
        let parameters = PkOdeParameters::from_raw(raw, 12.0);
        let clearance = values(parameters.clearance);
        let lag = values(parameters.lag_time);
        let bioavailability = values(parameters.bioavailability);
        let fractions = parameters
            .absorption_fractions
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(clearance.iter().all(|value| *value > 0.0));
        assert!((clearance[0] - 1.0001).abs() < 1e-5);
        assert!((values(parameters.central_volume)[0] - 10.001).abs() < 1e-4);
        assert!(lag.iter().all(|value| (0.0..=12.0).contains(value)));
        assert!(bioavailability
            .iter()
            .all(|value| (0.0..=1.0).contains(value)));
        for profile in 0..2 {
            let sum = fractions[profile * 3..profile * 3 + 3].iter().sum::<f32>();
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn solver_propagates_gradients_to_neural_pk_parameters() {
        use burn::backend::Autodiff;

        type B = Autodiff<Flex>;
        let device = Device::<B>::default();
        initialize_flex_f32(&device).unwrap();
        let mut raw_values = vec![0.0f32; PK_PARAMETER_COUNT];
        raw_values[9] = -10.0;
        let raw = Tensor::<B, 2>::from_data(
            TensorData::new(raw_values, [1, PK_PARAMETER_COUNT]),
            &device,
        )
        .require_grad();
        let parameters = PkOdeParameters::from_raw(raw.clone(), 12.0);
        let route = PkRouteBatch {
            dose: Tensor::from_data([[100.0f32]], &device),
            intravenous_bolus: Tensor::from_data([[0.0f32]], &device),
            intravenous_infusion: Tensor::from_data([[0.0f32]], &device),
            extravascular: Tensor::from_data([[1.0f32]], &device),
            infusion_duration: Tensor::from_data([[0.0f32]], &device),
        };
        let output = StructuredPkOde::new(PkOdeSolverConfig {
            substeps_per_interval: 4,
        })
        .unwrap()
        .solve(
            Tensor::from_data([[0.0f32, 1.0, 2.0, 4.0]], &device),
            route,
            parameters,
        )
        .unwrap();
        let gradients = output.concentration.sum().backward();
        let gradient = raw
            .grad(&gradients)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(gradient.iter().any(|value| value.abs() > 1e-8));
        assert!(gradient[9].abs() > 1e-8);
    }
}
