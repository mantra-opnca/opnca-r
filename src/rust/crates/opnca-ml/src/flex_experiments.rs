//! Research-only Flex implementations used by the backend benchmark target.

//! Research-only Burn/Flex execution experiments for exact NCA kernels.
//!
//! These functions are deliberately not a [`TensorNcaBackend`](opnca_backend_api::TensorNcaBackend)
//! implementation and are not reachable from production engine selection. They make one narrow,
//! equivalent kernel measurable while preserving explicit `f64` data at every boundary.

use burn::backend::Flex;
use burn::prelude::*;
use burn::tensor::{
    get_device_settings, set_default_dtypes, DType, FloatDType, IntDType, TensorData,
};
use ndarray::Array2;

use crate::MlError;

/// Linear trapezoidal AUC for adjacent usable cells, evaluated by Burn/Flex in `f64`.
///
/// `usable` is a semantic mask after conventional missingness/BLQ policy has already
/// been resolved. An edge contributes only when both endpoints are usable and time
/// is strictly increasing. Host-to-tensor and tensor-to-host conversion are included
/// in this call so a benchmark cannot hide backend ingress/egress costs.
pub fn flex_linear_auc(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<Array2<f64>, MlError> {
    validate_inputs(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    if times < 2 {
        return Ok(Array2::zeros((profiles, 1)));
    }

    let device = Device::<Flex>::default();
    initialize_flex_f64(&device)?;
    let time = Tensor::<Flex, 2>::from_data(
        TensorData::new(
            actual_time.iter().copied().collect::<Vec<_>>(),
            [profiles, times],
        ),
        &device,
    );
    let concentration = Tensor::<Flex, 2>::from_data(
        TensorData::new(
            concentration.iter().copied().collect::<Vec<_>>(),
            [profiles, times],
        ),
        &device,
    );
    let edge_weight = (0..profiles)
        .flat_map(|profile| {
            (1..times).map(move |time_index| {
                let increasing =
                    actual_time[[profile, time_index]] > actual_time[[profile, time_index - 1]];
                (usable[[profile, time_index - 1]] && usable[[profile, time_index]] && increasing)
                    as u8 as f64
            })
        })
        .collect::<Vec<_>>();
    let edge_weight =
        Tensor::<Flex, 2>::from_data(TensorData::new(edge_weight, [profiles, times - 1]), &device);

    let left_time = time.clone().slice_dim(1, 0..times - 1);
    let right_time = time.slice_dim(1, 1..times);
    let left_concentration = concentration.clone().slice_dim(1, 0..times - 1);
    let right_concentration = concentration.slice_dim(1, 1..times);
    let auc =
        ((right_time - left_time) * (left_concentration + right_concentration) * 0.5 * edge_weight)
            .sum_dim(1);
    let data = auc.into_data();
    if data.dtype != DType::F64 {
        return Err(MlError::Readout(format!(
            "Flex experiment changed f64 input to {:?}",
            data.dtype
        )));
    }
    let values = data
        .to_vec::<f64>()
        .map_err(|error| MlError::Readout(error.to_string()))?;
    Array2::from_shape_vec((profiles, 1), values)
        .map_err(|error| MlError::Readout(error.to_string()))
}

/// Direct eager ndarray control with the identical scientific edge definition.
pub fn ndarray_eager_linear_auc(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<Array2<f64>, MlError> {
    validate_inputs(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    let mut auc = Array2::zeros((profiles, 1));
    for profile in 0..profiles {
        let mut sum = 0.0;
        for time in 1..times {
            if usable[[profile, time - 1]]
                && usable[[profile, time]]
                && actual_time[[profile, time]] > actual_time[[profile, time - 1]]
            {
                sum += (actual_time[[profile, time]] - actual_time[[profile, time - 1]])
                    * (concentration[[profile, time]] + concentration[[profile, time - 1]])
                    * 0.5;
            }
        }
        auc[[profile, 0]] = sum;
    }
    Ok(auc)
}

fn validate_inputs(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<(), MlError> {
    if actual_time.dim() != concentration.dim() || usable.dim() != concentration.dim() {
        return Err(MlError::InvalidRequest(
            "time, concentration, and usable masks must have identical shapes".into(),
        ));
    }
    if actual_time
        .iter()
        .chain(concentration.iter())
        .any(|value| !value.is_finite())
    {
        return Err(MlError::InvalidRequest(
            "Flex exposure inputs must be finite".into(),
        ));
    }
    Ok(())
}

fn initialize_flex_f64(device: &Device<Flex>) -> Result<(), MlError> {
    match set_default_dtypes::<Flex>(device, FloatDType::F64, IntDType::I64) {
        Ok(()) => Ok(()),
        Err(_) if get_device_settings::<Flex>(device).float_dtype == FloatDType::F64 => Ok(()),
        Err(error) => Err(MlError::Artifact(format!(
            "Flex f64 experiment requires a fresh process initialized for f64: {error}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn flex_f64_matches_eager_on_irregular_masked_profiles() {
        let time = array![[0.0, 0.7, 2.0, 4.5], [0.0, 1.0, 1.0, 3.0]];
        let concentration = array![[8.0, 6.0, 3.0, 1.0], [4.0, 2.0, 9.0, 1.0]];
        let usable = array![[true, true, false, true], [true, true, true, true]];
        let flex = flex_linear_auc(&time, &concentration, &usable).unwrap();
        let eager = ndarray_eager_linear_auc(&time, &concentration, &usable).unwrap();
        assert_eq!(flex, eager);
        assert!((flex[[0, 0]] - 4.9).abs() < 1e-14);
        assert!((flex[[1, 0]] - 13.0).abs() < 1e-14);
    }
}
