//! The unified [`NcaEngine`] trait and its implementations for tensor and reference engines (spec §11.5).

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::ExecutionPlan;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BatchInput, MetricResult};

use crate::error::GraphError;
use crate::execute::{execute_reference_plan, execute_tensor_plan};

/// The unified noncompartmental analysis engine trait (spec §11.5).
pub trait NcaEngine {
    /// Human-readable identifier for the engine (e.g. "tensor", "reference:rolling").
    fn name(&self) -> &'static str;

    /// Human-readable identifier for the backend (e.g. "ndarray-cpu", "reference").
    fn backend_name(&self) -> &'static str;

    /// Execute the provided [`ExecutionPlan`] over a [`BatchInput`].
    fn execute(
        &self,
        batch: &BatchInput,
        plan: &ExecutionPlan,
    ) -> Result<Vec<Vec<MetricResult>>, GraphError>;
}

impl<B> NcaEngine for TensorEngine<B>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    fn name(&self) -> &'static str {
        "tensor"
    }

    fn backend_name(&self) -> &'static str {
        "ndarray-cpu"
    }

    fn execute(
        &self,
        batch: &BatchInput,
        plan: &ExecutionPlan,
    ) -> Result<Vec<Vec<MetricResult>>, GraphError> {
        execute_tensor_plan(self, batch, plan)
    }
}

impl NcaEngine for ReferenceEngine {
    fn name(&self) -> &'static str {
        match self.terminal_mode {
            ReferenceTerminalMode::RefitEachSuffix => "reference:refit",
            ReferenceTerminalMode::RollingSufficientStatistics => "reference:rolling",
        }
    }

    fn backend_name(&self) -> &'static str {
        "reference"
    }

    fn execute(
        &self,
        batch: &BatchInput,
        plan: &ExecutionPlan,
    ) -> Result<Vec<Vec<MetricResult>>, GraphError> {
        let label = self.name();
        execute_reference_plan(self, batch, plan, label)
    }
}
