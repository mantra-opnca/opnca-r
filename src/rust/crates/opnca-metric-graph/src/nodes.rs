//! Computational operator nodes and metric classifications (spec §6.1, §11.6).

use opnca_types::MetricId;
use serde::{Deserialize, Serialize};
use std::fmt;

use crate::error::GraphError;

/// Computational stages (operator nodes) in the pharmacokinetic noncompartmental
/// analysis graph (spec §6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OperatorNode {
    /// Batch preparation: apply conventional BLQ and missingness policies.
    PreparedBatch,
    /// Extrema reduction: Cmax, Tmax via masked argmax/reduction.
    Extrema,
    /// Exposure integration: Cmin, Tmin, Clast, Tlast, AUC_last, AUMC_last.
    Exposure,
    /// Reverse terminal scans: lambda_z, half-life, AUC_inf, AUMC_inf, extrapolation.
    Terminal,
    /// Dose, clearance, volume of distribution, residence times: CL, Vz, MRT, Vss.
    Dose,
    /// Repeated dose and steady-state metrics: AUCtau, Cavg,ss, fluctuation, swing, peak-trough, Racc.
    SteadyState,
    /// Urinary excretion and renal clearance: AmountExcreted, FractionExcreted, RenalClearance.
    Urine,
    /// Dose-normalized metrics: Cmax/Dose, AUC_last/Dose.
    DoseNormalized,
}

impl fmt::Display for OperatorNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PreparedBatch => write!(f, "PreparedBatch"),
            Self::Extrema => write!(f, "Extrema"),
            Self::Exposure => write!(f, "Exposure"),
            Self::Terminal => write!(f, "Terminal"),
            Self::Dose => write!(f, "Dose"),
            Self::SteadyState => write!(f, "SteadyState"),
            Self::Urine => write!(f, "Urine"),
            Self::DoseNormalized => write!(f, "DoseNormalized"),
        }
    }
}

impl OperatorNode {
    /// Return the list of all defined operator nodes in a default topological order.
    pub const fn all() -> &'static [OperatorNode] {
        &[
            OperatorNode::PreparedBatch,
            OperatorNode::Extrema,
            OperatorNode::Exposure,
            OperatorNode::Terminal,
            OperatorNode::Dose,
            OperatorNode::SteadyState,
            OperatorNode::Urine,
            OperatorNode::DoseNormalized,
        ]
    }

    /// Return the direct upstream prerequisites for this operator node in the DAG.
    pub const fn direct_prerequisites(&self) -> &'static [OperatorNode] {
        match self {
            OperatorNode::PreparedBatch => &[],
            OperatorNode::Extrema => &[OperatorNode::PreparedBatch],
            OperatorNode::Exposure => &[OperatorNode::PreparedBatch],
            OperatorNode::Terminal => &[OperatorNode::Exposure],
            OperatorNode::Dose => &[OperatorNode::Terminal],
            OperatorNode::SteadyState => &[OperatorNode::Exposure],
            OperatorNode::Urine => &[OperatorNode::Exposure],
            OperatorNode::DoseNormalized => &[OperatorNode::PreparedBatch],
        }
    }

    /// Return the metrics primarily produced by this operator node.
    pub fn produced_metrics(&self) -> &'static [MetricId] {
        match self {
            OperatorNode::PreparedBatch => &[],
            OperatorNode::Extrema => &[MetricId::Cmax, MetricId::Tmax],
            OperatorNode::Exposure => &[
                MetricId::Cmin,
                MetricId::Tmin,
                MetricId::Clast,
                MetricId::Tlast,
                MetricId::AucLast,
                MetricId::AumcLast,
            ],
            OperatorNode::Terminal => &[
                MetricId::LambdaZ,
                MetricId::HalfLife,
                MetricId::AucInfObs,
                MetricId::AucInfPred,
                MetricId::PctAucExtrapolated,
                MetricId::AumcInfObs,
                MetricId::AumcInfPred,
                MetricId::TerminalSpan,
                MetricId::NumberTerminalHalfLives,
            ],
            OperatorNode::Dose => &[
                MetricId::Cl,
                MetricId::Vz,
                MetricId::ClOverF,
                MetricId::VzOverF,
                MetricId::MrtInf,
                MetricId::Vss,
                MetricId::MrtSystem,
            ],
            OperatorNode::SteadyState => &[
                MetricId::AucTau,
                MetricId::Cavgss,
                MetricId::FluctuationPct,
                MetricId::SwingPct,
                MetricId::PeakTroughRatio,
                MetricId::RaccAuc,
            ],
            OperatorNode::Urine => &[
                MetricId::AmountExcreted,
                MetricId::FractionExcreted,
                MetricId::RenalClearance,
            ],
            OperatorNode::DoseNormalized => &[
                MetricId::CmaxDoseNormalized,
                MetricId::AucLastDoseNormalized,
            ],
        }
    }
}

/// Return the primary operator node that computes the given metric.
pub fn primary_node_for_metric(metric: MetricId) -> Result<OperatorNode, GraphError> {
    match metric {
        MetricId::Cmax | MetricId::Tmax => Ok(OperatorNode::Extrema),
        MetricId::Cmin
        | MetricId::Tmin
        | MetricId::Clast
        | MetricId::Tlast
        | MetricId::AucLast
        | MetricId::AumcLast => Ok(OperatorNode::Exposure),
        MetricId::LambdaZ
        | MetricId::HalfLife
        | MetricId::AucInfObs
        | MetricId::AucInfPred
        | MetricId::PctAucExtrapolated
        | MetricId::AumcInfObs
        | MetricId::AumcInfPred
        | MetricId::TerminalSpan
        | MetricId::NumberTerminalHalfLives => Ok(OperatorNode::Terminal),
        MetricId::Cl
        | MetricId::Vz
        | MetricId::ClOverF
        | MetricId::VzOverF
        | MetricId::MrtInf
        | MetricId::Vss
        | MetricId::MrtSystem => Ok(OperatorNode::Dose),
        MetricId::AucTau
        | MetricId::Cavgss
        | MetricId::FluctuationPct
        | MetricId::SwingPct
        | MetricId::PeakTroughRatio
        | MetricId::RaccAuc => Ok(OperatorNode::SteadyState),
        MetricId::AmountExcreted | MetricId::FractionExcreted | MetricId::RenalClearance => {
            Ok(OperatorNode::Urine)
        }
        MetricId::CmaxDoseNormalized | MetricId::AucLastDoseNormalized => {
            Ok(OperatorNode::DoseNormalized)
        }
        MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
            Err(GraphError::UnsupportedMetric(metric))
        }
    }
}

/// Return whether a metric is supported by the current operator graph.
pub fn is_supported(metric: MetricId) -> bool {
    primary_node_for_metric(metric).is_ok()
}

/// Return all specific direct prerequisite nodes for a given metric.
/// Some metrics within a node may have additional prerequisites
/// (e.g. `FluctuationPct` in `SteadyState` needs `Extrema`, `RenalClearance` in `Urine` needs `Exposure`).
pub fn direct_prerequisites_for_metric(metric: MetricId) -> Result<Vec<OperatorNode>, GraphError> {
    let primary = primary_node_for_metric(metric)?;
    let mut prereqs = primary.direct_prerequisites().to_vec();

    match metric {
        MetricId::FluctuationPct
        | MetricId::SwingPct
        | MetricId::PeakTroughRatio
        | MetricId::CmaxDoseNormalized
            if !prereqs.contains(&OperatorNode::Extrema) =>
        {
            prereqs.push(OperatorNode::Extrema);
        }
        MetricId::AucLastDoseNormalized if !prereqs.contains(&OperatorNode::Exposure) => {
            prereqs.push(OperatorNode::Exposure);
        }
        _ => {}
    }

    Ok(prereqs)
}
