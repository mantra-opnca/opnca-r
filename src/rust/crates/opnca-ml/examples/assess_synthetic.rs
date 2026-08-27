use std::path::Path;

use opnca_ml::burn_model::{BurnFlexReconstructor, LatentAttentiveNpConfig};
use opnca_ml::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::empirical_ode_model::{EmpiricalOdeConfig, EmpiricalOdeReconstructor};
use opnca_ml::{
    evaluate_synthetic_robustness, EndpointConditioningBatch, ProfileReconstructor,
    ReconstructionProvenance, ReconstructionRequest, ReconstructionTile, RobustnessGateConfig,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct TrainingArtifact {
    corpus: SyntheticCorpusConfig,
    model: serde_json::Value,
    result: TrainingResult,
}

#[derive(Deserialize)]
struct TrainingResult {
    training_manifest_sha256: String,
}

#[derive(Serialize)]
struct AssessmentArtifact {
    contamination_threshold: f64,
    report: opnca_ml::SyntheticRobustnessReport,
}

enum AssessmentReconstructor {
    NeuralProcess(Box<BurnFlexReconstructor>),
    EmpiricalOde(Box<EmpiricalOdeReconstructor>),
}

impl ProfileReconstructor for AssessmentReconstructor {
    type Error = opnca_ml::MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: std::ops::Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        match self {
            Self::NeuralProcess(model) => model.reconstruct_tile(request, draw_range),
            Self::EmpiricalOde(model) => model.reconstruct_tile(request, draw_range),
        }
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        match self {
            Self::NeuralProcess(model) => model.provenance(request),
            Self::EmpiricalOde(model) => model.provenance(request),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 4 {
        return Err(
            "usage: assess_synthetic CHECKPOINT.safetensors TRAINING_REPORT.json ASSESSMENT.json [threshold]"
                .into(),
        );
    }
    let threshold = args.get(4).map_or(Ok(0.40), |value| value.parse())?;
    let artifact: TrainingArtifact = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    let corpus = generate_synthetic_corpus(&artifact.corpus)?;
    let endpoint_conditioning = artifact
        .model
        .get("endpoint_conditioning")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let reconstructor = if artifact.model.get("derivative_hidden_size").is_some() {
        AssessmentReconstructor::EmpiricalOde(Box::new(EmpiricalOdeReconstructor::from_checkpoint(
            Path::new(&args[1]),
            serde_json::from_value::<EmpiricalOdeConfig>(artifact.model.clone())?,
            artifact.result.training_manifest_sha256,
        )?))
    } else {
        AssessmentReconstructor::NeuralProcess(Box::new(BurnFlexReconstructor::from_checkpoint(
            Path::new(&args[1]),
            serde_json::from_value::<LatentAttentiveNpConfig>(artifact.model.clone())?,
            artifact.result.training_manifest_sha256,
        )?))
    };
    let endpoints = endpoint_conditioning
        .then(|| EndpointConditioningBatch::from_observed_nca(&corpus.observed))
        .transpose()?;
    let config = RobustnessGateConfig {
        contamination_threshold: threshold,
        ..RobustnessGateConfig::default()
    };
    let report =
        evaluate_synthetic_robustness(&reconstructor, &corpus, endpoints.as_ref(), &config)?;
    std::fs::write(
        &args[3],
        serde_json::to_vec_pretty(&AssessmentArtifact {
            contamination_threshold: threshold,
            report,
        })?,
    )?;
    println!("synthetic assessment: {}", args[3]);
    Ok(())
}
