use std::path::Path;

use opnca_ml::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::empirical_ode_model::training::{
    train_empirical_ode_synthetic, EmpiricalOdeTrainingConfig, EmpiricalOdeTrainingReport,
};
use opnca_ml::empirical_ode_model::EmpiricalOdeConfig;
use serde::Serialize;

#[derive(Serialize)]
struct ArtifactReport<'a> {
    corpus: &'a SyntheticCorpusConfig,
    model: &'a EmpiricalOdeConfig,
    training: &'a EmpiricalOdeTrainingConfig,
    result: EmpiricalOdeTrainingReport,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 3 {
        return Err(
            "usage: train_empirical_ode CHECKPOINT.safetensors REPORT.json [profiles] [epochs] [learning_rate] [concentration|log]"
                .into(),
        );
    }
    let corpus_config = SyntheticCorpusConfig {
        profiles: args.get(3).map_or(Ok(512), |value| value.parse())?,
        early_dense_schedules: true,
        ..SyntheticCorpusConfig::default()
    };
    let mut model_config = EmpiricalOdeConfig::default();
    if let Some(state) = args.get(6) {
        model_config.log_concentration_state = match state.as_str() {
            "concentration" => false,
            "log" => true,
            _ => return Err("state must be either 'concentration' or 'log'".into()),
        };
    }
    let training_config = EmpiricalOdeTrainingConfig {
        epochs: args.get(4).map_or(Ok(200), |value| value.parse())?,
        learning_rate: args.get(5).map_or(
            Ok(EmpiricalOdeTrainingConfig::default().learning_rate),
            |value| value.parse(),
        )?,
        ..EmpiricalOdeTrainingConfig::default()
    };
    let corpus = generate_synthetic_corpus(&corpus_config)?;
    let (reconstructor, result) =
        train_empirical_ode_synthetic(&corpus, &model_config, &training_config)?;
    reconstructor.save_checkpoint(Path::new(&args[1]))?;
    let report = ArtifactReport {
        corpus: &corpus_config,
        model: &model_config,
        training: &training_config,
        result,
    };
    std::fs::write(&args[2], serde_json::to_vec_pretty(&report)?)?;
    println!("checkpoint: {}", args[1]);
    println!("training report: {}", args[2]);
    Ok(())
}
