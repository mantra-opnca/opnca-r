use std::path::Path;

use opnca_ml::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::pk_ode_model::training::{
    train_pk_ode_synthetic, PkOdeTrainingConfig, PkOdeTrainingReport,
};
use opnca_ml::pk_ode_model::PkOdeModelConfig;
use serde::Serialize;

#[derive(Serialize)]
struct ArtifactReport<'a> {
    corpus: &'a SyntheticCorpusConfig,
    model: &'a PkOdeModelConfig,
    training: &'a PkOdeTrainingConfig,
    result: PkOdeTrainingReport,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 3 {
        return Err(
            "usage: train_pk_ode CHECKPOINT.safetensors REPORT.json [profiles] [epochs] [learning_rate]".into(),
        );
    }
    let corpus_config = SyntheticCorpusConfig {
        profiles: args.get(3).map_or(Ok(1024), |value| value.parse())?,
        ..SyntheticCorpusConfig::default()
    };
    let model_config = PkOdeModelConfig::default();
    let training_config = PkOdeTrainingConfig {
        epochs: args.get(4).map_or(Ok(200), |value| value.parse())?,
        learning_rate: args
            .get(5)
            .map_or(Ok(PkOdeTrainingConfig::default().learning_rate), |value| {
                value.parse()
            })?,
        ..PkOdeTrainingConfig::default()
    };
    let corpus = generate_synthetic_corpus(&corpus_config)?;
    let (reconstructor, result) = train_pk_ode_synthetic(&corpus, &model_config, &training_config)?;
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
