use std::path::Path;

use opnca_ml::burn_model::training::{train_synthetic, TrainingConfig};
use opnca_ml::burn_model::LatentAttentiveNpConfig;
use opnca_ml::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
use serde::Serialize;

#[derive(Serialize)]
struct ArtifactReport<'a> {
    corpus: &'a SyntheticCorpusConfig,
    model: &'a LatentAttentiveNpConfig,
    training: &'a TrainingConfig,
    result: opnca_ml::burn_model::training::TrainingReport,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 3 {
        return Err(
            "usage: train_synthetic CHECKPOINT.safetensors REPORT.json [profiles] [epochs] [max_log_correction]".into(),
        );
    }
    let corpus_config = SyntheticCorpusConfig {
        profiles: args.get(3).map_or(Ok(128), |value| value.parse())?,
        ..SyntheticCorpusConfig::default()
    };
    let model_config = LatentAttentiveNpConfig {
        max_clean_log_correction: args.get(5).map_or(Ok(1.0), |value| value.parse())?,
        ..LatentAttentiveNpConfig::default()
    };
    let training_config = TrainingConfig {
        epochs: args.get(4).map_or(Ok(50), |value| value.parse())?,
        ..TrainingConfig::default()
    };
    let corpus = generate_synthetic_corpus(&corpus_config)?;
    let (reconstructor, result) = train_synthetic(&corpus, &model_config, &training_config)?;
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
