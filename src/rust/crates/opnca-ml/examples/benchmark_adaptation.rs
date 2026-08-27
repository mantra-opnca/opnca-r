//! Benchmark for batched test-time latent adaptation in multi-state Empirical Neural ODEs.
//!
//! Measures whole-batch reconstruction throughput (profiles/sec) and latency (ms) across
//! batch sizes (N = 12, 64, 256) and test-time gradient adaptation steps (K = 0, 5, 10, 20, 50).

use std::time::Instant;

use opnca_ml::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::empirical_ode_model::{
    EmpiricalOdeConfig, EmpiricalOdeReconstructor, LatentAdaptationConfig,
};
use opnca_ml::reconstruction::{ProfileReconstructor, QueryGridPolicy, ReconstructionRequest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# Multi-State Empirical Neural ODE: Latent Adaptation Throughput Benchmark\n");
    println!("| Batch Size (N) | Adaptation Steps (K) | Wall Time (ms) | Throughput (profiles/s) | Adaptation Mode |");
    println!("|---:|---:|---:|---:|:---|");

    let batch_sizes = [12, 64, 256];
    let step_budgets = [0, 5, 10, 20, 50];

    for &batch_size in &batch_sizes {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: batch_size,
            samples_per_profile: 12,
            subjects_per_compound: 4,
            max_time: 24.0,
            seed: 20_260_825 + batch_size as u64,
            ..SyntheticCorpusConfig::default()
        })?;

        for &steps in &step_budgets {
            let config = EmpiricalOdeConfig {
                state_dimension: 3,
                hidden_size: 32,
                latent_size: 16,
                derivative_hidden_size: 32,
                substeps_per_interval: 2,
                endpoint_conditioning: false,
                adaptation: LatentAdaptationConfig {
                    steps,
                    learning_rate: 0.05,
                    prior_regularization_weight: 0.01,
                    early_stopping_tolerance: 1e-5,
                    huber_delta: 0.5,
                    linear_loss_weight: 0.5,
                    enabled: steps > 0,
                },
                ..EmpiricalOdeConfig::default()
            };

            let reconstructor = EmpiricalOdeReconstructor::new_untrained(config, 42)?;
            let request = ReconstructionRequest::from_batch(
                &corpus.observed,
                &QueryGridPolicy::InputGrid,
                2,
                2,
                42,
            );

            // Warmup run
            let _ = reconstructor.reconstruct_tile(&request, 0..2)?;

            // Timed execution
            let iterations = if batch_size >= 256 { 3 } else { 5 };
            let start = Instant::now();
            for _ in 0..iterations {
                let _ = reconstructor.reconstruct_tile(&request, 0..2)?;
            }
            let duration = start.elapsed();
            let avg_ms = duration.as_secs_f64() * 1000.0 / iterations as f64;
            let throughput = batch_size as f64 / (avg_ms / 1000.0);

            let mode_str = if steps == 0 {
                "Direct Encoder Forward (K=0)"
            } else {
                "Batched Autodiff Adaptation"
            };

            println!(
                "| {batch_size:4} | {steps:2} | {avg_ms:8.2} | {throughput:10.1} | {mode_str} |"
            );
        }
    }

    println!("\nBenchmark completed successfully.");
    Ok(())
}
