//! Hand-derived sensitivities for the autodiff comparison of publication/scripts/tensor_win (experiment E3).
//!
//! Binary little-endian files, no headers beyond the counts:
//!
//! - `grads IN OUT`: `IN` = u64 N, u64 T, times [N*T], concentrations [N*T], suffix mask [N*T] (1.0 or 0.0).
//!   `OUT` = hybrid linear-up/log-down AUClast and its gradients with respect to concentration and time
//!   (`differentiable::hybrid_auc_sensitivity`, value recomputed from the segments), then lambda_z, and its
//!   gradients (`frozen_suffix_terminal_sensitivity`), each [N*T] or [N].
//! - `design IN OUT ITERS`: `IN` = u64 S, u64 K, times [K], then S rows of (dose, clearance, volume, ka, F).
//!   Calls `evaluate_composite_design_loss_and_gradient` (default weights) ITERS times and writes the spacing
//!   penalty weight, the loss, the gradient [K], and the mean seconds per call.
//! - `design-lean IN OUT ITERS`: the same loss and gradient from a plain scalar loop over the subjects that
//!   computes only what the loss needs (no parameter sensitivities, no allocation in the loop).

use std::fs;
use std::time::Instant;

use ndarray::{Array1, Array2};
use opnca_ml::differentiable::{
    frozen_suffix_terminal_sensitivity, hybrid_auc_sensitivity, OneCompParameters,
};
use opnca_ml::{
    evaluate_composite_design_loss_and_gradient, DesignOptimizationConfig, SamplingObjectiveWeights,
};

fn read_f64s(bytes: &[u8], at: &mut usize, n: usize) -> Vec<f64> {
    let out = bytes[*at..*at + 8 * n]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    *at += 8 * n;
    out
}

fn read_u64(bytes: &[u8], at: &mut usize) -> usize {
    let v = u64::from_le_bytes(bytes[*at..*at + 8].try_into().unwrap());
    *at += 8;
    v as usize
}

fn put(out: &mut Vec<u8>, values: impl IntoIterator<Item = f64>) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn hybrid_value(t: &Array2<f64>, c: &Array2<f64>) -> Vec<f64> {
    let (n, k) = c.dim();
    (0..n)
        .map(|p| {
            let mut sum = 0.0;
            for i in 0..k - 1 {
                let dt = t[[p, i + 1]] - t[[p, i]];
                if dt <= 0.0 {
                    continue;
                }
                let (c0, c1) = (c[[p, i]], c[[p, i + 1]]);
                sum += if c0 > 0.0 && c1 > 0.0 && c1 < c0 {
                    dt * (c0 - c1) / (c0 / c1).ln()
                } else {
                    0.5 * dt * (c0 + c1)
                };
            }
            sum
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = fs::read(&args[2]).expect("input file");
    let mut at = 0;
    let mut out = Vec::new();
    match args[1].as_str() {
        "grads" => {
            let n = read_u64(&bytes, &mut at);
            let k = read_u64(&bytes, &mut at);
            let t = Array2::from_shape_vec((n, k), read_f64s(&bytes, &mut at, n * k)).unwrap();
            let c = Array2::from_shape_vec((n, k), read_f64s(&bytes, &mut at, n * k)).unwrap();
            let m: Array2<bool> = Array2::from_shape_vec((n, k), read_f64s(&bytes, &mut at, n * k))
                .unwrap()
                .mapv(|x| x > 0.5);
            let usable = Array2::from_elem((n, k), true);
            let auc = hybrid_auc_sensitivity(&t, &c, &usable).unwrap();
            let term = frozen_suffix_terminal_sensitivity(&t, &c, &usable, &m).unwrap();
            put(&mut out, hybrid_value(&t, &c));
            put(&mut out, auc.wrt_concentration.iter().copied());
            put(&mut out, auc.wrt_time.iter().copied());
            put(&mut out, term.lambda_z.iter().copied());
            put(&mut out, term.lambda_z_wrt_concentration.iter().copied());
            put(&mut out, term.lambda_z_wrt_time.iter().copied());
        }
        "design" => {
            let s = read_u64(&bytes, &mut at);
            let k = read_u64(&bytes, &mut at);
            let times = Array1::from_vec(read_f64s(&bytes, &mut at, k));
            let rows = read_f64s(&bytes, &mut at, 5 * s);
            let scenarios: Vec<OneCompParameters> = rows
                .as_chunks::<5>()
                .0
                .iter()
                .map(|r| OneCompParameters {
                    dose: r[0],
                    clearance: r[1],
                    volume: r[2],
                    ka: Some(r[3]),
                    bioavailability: r[4],
                })
                .collect();
            let iters: usize = args[4].parse().unwrap();
            let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
            let weights = SamplingObjectiveWeights::default();
            let (loss, grad) =
                evaluate_composite_design_loss_and_gradient(&times, &scenarios, &weights, &config)
                    .unwrap();
            let start = Instant::now();
            for _ in 0..iters {
                let r = evaluate_composite_design_loss_and_gradient(
                    std::hint::black_box(&times),
                    &scenarios,
                    &weights,
                    &config,
                )
                .unwrap();
                std::hint::black_box(r);
            }
            let per_call = start.elapsed().as_secs_f64() / iters as f64;
            put(&mut out, [config.spacing_penalty_weight, loss]);
            put(&mut out, grad.iter().copied());
            put(&mut out, [per_call]);
        }
        "design-lean" => {
            let s = read_u64(&bytes, &mut at);
            let k = read_u64(&bytes, &mut at);
            let times = read_f64s(&bytes, &mut at, k);
            let rows = read_f64s(&bytes, &mut at, 5 * s);
            let iters: usize = args[4].parse().unwrap();
            let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
            let mut grad = vec![0.0; k];
            let mut conc = vec![0.0; k];
            let mut dcdt = vec![0.0; k];
            let mut run = |grad: &mut Vec<f64>| -> f64 {
                grad.iter_mut().for_each(|g| *g = 0.0);
                let mut loss = 0.0;
                for r in rows.as_chunks::<5>().0 {
                    let (d, cl, v, ka, f) = (r[0], r[1], r[2], r[3], r[4]);
                    let ke = cl / v;
                    let amp = d * f * ka / (v * (ka - ke));
                    for i in 0..k {
                        let t = times[i];
                        if t <= 0.0 {
                            conc[i] = 0.0;
                            dcdt[i] = 0.0;
                        } else {
                            let (e1, e2) = ((-ke * t).exp(), (-ka * t).exp());
                            conc[i] = amp * (e1 - e2);
                            dcdt[i] = amp * (-ke * e1 + ka * e2);
                        }
                    }
                    let mut auc = 0.0;
                    for i in 0..k - 1 {
                        let dt = times[i + 1] - times[i];
                        if dt > 0.0 {
                            auc += 0.5 * dt * (conc[i] + conc[i + 1]);
                        }
                    }
                    let err = auc - d * f / cl;
                    loss += err * err;
                    // d AUC / d t_i directly: segment terms plus the chain through C(t_i)
                    for i in 0..k {
                        let mut d_dt = 0.0;
                        let mut d_dc = 0.0;
                        if i + 1 < k {
                            let dt = times[i + 1] - times[i];
                            if dt > 0.0 {
                                d_dt -= 0.5 * (conc[i] + conc[i + 1]);
                                d_dc += 0.5 * dt;
                            }
                        }
                        if i > 0 {
                            let dt = times[i] - times[i - 1];
                            if dt > 0.0 {
                                d_dt += 0.5 * (conc[i - 1] + conc[i]);
                                d_dc += 0.5 * dt;
                            }
                        }
                        grad[i] += 2.0 * err * (d_dt + d_dc * dcdt[i]);
                    }
                }
                let n = s as f64;
                grad.iter_mut().for_each(|g| *g /= n);
                loss /= n;
                for i in 0..k - 1 {
                    let dt = (times[i + 1] - times[i]).max(1e-4);
                    loss += config.spacing_penalty_weight / (dt * dt);
                    let d = -2.0 * config.spacing_penalty_weight / (dt * dt * dt);
                    grad[i] -= d;
                    grad[i + 1] += d;
                }
                loss
            };
            let loss = run(&mut grad);
            let start = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(run(&mut grad));
            }
            let per_call = start.elapsed().as_secs_f64() / iters as f64;
            put(&mut out, [config.spacing_penalty_weight, loss]);
            put(&mut out, grad.iter().copied());
            put(&mut out, [per_call]);
        }
        other => panic!("unknown mode {other}"),
    }
    fs::write(&args[3], out).expect("output file");
}
