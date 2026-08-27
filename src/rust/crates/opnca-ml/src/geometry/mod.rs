//! Information geometry, differential geometry, and Riemannian optimization for tensor NCA.
//!
//! Provides:
//! - [`simplex_manifold`]: Sampling schedule simplex Riemannian manifold $(\Omega, g)$, Hessian barrier metrics,
//!   $O(K)$ Thomas-algorithm solver, geodesic retractions, log-gap diffeomorphisms, and simplex optimizers.
//! - [`natural_gradient`]: Fisher Information Matrix (FIM) metric tensors on PK parameter manifolds and
//!   scale-invariant natural gradient flows $\tilde{\nabla} \mathcal{L} = g^{-1}(\boldsymbol{\theta}) \nabla \mathcal{L}$.
//! - [`curvature`]: Bates-Watts intrinsic curvature $\Gamma^{\text{int}}$ and parameter-effects curvature $\Gamma^{\text{param}}$
//!   diagnostics for assessing linear approximation and TOST validity.
//! - [`alpha_connections`]: Amari's dualistic $\pm 1$-connection exposure operators bridging linear ($\alpha = 1$),
//!   log ($\alpha = -1$), and self-dual Fisher-Rao ($\alpha = 0$) trapezoidal integration.

pub mod alpha_connections;
pub mod curvature;
pub mod natural_gradient;
pub mod simplex_manifold;

pub use alpha_connections::{
    alpha_geodesic_mean, alpha_geodesic_mean_derivatives, evaluate_alpha_auc_and_sensitivity,
    AlphaConnectionConfig,
};
pub use curvature::{evaluate_bates_watts_curvature, BatesWattsDiagnostics};
pub use natural_gradient::{
    compute_natural_gradient, evaluate_fisher_information_matrix, invert_symmetric_metric,
    PkManifoldModel, ResidualErrorStructure,
};
pub use simplex_manifold::{
    optimize_sampling_design_diffeomorphic, optimize_sampling_design_riemannian,
    SamplingSimplexManifold,
};
