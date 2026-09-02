//! Cohort-Conditioned Functional Morphometry & Latent PK Shape Manifolds (TNO-Morph).
//!
//! Provides:
//! - [`srvf`]: Square Root Velocity Function (SRVF) transformation, $L^2$ elastic geodesic metrics,
//!   and dynamic programming diffeomorphic time-warping solvers.
//! - [`features`]: Pure geometric feature extraction on continuous curves (extrema, dimensionless peak curvature
//!   $\kappa_{\max}$, upswing/downswing sample alignment, log-slope TMDD inflections, transit lags, zero-order plateaus,
//!   and secondary rebound humps).
//! - [`manifold`]: Multi-regime cohort shape manifold $\mathcal{M}_{\text{shape}}$, Karcher shape mean in SRVF quotient space,
//!   functional Principal Component Analysis (fPCA) on tangent space, and regularized profile projection.
//! - [`attribution`]: Bayesian cohort borrowing of strength, feature attribution (confirming authentic secondary peaks
//!   vs. rejecting isolated assay spikes), and inter-sample true peak coordinate inversion $(T_{\max}^*, C_{\max}^*)$.
//! - [`mcmc`]: Bayesian MCMC posterior shape sampler over continuous Riemannian geodesic flows.
//! - [`reconstructor`]: [`CohortMorphometryReconstructor`] conforming to [`crate::ProfileReconstructor`] for
//!   model-assisted clean curve reconstruction and exact $f64$ NCA parameter derivation.
//!
//! ### Interpreting Complex Curvature in High-Variability Profiles (e.g. Warfarin Subject 11)
//! In clinical PK datasets with complex disposition (e.g. enterohepatic recirculation, multi-depot absorption,
//! or high inter-individual clearance variability), certain profiles (such as `warfarin-11`) exhibit multi-modal
//! or undulating curvature.
//!
//! While these curves may visually resemble flexible splines, they are **not simple empirical smoothers**.
//! Rather, they represent **geodesic flows on the cohort-conditioned Riemannian exposure manifold**:
//! 1. **Evidence-Conditioned Curvature**: Where the cohort feature evidence map $E_{\text{cohort}}(t)$ detects
//!    shared inflection breaks or secondary disposition shoulders, the Riemannian curvature penalty $\lambda_{\text{eff}}(t)$
//!    relaxes, enabling the trajectory to faithfully track genuine biological transitions.
//! 2. **Assay Noise Rejection**: Isolated single-point spikes unsupported by the cohort manifold are penalized and smoothed out.
//! 3. **Physiological Asymptote**: All trajectories are anchored to each subject's terminal elimination rate $\lambda_{z,i}$,
//!    preventing artificial boundary artifacts common in unconstrained splines.

pub mod attribution;
pub mod calibration;
pub mod features;
pub mod manifold;
pub mod mcmc;
pub mod reconstructor;
pub mod srvf;

pub use attribution::{evaluate_feature_attribution, FeatureAttributionReport};
pub use calibration::{
    run_morphometry_calibration, ExposureCoverageAssessment, MorphometryCalibrationConfig,
    MorphometryCalibrationReport, MorphometryScenario, MorphometryScenarioAssessment,
    PointCoverageAssessment,
};
pub use features::{
    extract_morphological_features, AbsorptionGeometry, ExtremumFeature, LogSlopeInflection,
    MorphologicalDiagnostics, MorphologicalSpline, PeakSamplePlacement, ReboundHumpFeature,
};
pub use manifold::{CohortShapeDictionary, ProfileLatentCoordinates, ShapeEigenmode};
pub use mcmc::{CohortShapeSampler, McmcProfileResult, PosteriorShapeSample};
pub use reconstructor::{CohortMorphometryConfig, CohortMorphometryReconstructor};
pub use srvf::{
    find_optimal_warping, srvf_l2_distance, DiffeomorphicWarping, ElasticCurve, SrvfRepresentation,
};
