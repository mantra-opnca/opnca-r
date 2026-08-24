# bindings/r/

Not yet created. This is Phase 6's deliverable (`docs/opnca_tensor_native_specification.md`
§15) — the R package `opnca`, built as an `extendr` bridge to the Rust core.

Non-negotiable when this is built (spec §11.8, §13.6):

- The exported R function must make **one batch-level Rust call** per dataset (or a
  controlled number of calls for explicitly defined schedule buckets). An R-side
  `lapply()` over subjects defeats the entire tensor-native design and must not happen.
- Zero-copy `ndarray` interop with R's column-major matrices is *conditional* on
  dimensions/strides/ownership/layout, not universal — don't assume it, measure it.
- Layout conversion cost must be measured and reported separately in end-to-end
  benchmarks, not folded silently into "Rust core" timings.
