# Changelog

All notable changes to ConfTM are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-06-12

Reference implementation accompanying the paper.

### Added

- Split-conformal wrapper for any TM-family classifier, with three
  TM-native nonconformity scores, producing prediction sets with
  finite-sample marginal coverage under exchangeability.
- MondrianConfTM: class-conditional calibration for per-class coverage.
- AdaptiveConfTM: online adaptive conformal inference (ACI) that holds
  target coverage under covariate drift (0.900 vs 0.836 static in the
  bundled drift experiment).
- Coverage-guaranteed counterfactual recourse bridging conformal
  prediction with CCTM-style recourse.
- Bundled synthetic medical-risk dataset.
- Four reproducible experiments (coverage, efficiency vs softmax cutoff,
  drift, recourse robustness), about 3 minutes total on a single CPU.
- Figure-generation script, LaTeX paper, 11 unit tests.

### Known limitations (v0.1)

- Guarantee is on the label set, not the argmax.
- Exchangeability assumed; adaptive variant handles drift, not
  adversarial shift.
- Synthetic data only; real-world evaluation is future work.

[0.1.0]: https://github.com/AnwarDebes/ConfTM/releases/tag/v0.1.0
