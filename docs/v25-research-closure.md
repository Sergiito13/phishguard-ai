# V25: model research closure

V25 evaluated two alternative numerical model families and an uncertainty
diagnostic. Neither alternative met the predefined acceptance criteria. The
existing reference model (E0) and its operating thresholds are unchanged.
No model promotion, retraining, deployment or new research phase is proposed.

The publishable implementation is the offline grouped split-conformal diagnostic
in `ml/src/grouped_uncertainty.py`. The two rejected candidate recipes,
private experiment runners, detailed comparative results and local artifacts
are deliberately excluded. The code accepts caller-supplied scores, binary
labels and integer group IDs; it does not load a model or access any files.

A separate calibration partition is mandatory. The diagnostic uses class-specific
group maxima and a finite-sample rank; empty and two-label prediction sets are
indeterminate, not correct detections. Report empirical set coverage by row and
group, correct and incorrect singleton counts, and indeterminate counts using
their respective denominators. A diagnostic result does not override the
operational baseline. Class/group coverage guarantees require exchangeable
groups; historical development holdouts and synthetic tests cannot establish
independent generalization under distribution shift.

Synthetic tests: `python -B -m pytest -p no:cacheprovider -q ml/tests/test_grouped_uncertainty.py`.
No dataset, record-level score, operating threshold, fitted model, private
artifact or private experiment history is included. V22.2 independent evaluation
remains pending under its existing admission and separation requirements.
V25 is closed; V26 is not started.
