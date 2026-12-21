# V24 RC1: ordinary-loader E0 gate

Scope: Windows local laboratory, release candidate `7506537`. This is not
evidence of which bytes or configuration are deployed in production.

| Check | Routine tracked package | Archived experimental E0 |
| --- | --- | --- |
| Identity | Exact Git blob match with the authorized routine local file at the RC cut | Different bytes; bare development estimator, not a serving package |
| Model metadata | `0.1.0-experimental`, HistGradientBoostingClassifier, 20 features in the same order as the E0 archive, score not calibrated, not production-ready | No deployed model version in the archive; mathematical input order and decision cutoff are available from the archived manifest and aggregate results |
| Decision cutoff | Different from archived E0 | Archived cutoff remains unchanged; selecting a cutoff on a calibration partition does not probability-calibrate the score |

Routine package metadata was extracted from the verified compressed pickle
metadata opcodes without executing them. Exact equality with the tracked
Git blob and comparison with previously pinned E0 metadata do not establish
live hosting identity. Cutoff values and private pins are not published.

The service's default filename is tracked by this release. Do not write a
private wrapper there in a Git worktree. Preparation copied only the RC
backend and feature source into a private, fresh temporary tree with no
Git metadata. The tests did not alter the original model, repository
artifact, thresholds, production or any protected data.

Two attempts with a 384 MiB worker cap did not pass the available-memory
preflight. A third, bounded to 288 MiB, started with 3427.6 MiB available;
the 3072 MiB Windows reserve and a 3360 MiB three-sample start floor were
retained. It exited with an unclassified lab-runner error. There is no
verified ordinary-loader HTTP result, boot-to-health timing, or ordinary
warm latency from that attempt. Temporary package/source cleanup was
checked; no weights, cutoffs, or production artifacts are committed here.

The prior [in-memory E0 benchmark](v24-rc-e0-loopback.md) remains valid
within its scope. The routine baseline rollback test remains separate.
The gate is still open until a fresh isolated process serves the
unchanged archived estimator through the ordinary loader and matches the
direct frozen E0 output on the same inert examples. No deploy authorized.
