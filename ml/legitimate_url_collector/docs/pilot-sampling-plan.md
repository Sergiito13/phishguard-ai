# 0.9 pilot sampling plan

**HOLD at 0.8.1.** Initial static review is pinned to local `0a8680b`.
This technical engineering pilot tests offline selection, grouping and
review controls. It cannot establish statistical representativeness,
population rates or release readiness. The [earlier checks](pilot-validation.md)
earn no credit toward this new pilot. All 12 strata start with three groups
outstanding each, 36 overall. Actual eligible supply remains unmeasured.

## Freeze before selection

1. Pre-register one private evaluation purpose, the export and field
   allowlist, source terms, permitted uses, expiry dates and reviewer
   approval. If terms or rights are uncertain, do not acquire. Use only
   authorized offline exports. Never crawl, follow links or run live
   destination checks.
2. Freeze the ordered export list, snapshot dates, private content digests,
   row and field order, source lineage mapping, grouping reference and
   protocol before inspecting outcomes. Count mirrors, syndication and
   derivatives of one origin as one lineage. A destination operator is a
   separate fact. Multiple operators cannot establish source independence.
3. For each exact route independently verify publication and operator,
   corroborate legitimate function from independently originated evidence,
   and assess privacy and affirmative rights separately. A listing or export
   license cannot settle the other questions. Recheck rights for each use,
   including access, evaluation, training, redistribution and model publication.
   The pilot grants no downstream permissions.

## Run two passes

**Convenience screen.** Take the first 100 raw observations overall, or
all if fewer, in frozen export, row and field order. Count repeats and
rejects against the cap. Record parsing losses, duplicates, unknowns and
internal paths to diagnose feasibility. Do not extrapolate or top up this
screen. Restart from the full frozen frame for balanced selection, counting
any overlapping route only once in that pass.

**Balanced pass.** Assign the reviewed primary function using the
[runbook](developer-runbook.md). Visit these strata in order for three
rounds, taking at most one new known group per stratum per round.

| Strata in visit order | Target per stratum |
| --- | ---: |
| `entertainment`, `video`, `news`, `sports` | 3 |
| `ecommerce`, `technology`, `education`, `technical_documentation` | 3 |
| `travel`, `restaurants`, `digital_services`, `government` | 3 |

Assess the entire frozen batch under the controls below before counting.
Preserve all outcomes. Collapse canonical repeats for selection and credit
only the first originating lineage in frozen order. Conflicting functions
become `UNKNOWN`. Conflicting states or groups invalidate the batch.
Only human-reviewed, eligible READY routes with a known category and
verified group can count. READY alone only queues review.

Skip groups already counted anywhere. Prefer the least represented
eligible lineage, then internal paths (path other than empty or root),
then earliest frozen export, row and field position. Skip a lineage
after 18 selections. Leave an empty slot if no candidate qualifies.
Count at most one route per group globally. Require 36 distinct groups,
at least four independent contributing lineages and no single lineage
above half the **actual** selected total. Aim for at least two thirds
internal paths (24 of 36). Quotas never override eligibility.

## Verify the private cross

Follow the [trusted host procedure](developer-runbook.md#reuse-an-existing-receipt-privately).
Verify canonical and group parity against the approved offline reference.
Independently recompute protected inventory, whole candidate batch,
protocol, grouping and rights bindings before and after the cross.
Require unchanged inputs and unchanged protected data, including TRAIN.
Stop on drift, discard results and require a fresh reviewed run.

Require the latest authenticated coverage of all 13 inventories on every
assessment, within the 0–24 hour validity window. Report mutually exclusive
inventory counts for exact-and-group, group quarantine and blocked or
unverified scopes, summing to 13. Missing, stale, unauthenticated, blocked
or inconsistent coverage stops the run. Quarantine can exclude a collision
but supplies no exact coverage. A clear result requires independent
membership and full request checks plus explicit verification of every
required quarantine scope in the same bound per-record decision.

## Measure gaps and decide

Keep screen, full batch and selected counts separate. Record raw rows,
rejects, repeats, unknown group rows, distinct canonical routes by state
and category (including unknown), distinct known groups and largest group
size. For each stratum record selected groups including zeros and the
shortfall from three. Sum deficits, count empty strata and report how many
of 12 reached target. For selected total N, record contributing lineages,
shortfall from four, largest lineage count and excess over floor(N/2),
internal count and shortfall from ceil(2N/3). Floor deficits at zero.
With zero selections report shares as undefined.

Keep detailed counts private until safe disclosure is approved. Release
only approved aggregates. Suppress or combine tiny cells and withhold
totals that allow reconstruction. Never disclose real URLs, domains, keys,
identifiers, private paths, digests or record-level evidence.

The completed static review supports HOLD only. Actual host sign-off is
outstanding. An independent reviewer must record a dated decision on
the pinned candidate after checking parity, unchanged before/after
bindings and protected data, rights, disclosure and measured gaps.
Require demonstrated fail-closed behavior for stale or altered receipts,
missing scopes, mismatched requests, omitted quarantine checks, checker
errors and binding drift. Any unmet target keeps 0.9 held pending review.
Never fill gaps from unrelated sectors. Pre-register any revised frame
before rerunning. A favorable pilot decision still requires the remaining
[release gates](release-readiness.md).
