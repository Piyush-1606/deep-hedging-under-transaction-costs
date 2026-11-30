# Stage 10 evaluation manifest specification

The Stage 10 runner must write a provenance manifest that binds every reported
metric to the exact model, configuration, market scenario, calibration data,
test data, and evaluation outputs used. This is a specification only; it does
not implement the runner or create experiment results.

## Required top-level fields

- `schema_version`: manifest schema identifier.
- `experiment_id` and `created_at_utc`.
- `git_commit`: full commit hash used for the run; also record whether the
  source worktree was clean. If dirty, record a source diff hash or refuse to
  label the run reproducible.
- `code_revision`: hashes of the runner and any source modules that determine
  simulation, features, Greek/grid construction, portfolio accounting,
  checkpoint loading, and metric calculation.
- `stage9d_freeze_manifest`: relative path and SHA-256 of the Stage 9D
  checkpoint-selection/freeze manifest.
- `evaluation_cost_levels`: exact list of epsilon values, with units/convention
  stated as the existing proportional cost rate.
- `status`: current state and append-only transition records.
- `outputs`: relative path, byte size, and SHA-256 for every completed output.

## Scenario record

For every baseline and alternative market scenario, record:

- Stable `scenario_id` and factor changed from baseline.
- Full simulator parameters: `alpha`, `b`, `rho`, `sigma`, `v0`, `s0`,
  maturity `T`, strike/payoff definition, trading-step count, substeps, and
  integral rule.
- Scenario-specific exact premium and the pricing method/code revision used.
- Scenario-specific variance-swap definition, including the parameters used
  in its conditional remaining-integral term.
- Scenario-specific Delta/grid settings, cache identity, bounds, grid shape,
  interpolation choices, and out-of-grid policy.

## Checkpoint and configuration records

For every learned policy and seed, record:

- Policy identifier and seed identity.
- Exact checkpoint relative path, SHA-256, and byte size.
- Exact configuration relative path and SHA-256, plus the parsed configuration
  values relevant to architecture, feature dimensions, instrument dimensions,
  normalization scales, objective, and training assumptions.
- Selected iteration and the checkpoint-selection record.
- A successful strict state-dictionary load confirmation for the expected
  architecture.

No checkpoint may be silently substituted. A hash or configuration mismatch
must fail the run before scenario evaluation.

## Calibration and test data fingerprints

For each scenario, record calibration and test data separately. Each dataset
record must include:

- Dataset role (`calibration` or `test`), scenario ID, seed/stream identity,
  generation configuration, and independent RNG stream metadata.
- Relative archive path and file SHA-256.
- Per-array fingerprints for every consumed array, including array name, shape,
  dtype, byte order, and SHA-256 of canonical contiguous array bytes.
- Path count and date grid.
- Explicit confirmation that calibration arrays were not used for reported
  test metrics and test arrays were not used for grid construction, checkpoint
  selection, or model selection.

Calibration and test streams must be distinct. Within each scenario, all
strategies and checkpoint seeds must use the same test arrays for paired
comparisons.

## Evaluation rows and traceability

Every strategy/scenario/seed/cost-level result row must carry identifiers that
resolve to the exact scenario, checkpoint (or non-learned strategy), config,
calibration fingerprint, test fingerprint, and cost level above. Record the
common test-path identity, payoff/premium identity, trading dates, liquidation
setting, and portfolio-accounting code revision. For fixed policies, record
that positions were generated once and reused unchanged across cost levels.

Record paired-comparison group IDs so each difference can be traced to the
same scenario, seed, and path IDs. Report path-level Monte Carlo uncertainty
separately from across-checkpoint-seed variability.

## Status lifecycle and completion rules

Use explicit transitions with timestamps and atomic status-file replacement
where practical:

`planned` -> `calibration_in_progress` -> `calibration_completed` ->
`evaluation_in_progress` -> `evaluation_completed` -> `reporting_in_progress` ->
`reporting_completed`.

Any active phase may transition to `failed`, with the failing phase, error, and
completed artifact inventory recorded. Recovery must validate existing input
and output hashes before resuming. It must not mark prior incomplete work
complete or silently skip missing results. `evaluation_completed` requires
all expected rows and verified output hashes; `reporting_completed` requires
all required report/plot files and their verified hashes. A run is complete
only at `reporting_completed`.

## Output hash inventory

Hash all configurations, seed metadata, calibration/test archives and array
fingerprints, checkpoint inventory, per-row metrics, aggregate tables, paired
comparisons, plots, and final report. The manifest itself should be written
last (or updated atomically after each lifecycle transition); its final record
must include hashes for every required output other than the manifest's own
final bytes. If a self-hash is desired, store it in a separate detached
checksum file to avoid a recursive hash definition.

This schema is intended to make a reported result traceable from its row back
to the exact checkpoint, configuration, market parameters, data arrays, and
code revision that produced it.
