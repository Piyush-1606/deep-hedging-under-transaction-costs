# Stage 9D provenance reconciliation

This note records the read-only Stage 10 preflight review of the historical
Stage 9D cost-aware training experiment. It does not alter or replace any
Stage 9D result.

## Status-field inconsistency

The completed Stage 9D `experiment_status.json` reports
`test_data_loaded: false`. Inspection found that this field is initialized to
false in the dry-run/status setup, while the status updater changes the phase
and state but does not update `test_data_loaded` when evaluation begins. The
field is therefore stale in the final status record. It must not be read as
evidence that the completed evaluation did not load test data.

This is a bookkeeping defect, not a harmless discrepancy: the saved status
record contradicts the report and evaluation manifest and is not a reliable
record of that lifecycle event.

## Execution order established from the runner

The Stage 9D runner's control flow establishes this order:

1. It loads the Stage 9B training and validation arrays for each seed.
2. It trains the 30 cost-aware candidates and writes their checkpoints.
3. It writes the all-checkpoints-frozen manifest after the required training
   runs have completed.
4. The evaluation path checks that the required frozen checkpoint set is
   present before opening the Stage 9B test archives.
5. It then evaluates the frozen policies and writes evaluation outputs and
   the report.

The training loader reads train and validation arrays only. The runner's code
path therefore supports the conclusion that test arrays were not used for
training or checkpoint selection, and that test evaluation followed the
checkpoint freeze. This conclusion is based on inspected source control flow;
it is not a claim that the stale status field accurately recorded the event.

## Evidence checked

- All 30 current Stage 9D checkpoint and configuration hashes matched their
  respective per-run manifests.
- The frozen-checkpoint manifest records that test data was not opened or
  used at freeze time.
- The Stage 9D evaluation manifest reports 105 evaluation rows and a completed
  report; its listed output hashes matched the corresponding output files.
- The Stage 9B test archives had the expected array shapes, and their array
  fingerprints matched the Stage 9B data-fingerprint records.
- The five Stage 9B frictionless baseline checkpoint/configuration pairs were
  present and matched their seed-specific plan metadata.

These checks establish consistency among the inspected current files and
support the runner's documented sequencing. They do not independently prove
which checkpoint bytes and test-array bytes were consumed by the historical
evaluation process at runtime.

## Remaining provenance limitation

The historical Stage 9D evaluation manifest hashes output files but does not
record the test-array fingerprints or the checkpoint hashes used to produce
each row. Per-run manifests identify the current checkpoint/configuration
files, but the evaluation manifest does not bind those identities to the
evaluation rows. The available records therefore do not provide a complete
cryptographic chain from model and input arrays to each historical metric.

The source-code execution order is evidence about intended and implemented
control flow. It cannot replace missing input/checkpoint hashes in the
historical evaluation manifest, nor establish retrospectively that files were
unchanged at the exact time of that run.

## Preservation

Historical Stage 9D status, manifests, reports, checkpoints, and result files
are preserved unchanged. This reconciliation is a separate audit document;
it does not rewrite the stale status field or amend historical results.
