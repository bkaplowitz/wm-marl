# Replay repeatability candidate

The pinned reference remains unchanged. Enable the candidate explicitly with
`--run.replay_stream_mode snapshot_prefetch`. This is a fresh-run ordering fix,
not a change to JEPA, PPO, replay sampling weights, or the training budget.

## Why sampling needs an execution order

The old prefetch thread reads a changing replay buffer. Its world-model batch
can be read before new transitions are inserted, while the independent behavior
batch is read afterward. Replay history write-backs can also overlap the next
read. Seeding the selectors does not determine the buffer contents they observe.

This was observed in the historical-settings repeats of 2s3z seeds 0 and 1:
all 24 first logged world-model losses matched, while the recorded reward mean
of the behavior batch and the PPO updates differed. This localizes a data-path
discrepancy; it does not establish how much of the final win-rate gap it causes.

## Candidate ordering

1. After the first full replay window becomes available, select one complete
   pair of independent world/behavior batches on the collector thread. With the
   current single environment and 256-record windows this happens at record256.
2. Hold that owned batch until the existing training gate at record5000.
3. For each learner call, take the pending batch and synchronously select the
   next pair before the current learner call and its replay write-back.
4. Reports read synchronously with independent report selectors and RNG seeds.

This preserves eager startup and the existing one-batch lag. Both views observe
the same buffer state, but retain their independent sampling distributions.
It deliberately avoids the previous implementation's new behavior of waiting
until record5000 to select the first batch. It specifies one valid old execution
order, not the unknowable historical thread interleavings of every successful run.

Host replay reads are synchronous. JAX transport may remain asynchronous after
the batch has been selected into owned arrays. The additional waiting can affect
throughput, and performance still requires measurement.

## Verification and limits

`tests/test_replay_snapshots.py` exercises real replay, selectors, history
write-back across chunk boundaries, and the deployed JAX transport:

- eager first-window selection and one-batch lag;
- identical batch contents/seeds under extra delays, reports and checkpoint saves;
- equality to the original Prefetch transport with its read order controlled;
- batch fingerprints detect cached-history changes and ignore storage UUIDs.

For bounded run audits, set `--run.replay_trace_batches 16`. The initial host
batches are recorded in `replay_snapshots.jsonl`, with separate hashes for real
data and cached history in each view, plus batch index and acquisition step.
These are content hashes, not UUID-based transition identifiers. No GPU data
round-trip or extra RNG draw is introduced by the trace.

The scheduled GPU comparison uses two identical fresh seed0 runs and fresh
seeds1/2 on 2s3z at50k with final100 evaluation. Seed0 duplicates test execution
repeatability; seeds0/1/2 test performance. A duplicate is not an extra independent
seed when reporting a mean. Matching CPU probes alone is not evidence that
full GPU/SC2 runs reproduce or that win rates improve.

This mode currently requires the local serial collector and dual-view replay
with separate report sampling. It rejects training resumption: selector RNG,
pending replay batch, collector/environment state and stream position are not
fully restored by existing checkpoints. Evaluation of a checkpoint is unaffected.
The legacy mode remains available for the reference and historical comparisons.

## Performance audit, 2026-09-15

The eager paired candidate repeated seed0 exactly through all805 training episode
records, ten curve evaluations and100 final evaluation episodes. However, its
three unique seeds scored60/47/47%, compared with the historical63/69/79%.
It passes that repeatability check but has not met the performance requirement.

The first logged world-model losses and world reward means match the historical
runs. The behavior reward means do not. Reconstructing the first behavior batch
from preserved replay rewards and the actual seeded uniform selector gives a
unique constant-buffer-size match among1..128 eligible starts:

| Historical seed | Eligible starts | Collection record | Logged behavior reward mean |
|---|---:|---:|---:|
|0|7|262|0.0862438753|
|1|4|259|0.0805999264|
|2|4|259|0.1012369916|

These reconstructions also exactly match the logged mean/median/95th-percentile
behavior sample ages over the first48 reads when subsequent batches are read
at5000 and5008. Reward means agree within float32 reduction roundoff. This is
evidence for that historical execution order, not a saved complete batch trace.

The previous candidate samples both first views at256, when there is only one
eligible start. NumPy's integer generator does not consume randomness for
integers(0,1). Thus, the change also shifts the behavior selector's subsequent
random state relative to startup draws with multiple choices. It is not merely
a difference in the first observation window.

The opt-in `snapshot_staggered` recovery experiment reads the first world batch
at the first eligible window, and the first behavior batch when
`run.replay_startup_behavior_min_starts=4`. Both remain owned snapshots until
training begins at5000. Later reads follow the same deterministic one-batch-lag
contract. The rule does not branch on map, reward or seed; it is an explicitly
tested startup contract, not a promoted default or a claim of performance recovery.
Tests verify its batch/seed parity with the actual Prefetch transport constrained
to this ordering, and independence from added delays. The initial GPU trial
repeats seed2 twice against the historical79% result, with entropy0.003 and all
model/loss/optimizer settings unchanged. It must recover performance as well as
repeatability before adoption. The historical seed0 startup differs, so these
two runs alone cannot establish reproduction of the old three-seed mean.
