# Environmental-impact attribution: contract and rollout

This runbook covers model-call attribution (Step 1), the ingestion building
blocks added in Step 2, including opt-in scheduling templates, and the public
response contract, strict account resolution, application adapter and
authenticated endpoint, isolation tests and offline backend readiness checks
added in Step 3, parts 1 through 6.
Scheduled jobs remain disabled/suspended and account-impact reporting remains
disabled by default; no live historical backfill or frontend feature has been
enabled by this implementation.
It is not evidence that privacy approval, live verification or deployment
has occurred.

**Release gate:** the checked-in dev, staging and production Helm values already
enable tracing. There is no attribution-only feature flag. Deploying this code
with tracing enabled can immediately send persistent user IDs to LangSmith;
obtain privacy and environment-owner approval before deployment, not afterward.

## Metadata contract

Inspect the individual completed model run, not only its parent operation.
In its full LangSmith JSON:

| Location | Meaning |
| --- | --- |
| `extra.metadata.principal_kind` | Exactly `account`, `guest` or `unattributed`. |
| `extra.metadata.welearn_user_id` | Existing WeLearn `InferredUser.id`, serialized as a UUID string. Required for account/guest; omitted, not `null`, for unattributed runs. |
| `extra.metadata.ecologits` | Estimated impacts, warnings or an explicit estimation error; never assume a missing estimate means zero. |

Synthetic account metadata (other existing metadata is omitted from this example):

```json
{
  "principal_kind": "account",
  "welearn_user_id": "11111111-2222-4333-8444-555555555555"
}
```

For an unattributed request the attribution fields are only:

```json
{"principal_kind": "unattributed"}
```

There is no unattributed-reason field or reason enum in the trace contract.
Existing prompt, language, operation and other metadata is retained. Chat's
`owner_user_id` still controls checkpoint ownership and must not be used as a
substitute for attribution. Identity is per invocation, not stored on a shared
model instance.

Sources: [typed contract](../src/app/shared/domain/impact_attribution.py),
[read-only resolver](../src/app/user/services/impact_attribution.py),
[EcoLogits instrumentation](../src/app/shared/infra/llm_impact.py).

### Ingestion normalization (Step 2, part 1)

The [ingestion models](../src/app/environmental_impact/domain/models.py) and
[normalizer](../src/app/environmental_impact/services/normalization.py) define a
pure, SDK-independent boundary for the importer. They do not fetch traces,
persist data, aggregate totals or schedule jobs.

The caller supplies trusted `ImpactSource` configuration (project UUID,
environment and tracking start) and an `ImpactRunInput` projection: `id`,
`trace_id`, `project_id`, `run_type`, aware `start_time`/`end_time`, optional
`error`, and `metadata`. The reader explicitly maps the SDK's project and
metadata fields to this projection; legacy full-run JSON stores metadata
under `extra.metadata`. Arbitrary extra input fields are ignored, never retained.

Only completed `llm` runs from the configured project, starting on/after its
tracking start, are accepted. Timestamps are normalized to UTC; naive timestamps
and reversed intervals are rejected. Current Mistral provider metadata
(`ls_provider="mistral"`) and a covered operation marker are required. Parent runs,
BAML/other providers and unknown operations are rejected with a bounded
`ImpactRunRejectedError.code`, not a silent empty result.

Version 1 normalized records preserve source/run/trace identity and operation,
plus:

- Validated `ImpactAttribution`, or `None` with an explicit `missing`/`invalid`
  attribution status. Invalid identity is not changed to a valid unattributed
  identity or recovered from `owner_user_id`. Even a null user-ID key is invalid
  for an explicitly unattributed source trace.
- `energy_kwh`, `gwp_kgco2e` and `water_l` estimates. Each has a status
  (`available`, `missing`, `error`, `invalid`), optional decimal minimum/maximum
  bounds and a bounded issue code when unavailable. Numbers become equal bounds;
  EcoLogits `{min, max}` ranges retain both endpoints. Zero is a valid estimate.
- Warning/error codes only (up to 32 unique codes per list, each at most 64
  lowercase letters/digits/underscore/hyphen characters, starting with a letter).
  Malformed diagnostics are exposed in `diagnostic_issues`; messages are not kept.

Only top-level metrics in exactly `kWh`, `kgCO2eq` and `L` are accepted. There is no
unit conversion, midpoint calculation or addition of usage/embodied breakdowns.
Negative, non-finite, boolean/string, reversed or malformed values are invalid,
not zero. A missing/error metric does not discard other valid metrics. Warnings
and recorded model errors likewise do not erase usable estimates.

The normalized record contains no prompts, outputs, credentials, raw provider
errors, course titles, session references or arbitrary source metadata.
Diagnostics log bounded statuses/codes, not validation inputs or source content.
This boundary validates identity syntax/consistency, not current database
membership; user lookup/deletion handling belongs to the later persistence step.

Run its fixture tests without external calls:

```bash
poetry run pytest src/app/tests/environmental_impact/test_normalization.py -q --no-cov
```

### Scoped LangSmith reader (Step 2, part 3)

The [reader](../src/app/environmental_impact/infra/langsmith_reader.py) exposes
`LangSmithImpactReader.read_window(ImpactReadWindow)` as an async iterator of
`ImpactRunInput`. It only reads traces; it does not persist records, advance a
checkpoint, run at application startup or schedule itself.

The caller must explicitly supply the approved `ImpactSource`, endpoint origin,
read-only API key as `SecretStr`, optional workspace UUID and an aware,
nonempty completion window `[completed_from, completed_before)`. Credentials
and project names are not inferred from tracing settings. The endpoint must
contain no credentials, path beyond `/`, query or fragment; it is canonicalized
to an origin without a trailing slash. Redirects are refused.

```python
async with LangSmithImpactReader(
    source=approved_source,
    endpoint=approved_endpoint,
    api_key=SecretStr(read_only_api_key),
    workspace_id=approved_workspace_id,
) as reader:
    async for run in reader.read_window(window):
        normalized = normalize_impact_run(run, source=approved_source)
        # The synchronization service handles persistence and checkpoints.
```

Queries use the v2 `runs.query` API with a fixed project UUID and `run_type="LLM"`.
Only `ID`, `PROJECT_ID`, `TRACE_ID`, `RUN_TYPE`, `START_TIME`, `END_TIME`, `STATUS`
and `METADATA` are selected. Inputs, outputs, previews, raw errors, events,
attachments, serialized model configuration and token usage are not requested.
The response's `STATUS` becomes a safe `model_error` marker, never a downloaded
provider exception. Metadata is projected to the attribution, operation,
provider and EcoLogits keys used by normalization; it is transient input, not a
payload to persist or log. The normalized record remains the persistence boundary.

The query deliberately does **not** require attribution, EcoLogits metadata, a
successful model call or a successful parent trace. Missing instrumentation
must remain observable. Provider/operation eligibility is checked by normalization,
not hidden in source filters. Returned project IDs and time bounds are checked
again locally; malformed/out-of-scope responses raise, rather than disappear.

Completion windows also need broad **start-time** bounds. Every read covers
model starts from the approved tracking start through `completed_before`,
partitioned into at most 400-day spans to stay below the API's 401-day limit.
This includes long-running calls that began before the completion-window start.
Half-open start filters prevent overlap at partition boundaries. Narrow
incremental completion windows can therefore still require several start-range
queries as tracking history grows.

Pages contain at most 500 records, but there is no total-result or page cap.
Cursors are followed explicitly, including after an empty intermediate page;
the SDK's automatic iterator would stop on such a page. Repeated cursors raise
`pagination_cycle`. Consuming only part of the iterator, or receiving an error
after earlier pages, is **not** successful completion of the window. The
worker leaves its checkpoint unchanged in those cases and safely replays.

Each request has a 30-second timeout and at most three attempts. Connection
failures, timeouts, HTTP 408/409/429 and 5xx responses get exponential backoff
with jitter. `Retry-After` seconds and HTTP dates are respected, and
`x-should-retry: false` stops retries. If the requested wait exceeds 60 seconds,
the read fails rather than retrying early; a later job must retry.
Authentication/permission/configuration errors, redirects and malformed
responses fail immediately. A failed query never becomes an empty successful
result. Exceptions/logs expose bounded `ImpactReadError.code` values, not
response bodies, metadata, keys or cursors. Do not enable SDK HTTP debug logging
in production: that separate logging layer can include response content.

The adapter isolates LangSmith's **bundled v2 async client** inside `infra`.
Unlike the high-level facade, it exposes strict response validation and retry
controls and lets this reader own/close the actual async HTTP client. SDK
automatic retries are disabled so retries cannot multiply. This is an internal
SDK surface: the fixture tests exercise the real installed SDK through
`httpx.MockTransport`, including cursor and response-format behavior.
The manifest now requires `langsmith>=0.10.15,<0.11`; the locked/tested SDK remains
`0.10.18`. Self-hosted LangSmith must be at least `0.16`; there is no fallback
to deprecated `list_runs`.

Run the reader and normalization fixtures without contacting LangSmith:

```bash
poetry run pytest src/app/tests/environmental_impact -q --no-cov
```

### Resumable synchronization (Step 2, part 4)

The [service](../src/app/environmental_impact/services/synchronization.py) and
[PostgreSQL store](../src/app/environmental_impact/infra/impact_store.py) consume
the entire reader window in batches of 500 (configurable from 1 to 1000).
One ledger row represents one model-run UUID, including distinct retry runs;
replays update a row, never add its impacts a second time. Corrected available
bounds replace previous bounds, retaining decimal precision and the original
`first_ingested_at`; every replay explicitly refreshes `last_ingested_at`.

The first incremental window starts at the approved tracking start. Subsequent
windows start at `max(tracking_start, processed_through - 15 minutes)`, with a
fixed exclusive end of job start minus two minutes. These defaults allow for
ordinary delivery lag, **not** unlimited historical corrections. The checkpoint
advances only after the iterator ends and every batch commits. Earlier committed
batches survive a failure and are safe to replay. An empty successful read records
progress, not proof of zero cost; an identical boundary returns `no_work` without
refreshing success timestamps. Naive or backward clock boundaries fail.

Each environment is protected by a PostgreSQL session advisory lock held on one
connection across the short batch transactions. A concurrent worker exits with
`source_locked` without changing the active worker's status. No transaction
remains open while awaiting LangSmith. The worker connection explicitly uses
READ COMMITTED transactions, including when a caller's engine defaults to
autocommit. **Use a direct connection or session
pooling, never transaction-mode PgBouncer**: session locks require a stable
PostgreSQL backend. A lost connection is never replaced just to record failure
without the lock.

The worker reflects migrated tables with SQLAlchemy Core because the API's
currently pinned database package does not export the new ORM models. It creates
no application tables and adds no dependency. Deploy database migration `1_7_0`
first; missing tables/required columns fail as `schema_unavailable`.
The job role needs schema/table inspection, SELECT on `inferred_user`, the
UPDATE privilege required for `FOR KEY SHARE`, and SELECT/INSERT/UPDATE on both
impact tables. It needs no user creation/deletion permission.
The endpoint/project/environment binding and tracking start must exactly match
the existing source state; changing configuration does not relabel old rows.
One endpoint/project pair cannot be assigned to two environments.

Identity and correction rules:

- Resolve only existing users, locking them before ledger rows to avoid a
  deletion race. Never create a user. Keep account, guest and unattributed
  histories separate; do not promote historical guest runs.
- Unknown users retain estimates and principal kind with a null DB link.
  Deletion clears the link through `ON DELETE SET NULL`; neither previously
  unknown nor deleted links are automatically restored on replay. No separate
  original UUID or UUID hash is retained. Once unlinked, only the retained
  principal kind, not the erased original UUID, can be compared on replay.
- Missing/invalid attribution and unavailable estimates can become valid.
  A change to valid principal kind/linked UUID, incompatible run provenance,
  normalization-version downgrade, or loss of an available metric fails the
  **whole window**, preserving the previous row and checkpoint. The current
  batch rolls back; earlier committed batches remain. There is no force-overwrite
  switch: investigate/correct the source and retry through an approved process.
- Unsupported provider/operation exclusions are counted and logged. Malformed,
  incomplete or otherwise rejected in-scope runs fail the window, not disappear
  as successful ingestion. A previously accepted run becoming unsupported also
  fails. Missing attribution/metrics remain explicit ledger statuses.

The [one-shot command](../src/app/environmental_impact/sync.py) owns and closes
its reader and SQLAlchemy engine. Run it from the API repository, injecting
`IMPACT_DATABASE_URL` and `IMPACT_LANGSMITH_API_KEY` from the approved secret
manager. The database URL accepts `postgresql://` or `postgresql+psycopg://`;
both use the installed psycopg 3 driver. Use a project-scoped read-only
LangSmith key, not the tracing write key. No secrets belong in arguments,
shell history or checked-in configuration.

```bash
poetry run python -m src.app.environmental_impact.sync \
  --environment staging \
  --endpoint https://eu.api.smith.langchain.com \
  --project-id 11111111-2222-4333-8444-555555555555 \
  --tracking-start 2026-12-01T00:00:00Z
```

Replace the example UUID and timestamp with the approved source and cutoff.
Optional flags: `--workspace-id`, `--overlap-minutes`, `--settlement-minutes`,
`--batch-size`. The worker deliberately disables `.env` loading and does not
instantiate application Settings or infer credentials/project from tracing.
Do not enable SDK/SQL debug logging. Standard output contains a JSON result with
window, checkpoint and fetched/inserted/updated/unchanged/rejected/unlinked
counters; `unlinked` counts account/guest observations with no DB link and may
overlap the write counters. These are per-attempt observations, not distinct-user
counts or cost totals. Logs on failure include counters for committed batches,
not rolled-back writes. Standard error reports bounded failure codes; exit 75
means lock contention, 1 means another failure, 2 means invalid argparse syntax.
`--help` requires no credentials or connections.

For deeper reconciliation, run the same command with `--reconcile-days 7` to
re-read the last seven days ending at the committed incremental checkpoint,
clamped to coverage start. Alternatively pass both `--reconcile-from` and
`--reconcile-before` as aware timestamps for an explicit historical half-open
window within committed coverage. These modes are mutually exclusive and require
an initial successful incremental sync. Only a completely successful historical
window updates `reconciled_from`/`reconciled_through`; reconciliation never
advances `processed_through`. `last_success_at` describes the latest successful
job of either mode, not the age of the incremental boundary. Retention gaps and
corrections older than the reconciliation window still require an approved
historical run and retained LangSmith traces.

Read/normalization/database failures and cancellation before window completion
preserve the prior checkpoint and success timestamp. If failure status cannot be saved, the job
still fails and logs `impact_sync_failure_state_unavailable`; status may remain
`running`. Unexpected process death can likewise leave `running`; the session
lock is released when its PostgreSQL connection dies, allowing safe replay.
If unlocking fails after successful ingestion, the connection is invalidated and
the command reports `lock_release_failed`; already committed progress is retained.
The ledger can contain partial, already committed progress beyond the checkpoint;
do not expose it as a complete cumulative total without the coverage state.
Scheduling and bounded job retries are defined below. Alert routing and
production enablement require operator approval; the frontend is a later step.
This command is not registered at FastAPI startup.

The synchronization tests require an explicitly configured disposable PostgreSQL
server (`WELEARN_TEST_POSTGRES_URL`, with CREATEDB). Each test creates and removes
its own UUID-named database; application DB settings and `.env` are never used as
the test database destination. CI provides PostgreSQL 16 so these checks run,
not skip. Without that explicit variable, PostgreSQL tests skip, while command,
reader and normalization fixtures remain offline.
The [SQL fixture](../src/app/tests/environmental_impact/fixtures/impact_schema_1_7_0.sql)
is frozen PostgreSQL DDL generated from `welearn-database` migration `1_7_0`, not a
runtime ORM model. Before refreshing it, generate only `upgrade()` through
Alembic `MigrationContext.configure(dialect_name="postgresql", opts={"as_sql":
True, "output_buffer": output})` and `Operations.context(context)`, without
running the database package's `env.py`; compare output ignoring trailing
whitespace. Its parity with the canonical migration was verified locally.

### Account totals and coverage (Step 2, part 5)

The internal
[totals service](../src/app/environmental_impact/services/totals.py) exposes
`get_account_impact_totals_sync(engine, user_id, environment=..., as_of=...)`.
Supply an existing SQLAlchemy engine, the **server-resolved WeLearn user UUID**
(not a Keycloak UUID or client-supplied identity), and a trusted server
environment. `as_of` is an optional aware clock override; normal calls use UTC
now. This function does not authenticate or authorize access. Step 3 must resolve
the current account and call this synchronous function off the ASGI event loop,
for example through the existing threadpool pattern. No HTTP endpoint is added
here, and no LangSmith client or application Settings is instantiated.

The [query](../src/app/environmental_impact/infra/totals_queries.py) uses the
canonical source state for exactly that environment, never a sum across projects
or environments. Source state, account aggregates and the unallocated-activity
flag are selected in **one SQL statement** under a read-only transaction. It
does not acquire the worker's advisory lock, initialize source state, create
users, or write tables. Schema reflection is shared with the worker; migration
`1_7_0` remains required. A read role only needs inspection/SELECT access to the
two impact tables, not the worker's user-row locking permissions.

Personal totals include only rows with all of:

- The selected source, `attribution_status="valid"`,
  `principal_kind="account"` and the resolved, non-null user link.
- A model start on/after `coverage_started_at`.
- A completion strictly before `processed_through`.

Guest history is excluded even when login retained the same WeLearn UUID.
Unattributed, missing/invalid identity and unknown/deleted user links never
contribute to personal totals. Committed batches beyond an unchanged checkpoint
are excluded until the full incremental window succeeds. Corrections to older
rows can already be visible during an ongoing/failed attempt; the ledger is not
a versioned snapshot of every earlier import. Review the attempt outcome and
reconciliation interval alongside the totals.

The [typed result](../src/app/environmental_impact/domain/totals.py) distinguishes:

| `status` | Meaning |
| --- | --- |
| `unavailable` | Source state does not exist (`source_not_initialized`), or no window has ever succeeded (`sync_never_succeeded`). `totals`, `partial`, lag and unallocated-activity flag are `null`, not zero/false. Existing attempt metadata is retained when available. |
| `no_recorded_usage` | A window succeeded, but no eligible account runs were recorded in its covered interval. The observed count is zero; metric bounds remain `null`, not fabricated zero estimates. This does not prove there was no untraced/guest activity. |
| `recorded_usage` | Eligible account runs exist. Known metric bounds and quality counts are available, even if some or all estimates are missing. |

`totals.observed_run_count` counts model runs, including separate retries and
recorded model errors with usable estimates, not requests or parent traces.
For each of `energy_kwh`, `gwp_kgco2e`, and `water_l`, the result contains:

- Decimal `bounds.minimum`/`bounds.maximum`, summing only available estimates.
  The names fix the canonical units; these ranges are **not statistical
  confidence intervals**. JSON preserves decimals as strings.
- `contributing_run_count`, `missing_run_count`, `error_run_count`,
  `invalid_run_count`, and their derived `unavailable_run_count`.
- `bounds=null` when there are no contributing estimates. An available estimate
  of zero instead has zero bounds and a positive contributing count.

Replays do not increase counts/totals; corrections replace earlier contributions.
PostgreSQL sums unrestricted NUMERIC values, avoiding Python float conversion or
decimal-context rounding of mixed-magnitude values. Metrics are independent:
one invalid metric does not discard another available metric from the same run.
`partial=true` means at least one recorded eligible run lacks at least one
metric. `partial=false` means the estimates cover those **recorded runs only**;
it is not a claim that all application activity was traced or allocated.

`coverage` includes tracking start, processed-through boundary, last success,
last attempt/outcome, bounded failure code and the last fully reconciled interval.
These timestamps are not interchangeable. `freshness` is:

- `unavailable` before any successful incremental window.
- `stale` when checkpoint lag exceeds **15 minutes**, the latest attempt failed,
  or the checkpoint is ahead of the query clock (negative `sync_lag_seconds`).
- `fresh` otherwise; an ongoing job does not itself make recent coverage stale.

Exactly fifteen minutes remains fresh. A recent reconciliation success cannot
hide an old incremental checkpoint. Failed/stale jobs retain known totals and
their explicit freshness warning; they never become an empty successful zero.
Missing schema, database failures and invalid configuration raise a bounded
`ImpactQueryError` instead of being reported as uninitialized/no usage.

`has_unallocated_runs` reports whether **any source-wide covered activity** has
unattributed/invalid/missing attribution or a cleared/unresolved user link. It
does not allocate that activity to this account, disclose other users' IDs/counts,
or change this account's observed count/metric-partial flag. Linked guest history
is separately excluded by policy. The source-wide existence check may scan
covered source rows; monitor query latency and assess indexing in rollout.

Continue describing these values as estimates **since tracking began**, with
the processed-through timestamp and coverage limitations, not full environmental
cost since account creation. The internal result is ready for Step 3's
authenticated endpoint; it is not yet a browser-facing response contract.

The focused [PostgreSQL tests](../src/app/tests/environmental_impact/test_totals.py)
reuse the isolated disposable-database fixture and exercise exact mixed-magnitude
sums, quality counts, identity/source isolation, checkpoint bounds, read-only
snapshot consistency, correction replay, deleted links and freshness states.
With `WELEARN_TEST_POSTGRES_URL` explicitly set to a disposable server, run:

```bash
poetry run pytest src/app/tests/environmental_impact -q --no-cov
```

### Scheduling and operational rollout (Step 2, part 6)

The [worker template](../k8s/welearn-api/templates/impact-sync.yaml) adds two
independent CronJobs using the **same API image/revision**, not a scheduler in
each web replica. [Default values](../k8s/welearn-api/values.yaml) set
`impactSync.enabled=false` and `impactSync.suspend=true`. No checked-in
environment overlay enables either job. Setting `enabled=true` renders the
jobs **still suspended** until a separately reviewed `suspend=false` change.
The [values schema](../k8s/welearn-api/values.schema.json) rejects invalid flag
types, missing source configuration, malformed UUIDs, credential-bearing
endpoints and naive tracking timestamps before rendering.

| Job | UTC schedule | Scope | Maximum job lifetime |
| --- | --- | --- | --- |
| `<fullName>-impact-incremental` | Every five minutes | Two-minute settlement, fifteen-minute overlap | 900 seconds |
| `<fullName>-impact-reconciliation` | Daily at 03:17 | Previous seven days ending at the committed checkpoint | 3600 seconds |

Both use `concurrencyPolicy: Forbid`, `restartPolicy: Never`, a five-minute
missed-start deadline and **two Job retries** (normally three failed attempts;
infrastructure replacement can create additional Pods within the job deadline).
The reader still performs its own bounded request retries. Forbid applies
within each CronJob, not across the two jobs or manually created Jobs; the
existing PostgreSQL advisory lock provides cross-job exclusion. Lock contention
exits 75 and is retried within the same limits, not treated as an empty success.
A long reconciliation can delay incremental progress past the fifteen-minute
freshness threshold; monitor and tune the schedules/runtime after the pilot.
No older-period reconciliation is scheduled automatically.

The job command overrides the image's web/secrets entrypoint and directly runs
the one-shot Python module. It receives **only** two credential keys from the
externally provisioned `impactSync.secretName` Secret:
`IMPACT_DATABASE_URL` and `IMPACT_LANGSMITH_API_KEY`. The chart does not create
this Secret or reuse the API's general configuration/secrets. Source environment,
endpoint, project UUID and tracking start must all be explicitly approved and
supplied under `impactSync.source`; optional workspace ID is supported.
Secrets must never be embedded in source values or command arguments.

Worker Pods have separate labels so the API Service and API-specific scheduling
rules do not select them. They run as UID/GID 1000, with a read-only root
filesystem, no service-account token, no capabilities, no API probes, no model
share and no web-secret volumes. Worker ingress is denied. Egress is **not**
restricted by this chart's worker policy: the namespace/network owner must
approve DNS, the database destination and the selected LangSmith HTTPS origin,
including any stricter namespace-wide policy. Tracing is explicitly disabled in
worker environment variables. Resource requests/limits are separate from the
web server and must be measured in the approved pilot.

#### Visibility and incident handling

Successful CLI JSON now also includes `environment`, `reported_at`,
`last_success_at` and completion-time `sync_lag_seconds`. Per-attempt counters
include fetched/inserted/updated/unchanged/rejected/unlinked, explicit
unattributed/missing-attribution/invalid-attribution observations, and independent
available/missing/error/invalid counts for each metric. Only committed batch
observations contribute to write/quality counts, including on failure.
Replayed rows are observations again, **not additional lifetime calls**.
Never use these overlapping attempt counters as distinct ledger totals or as
personal cost totals.

Collect stdout JSON and bounded stderr diagnostics in the approved log sink,
grouped only by environment, mode, operation/status where appropriate and failure
code. Do not label or index monitoring series by user/run/trace/session UUID,
tokens or source contents. SDK HTTP/SQL debug logging must remain disabled.
Authentication/permission/rate-limit failures retain their bounded reader codes.
SIGTERM requests cooperative cancellation, closes owned resources and returns
130 with `cancelled`; cancellation is processed at an await boundary. Kubernetes
allows thirty seconds of termination grace. Force-kill, unavailable DB, or death
while a synchronous batch is executing can leave `running`; do not infer an
active worker from that field alone. Cleanup failure/termination **after** a
completed commit can report failure with progress already advanced: replay,
never reset the checkpoint.

The [read-only operations queries](../scripts/impact-sync-status.sql) provide:

1. Cheap source health: always one row for the requested environment, explicit
   missing/uninitialized state, checkpoint lag, last success/attempt/failure,
   reconciliation lag and whether the last interval covered seven days (clamped
   to tracking start).
2. A lower-frequency durable census of covered ledger rows and missing/error/
   invalid estimates and attribution, without outputting any user/run UUID.
   Before first success, it returns no census rows, not a zero-success summary.

Run them through an approved read-only connection and secret mechanism:

```bash
psql --set=ON_ERROR_STOP=1 --set=environment=staging \
  --file=scripts/impact-sync-status.sql
```

Attach these checks to the existing monitoring/alerting system **before**
unsuspending production. This repository does not provision an alert receiver
or assert that a dashboard/scraper exists:

- Alert on a missing expected source, never-successful source after bootstrap,
  a failed latest attempt, negative checkpoint lag, or lag over fifteen minutes.
  Reconciliation success must not mask stale incremental progress.
- Alert on missing/incomplete seven-day reconciliation or an endpoint older
  than twenty-six hours after the initial bootstrap. A narrow manual interval
  does not satisfy the seven-day check. If changing `reconciliation.days`,
  review this check and the retention policy together.
- Route failed/deadline-exceeded/OOM Jobs to the job owner, and investigate
  sustained lock contention. Do not solve it by removing the advisory lock.
- Establish pilot quality-rate baselines before enabling alerts for increasing
  unattributed, missing, invalid or estimation-error shares. Empty denominators
  mean **no data**, not perfect coverage. Use the durable census for distinct
  model-run denominators, not overlapping job observations.

| Failure | Operator response |
| --- | --- |
| Authentication/permission/configuration | Suspend jobs, verify approved endpoint/project/workspace and read-key access; rotate the job-only Secret through the secret manager. Do not fall back to another project or tracing key. |
| Rate limit/transient source failure | Let bounded retries finish; review provider guidance, schedule and source retention. A failed query must not advance coverage. |
| Schema or DB access | Confirm migration `1_7_0`, job-role privileges and direct/session-pool connectivity; never use transaction pooling for the worker. |
| Attribution/provenance conflict or disappearing estimate | Stop promotion and investigate/correct the source through the approved procedure. Never force-overwrite contributions, relabel the source, or delete known rows to make the job pass. |
| Deadline/OOM/repeated backlog | Inspect job duration, batch size and memory; approve adjusted resource/deadline values or an isolated longer bootstrap. Repeating an oversized window can otherwise time out at the same point indefinitely. |

#### Release gates and staged enablement

No cluster, live LangSmith project or application database was modified by these
changes. Keep the following unchecked in the release record until evidenced:

- [ ] Privacy/environment owner approves the exact project, endpoint, workspace,
  tracking start, retention, Secret and image revision; synthetic staging traffic
  is isolated from real users and mirrored projects.
- [ ] Database owner deploys migration `1_7_0`, verifies deletion behavior and
  grants least privilege. Use a direct/session-pooled psycopg URL and a
  project-scoped read-only LangSmith key.
- [ ] Render the **full chart**, including its existing private `common`
  dependency, in the approved release environment and validate cluster admission.
  The cluster must support `batch/v1` CronJobs and `.spec.timeZone` (Kubernetes
  1.27+). Verify image pull access, UID 1000/read-only filesystem compatibility,
  namespace egress, resource budget and log collection.
- [ ] Configure source/Secret values with `enabled=true`, **keep
  `suspend=true`**, and review the rendered command, immutable image revision,
  namespace and source binding before any execution.
- [ ] Create one explicitly approved manual staging Job from the incremental
  CronJob while both schedules remain suspended. Allow an appropriately reviewed
  bootstrap deadline for retained history; manual Jobs are still source-locked.
- [ ] Verify reception and account/guest/unattributed metadata on synthetic
  covered model calls. Compare distinct run IDs in restricted evidence with the
  ledger and per-account internal totals, checking ranges and unavailable
  metrics. Do not publish IDs or trace exports in the release record.
- [ ] Repeat/replay ingestion without increased durable counts, simulate a
  partial-window source outage, retry safely, and verify late completion/metadata
  recovery with the daily reconciliation command. Confirm source/account
  isolation, no guest promotion and no deleted-user relinking.
- [ ] Wire and exercise alerts, including failed source access, fifteen-minute
  staleness and missing/incomplete reconciliation. Record the owner and
  escalation route; no monitoring labels may contain personal identifiers.
- [ ] Observe staging at the five-minute/daily cadence, measure timing/memory/
  query load and tune only reviewed operational values. Then separately approve
  production source/Secret values and unsuspension.

Suspend **both** CronJobs to stop new scheduled work. Suspension does not stop
already running Jobs; inspect and stop only explicitly identified worker Jobs
through the approved process. Preserve the ledger and source state, revert only
to a compatible image if required, and record the coverage gap. On resumption,
use replay/reconciliation within source retention; do not clear checkpoints or
guess historical ownership. Disabling these workers does not disable the API's
separate tracing instrumentation or erase existing remote traces.

#### Offline verification

CI installs pinned Helm `v3.20.2` and requires render checks, alongside the
existing PostgreSQL 16 integration suite. The Helm tests render the **exact
worker template, schema and actual base/environment values** in an isolated
chart without downloading the unrelated private web-chart dependency. They
verify all checked-in environments stay disabled, enabled jobs remain suspended,
invalid source/flag types fail, images/credentials are isolated, schedules and
runtime bounds are correct, and explicit unsuspension/workspace overrides work.
This is not a claim that the full private chart or a live cluster was validated.

The operations tests validate committed observation counters versus durable
census counts and unavailable source health on PostgreSQL. Signal tests exercise
real SIGTERM in a disposable subprocess. Existing normalization, SDK pagination,
retry, replay, correction, user-deletion, totals and freshness checks remain part
of the same suite. Set `HELM_BINARY` if Helm is session-local and
`WELEARN_TEST_POSTGRES_URL` to an explicitly disposable server, then run:

```bash
poetry run pytest src/app/tests/environmental_impact -q --no-cov
```

Production Step 2 acceptance requires the approved live pilot, enabled scheduling
and exercised monitoring above, not merely these offline tests. The opt-in
endpoint described below does not remove these release gates; the frontend
remains unimplemented.

### Public account-impact response contract (Step 3, part 1)

The [public models](../src/app/environmental_impact/domain/responses.py) define
`AccountImpactResponse` for the authenticated endpoint.
`AccountImpactResponse.from_result(result)` explicitly projects the internal
totals result; never return `AccountImpactResult` directly to the browser.
This projection does not authenticate, resolve an account or query a database.
The endpoint added in part 4 references it in the committed OpenAPI schema.

The public fields are:

| Field | Contract |
| --- | --- |
| `status` | `unavailable`, `no_recorded_usage`, or `recorded_usage`, preserving the internal service's distinctions. |
| `coverage` | `null` without source state; otherwise only `coverage_started_at`, nullable `processed_through`, and nullable `last_success_at`, all aware UTC timestamps. |
| `totals` | `null` when unavailable; otherwise the account's observed model-run count and independent energy (`kWh`), emissions (`kgCO2eq`) and water (`L`) aggregates. |
| `freshness` | `unavailable`, `fresh`, or `stale`, as determined by the totals service, independently of estimate partialness. |
| `partial` | `null` when unavailable; otherwise whether any recorded eligible run lacks any metric estimate. |

The response reuses the validated `AccountImpactTotals`, `MetricTotal` and
`ImpactBounds` records rather than recalculating aggregates or quality counts.
Each metric exposes nullable minimum/maximum bounds and its own contributing,
missing, error, invalid and derived unavailable-run counts. Bounds serialize as
decimal **strings**, preserving tiny values, exact zero and distinct range
endpoints. Empty recorded usage has count zero but null bounds; recorded calls
with missing estimates have positive unavailable counts, not fabricated zeros.
Ranges are not statistical confidence intervals.

The projection excludes internal unavailable reasons, sync lag, attempt/outcome
and failure details, reconciliation intervals and the source-wide
`has_unallocated_runs` flag. There are no account/run/trace IDs, source locations
or credentials in the public contract. Public root and coverage models reject
extra fields. These exclusions also apply to the serialization JSON schema.

Continue describing these as estimated AI impacts **since tracking began**,
not since account creation. `partial=false` only covers recorded eligible
account calls; it does not include guest or uninstrumented activity.
`processed_through` is the covered completion-time boundary; a newer
`last_success_at` may only describe reconciliation and must not hide stale
incremental coverage. Known estimates can be both stale and partial.

The [contract tests](../src/app/tests/environmental_impact/test_responses.py)
exercise exact JSON fields, serialization-schema decimal types, excluded
operational/global fields, all availability states and independent
freshness/partialness without PostgreSQL or LangSmith:

```bash
poetry run pytest src/app/tests/environmental_impact/test_responses.py -q --no-cov
```

### Strict existing-account resolution (Step 3, part 2)

The [account service](../src/app/user/services/account.py) adds
`require_existing_account_user_id(request)` for the totals endpoint.
It always requires a Keycloak bearer token, even with
`GUEST_RESTRICTIONS_ENABLED=false`. The older flag-dependent `require_account`
dependency and existing routes retain their current behavior.

The dependency reuses `verify_account_token`, including signature/issuer/expiry
verification and the existing limited-access policy. Missing or malformed bearer
credentials return `401 ACCOUNT_REQUIRED`; a token rejected by verification
keeps the existing invalid-token `401`. Keycloak unavailability/configuration
errors remain `503`, and expired limited access remains `403 ACCESS_EXPIRED`.
Expired access is checked before any WeLearn identity lookup.

After verification, it calls the existing SELECT-only
`get_keycloak_user_and_session_sync(account.keycloak_id, None)` off the event
loop. It returns the existing **WeLearn UUID**, not the Keycloak UUID. Cookies,
session headers, query parameters and supplied user IDs never choose ownership.
No guest fallback, user creation/linking, session renewal or login-event write
occurs. A valid but unlinked or deleted account raises the bounded
`404 ACCOUNT_NOT_LINKED` domain error, handled by the existing error handler,
not zero usage or a `401` that would cause the client to log out.

Database failures propagate to the existing sanitized database handlers:
connection errors produce `503 DATABASE_UNAVAILABLE`, other DBAPI failures
produce `500 DATABASE_ERROR`. They are not converted into an unknown account or
an empty total, and database exception text is not sent to clients.

Read-only refers to WeLearn identity resolution. The reused access policy may
still initialize a limited account's end-date attribute in Keycloak on first
login; this existing authorization behavior is unchanged.

The [account tests](../src/app/tests/user/test_account.py) cover mandatory bearer
authentication under either guest flag, verification/access failures, off-loop
blocking calls, and database-error propagation. SQLite-backed tests exercise
real account lookup against other-account/guest sessions and verify that
unlinked accounts are not created or linked.
Part 2 only adds the dependency; the route is described in part 4 below.

```bash
poetry run pytest src/app/tests/user/test_account.py -q --no-cov
```

### Application configuration and query adapter (Step 3, part 3)

The [application adapter](../src/app/environmental_impact/services/account_impact.py)
exposes `await get_account_impact_response(user_id)`. Supply the WeLearn UUID
returned by the strict existing-account dependency, never an identity from
request parameters. The adapter does not authorize its caller; its HTTP route
first enforces the dependency from part 2.

The [Settings](../src/app/core/config.py) fields are:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ENVIRONMENTAL_IMPACT_ENABLED` | `false` | Allow account-impact reads through the application adapter. Does not enable ingestion, tracing or a frontend feature. |
| `IMPACT_SOURCE_ENVIRONMENT` | Unset (`None`) | Exact, case-sensitive worker/ledger environment. Required when the flag is true; never inferred from `ENV`, the LangSmith project or client input. |

When supplied, the source name must contain 1-64 ASCII letters, digits,
underscores or hyphens. Settings and ingestion reuse the
[shared environment type](../src/app/shared/domain/impact_environment.py);
the existing ingestion import remains available. Enabled reporting without an
explicit source fails Settings validation before serving requests. This is a
field-level validation error, not a dump of all application settings.
The [base Helm values](../k8s/welearn-api/values.yaml) explicitly keep the new
flag false in all checked-in environments. No source name or worker credentials
are added to the web configuration.

Disabled adapter calls raise the bounded `EnvironmentalImpactDisabledError`
(`503 ENVIRONMENTAL_IMPACT_DISABLED` under the existing domain-error handler)
before initializing the database or querying totals. If Settings validation
was bypassed and the enabled adapter receives no source, it logs only
`invalid_configuration` and raises `ImpactQueryError`.

The adapter acquires the existing application `WL_SQL().engine` and calls the
internal totals service in a single threadpool task, including lazy engine
initialization. It neither creates per-request engines nor disposes the
application-owned engine. Existing `PG_*` settings select the database;
no separate `IMPACT_DATABASE_URL`, LangSmith key or live source call is needed.
The API database role needs schema inspection and SELECT access to the migrated
impact tables. No worker advisory lock or ingestion permission is required.

The result passes through the explicit public projection from part 1, preserving
unavailable, no-usage and known-estimate states, decimal strings, partialness and
freshness while omitting internal fields. Query failures propagate as bounded
`ImpactQueryError` values, never an empty/unavailable success fallback; the endpoint
maps them to a generic `503` as described in part 4. The synchronous totals service stays
independent of application configuration and engine ownership.

The [configuration tests](../src/app/tests/core/test_config.py) and
[adapter tests](../src/app/tests/environmental_impact/test_account_impact.py)
cover opt-in configuration, explicit source selection, off-loop engine/query
execution, engine reuse, disabled/misconfigured reads and error propagation:

```bash
poetry run pytest src/app/tests/core/test_config.py src/app/tests/environmental_impact/test_account_impact.py -q --no-cov
```

Part 3 adds the runtime binding; part 4 adds the route below. No migration or
live activation is performed. Ingestion jobs remain independently
disabled/suspended by default.

### Authenticated account-impact endpoint (Step 3, part 4)

The [user router](../src/app/user/api/router.py) exposes:

```text
GET /api/v1/user/environmental-impact
X-API-Key: <application API key>
Authorization: Bearer <Keycloak access token>
```

The prefix follows `API_V1_STR`. The route always verifies the bearer account
and resolves its existing WeLearn UUID before invoking the application adapter,
even when guest restrictions or impact reporting are disabled. Cookies and
client-supplied identity/source parameters cannot select ownership. No users,
sessions or login events are created, and no LangSmith call is made.
The existing limited-access policy, including its first-login Keycloak
bookkeeping described in part 2, remains unchanged.

| HTTP status | Meaning |
| --- | --- |
| `200` | A successful ledger read, including explicit `unavailable`, `no_recorded_usage`, or `recorded_usage` data states. Known stale/partial estimates remain available. |
| `401` | Missing bearer token (`ACCOUNT_REQUIRED`), invalid/expired bearer token, or invalid application API key. |
| `403` | Missing application API key, or expired limited account access (`ACCESS_EXPIRED`). |
| `404` | Verified account has no existing WeLearn link (`ACCOUNT_NOT_LINKED`). |
| `503` | Linked-account reporting is disabled (`ENVIRONMENTAL_IMPACT_DISABLED`), or a totals/configuration/schema read fails (`ENVIRONMENTAL_IMPACT_UNAVAILABLE`). Existing Keycloak and identity-database unavailability responses also remain `503`. |
| `500` | Existing identity database programming errors (`DATABASE_ERROR`) or unexpected internal failures; never an empty total. |

`ImpactQueryError` codes are logged as bounded diagnostic codes but never
returned to the browser. The route translates them into
`EnvironmentalImpactUnavailableError`, handled by the existing domain-error
handler. The generic public message does not expose database, schema, source
or persisted-data details. Genuine source-not-initialized data is a typed
`200 unavailable`; a failed query is a non-success response.

The [no-store middleware](../src/app/shared/api/no_store.py) sets
`Cache-Control: private, no-store` on all matched endpoint responses, including
authentication, unlinked-account, disabled, database and unexpected errors.
It wraps the existing unexpected-error handler, matches the registered route
path rather than a proxy's URL prefix, and leaves unrelated routes unchanged.
Setting a header only in the successful route handler would not protect
exception responses, especially cacheable `404` results.

The committed [OpenAPI contract](../openapi.json) includes the response model,
decimal-string bounds, authentication requirements in the route description,
documented error bodies/statuses and the success cache header. No user UUID or
environment request parameter is declared. Regenerate through the existing
OpenAPI exporter whenever this contract changes.

The [route tests](../src/app/tests/environmental_impact/test_impact_api.py) run
the real authentication dependency, application adapter, projection and error
handlers against mocked token verification/database boundaries. They cover
account/source selection, decimal ranges, unavailable/no-usage/stale/partial
states, bounded errors and no-store behavior, including a proxy root path.
They do not access live Keycloak, LangSmith or an application database.

```bash
poetry run pytest src/app/tests/environmental_impact/test_impact_api.py src/app/tests/shared/test_openapi_contract.py -q --no-cov
```

Reporting remains disabled in all checked-in environments. Enable only after
the approved source, migration, API read permissions and ingestion pilot are
verified; adding this route neither activates ingestion nor exposes a frontend
feature.

### Account isolation and response semantics (Step 3, part 5)

The [route tests](../src/app/tests/environmental_impact/test_impact_api.py) also
exercise the endpoint with signed synthetic RSA JWTs, the real existing-account
lookup and a disposable PostgreSQL ledger populated through the synchronizer.
JWT signature, issuer, expiry and client checks remain active; only offline JWKS
retrieval and the application API-key database check are stubbed. Web reads use
the production `psycopg2` driver. No live Keycloak or LangSmith request is made.

These integration cases verify:

- Two accounts remain isolated despite spoofed user/source parameters and
  account/guest session identifiers; prior guest calls and other sources are
  excluded.
- Missing/expired/incorrectly signed credentials and unlinked accounts cannot
  create users or attach guest history, with guest restrictions on or off.
- Uninitialized/never-successful coverage, no recorded usage, missing estimates
  and genuine zero estimates remain distinct; decimal ranges survive exact
  aggregation and JSON serialization.
- Exactly 15 minutes of checkpoint lag is fresh, greater or negative lag is
  stale, and recent reconciliation cannot conceal an old checkpoint. Failed
  windows retain known totals without including pending checkpoint-boundary runs.
- Repeated GETs issue only read statements, run aggregation in a PostgreSQL
  read-only transaction and leave identity, sessions, ledger and progress intact.
  Public fields exclude identifiers/internal diagnostics, responses prohibit
  caching, and missing schema produces a bounded `503`, not `200 unavailable`.

Run against an explicitly disposable PostgreSQL server, never an application
database. The existing fixture creates and drops a uniquely named test database
per case; the supplied role needs database-creation permissions. Without this
variable, PostgreSQL cases skip. CI already supplies a PostgreSQL 16 service.

```bash
PYTHON_DOTENV_DISABLED=1 \
WELEARN_TEST_POSTGRES_URL='postgresql+psycopg://user:password@127.0.0.1:port/postgres' \
poetry run pytest src/app/tests/environmental_impact/test_impact_api.py -q --no-cov
```

These checks do not certify deployed read-role privileges, production query
performance or live ingestion. Reporting and scheduling remain disabled pending
the existing rollout gates.

### Contract and backend readiness (Step 3, part 6)

The committed [OpenAPI contract](../openapi.json) remains the frontend handoff.
Its existing consistency test must pass alongside the endpoint/response tests.
There is no new response field, configuration switch or frontend implementation
in this part.

#### Web database-role preflight

Run [impact-api-readiness.sql](../scripts/impact-api-readiness.sql) using the
**actual web application's database role and database**, not a superuser,
migration owner or ingestion role. Supply credentials through the approved
secret mechanism; the script makes no grants or writes:

```bash
psql --set=ON_ERROR_STOP=1 --file=scripts/impact-api-readiness.sql
```

Both rows must report `table_exists`, `schema_usage` and `can_select` as true.
Any false result blocks enablement. `can_write` should be false for these ledger
tables; a true result requires a permissions review, not automatic revocation of
unrelated permissions needed by the rest of the API. This is a result table, not
an automatic pass/fail exit code. SQL/connection errors stop the script.

The additional totals-query grants, applied only by an authorized database
administrator after the external migration, are:

```sql
GRANT USAGE ON SCHEMA user_related TO <approved_web_role>;
GRANT SELECT ON user_related.llm_impact_sync_state,
                user_related.llm_impact_run TO <approved_web_role>;
```

Do not grant ledger mutation rights, worker credentials or LangSmith access to
serve this endpoint. Keep existing API permissions, including the identity
lookup's reads of `inferred_user.id` and `inferred_user.keycloak_id`.
The preflight checks the additional ledger permissions, not every existing API
permission or migration column/index. Follow it with the authenticated smoke
checks below to verify the complete request path.

The [readiness tests](../src/app/tests/environmental_impact/test_readiness.py)
switch the production web driver to a unique, non-superuser role with only
schema usage and ledger SELECT grants. They run the real reflected totals query,
verify PostgreSQL rejects INSERT/UPDATE/DELETE/TRUNCATE, and confirm revoked
SELECT produces a bounded query failure rather than unavailable/zero data.
They also execute the preflight against readable, denied and missing tables.
Only disposable test databases/roles are created, and both are cleaned up.
Their administrative test connection needs `CREATEROLE` as well as `CREATEDB`;
the web role does not.

#### Repeatable synthetic latency baseline

The same tests seed 100,001 valid, covered runs: 10,001 belong to a heavy account,
90 each belong to 1,000 other accounts, and an empty account has no runs.
There are no unallocated runs, so the existing internal source-wide unallocated
check must exhaust its covered source. This includes that cost rather than
benchmarking only the user-index lookup. Existing migration indexes are used;
no benchmark-only index or query shortcut is added.

```bash
PYTHON_DOTENV_DISABLED=1 \
WELEARN_TEST_POSTGRES_URL='postgresql+psycopg://user:password@127.0.0.1:port/postgres' \
poetry run pytest src/app/tests/environmental_impact/test_readiness.py \
  src/app/tests/shared/test_openapi_contract.py -q --no-cov -rP
```

The test prints bounded, identifier-free measurements and records them as pytest
properties: 20 serial samples per account shape, p50/p95 total service-query
time including reflection, and SQL execution time/buffer counts from
`EXPLAIN (ANALYZE, BUFFERS)`. This is not JWT/HTTP latency or a cold-cache/load
test. Local PostgreSQL 16 results on 2026-12-14, using `psycopg2`:

| Account shape | Observed runs | Query p50 / p95 (ms) | SQL execution (ms) |
| --- | ---: | ---: | ---: |
| Typical | 90 | 40.26 / 63.76 | 11.780 |
| Heavy | 10,001 | 46.08 / 50.41 | 18.422 |
| Empty | 0 | 36.64 / 46.18 | 11.571 |

These are shared-host synthetic observations, not a production SLO or capacity
claim; all measured plans had zero shared read blocks. Timing is reported, not
asserted against an arbitrary CI threshold. Larger source histories can increase
the source-wide check's cost even for empty accounts.

#### Enablement checklist and frontend handoff

- [ ] Complete the existing privacy, external migration, ingestion/pilot,
  scheduling and monitoring gates; record the approved source and coverage start.
- [ ] Run the preflight as the deployed API role; have the database owner review
  any ledger write rights. Do not copy test administrative privileges to the API.
- [ ] On approved staging data, measure full authenticated HTTP p50/p95, query
  plans and buffer/I/O behavior for typical, heavy and empty accounts at expected
  source size and concurrent ingestion/request load. Agree and record a latency
  budget with the service owner before enabling; local timings are not acceptance.
  Keep raw plans/identifiers in restricted operational evidence.
- [ ] Confirm the explicit `IMPACT_SOURCE_ENVIRONMENT`, applied schema/indexes,
  last successful checkpoint and fifteen-minute freshness against the selected
  source. Missing schema/permissions must return a generic `503`, not zero totals.
- [ ] Enable `ENVIRONMENTAL_IMPACT_ENABLED` only through the approved staging
  deployment. Smoke-test two synthetic linked accounts, a guest, an unlinked
  account and failure responses; verify identity isolation and `private, no-store`.
- [ ] Hand off the matching committed OpenAPI schema to Step 4 for generated
  client types. Keep the frontend flag off until end-to-end approval; display
  estimated impact since tracking began, never an unsupported lifetime total.

Rollback the endpoint by disabling `ENVIRONMENTAL_IMPACT_ENABLED` and restarting
web replicas through the approved deployment process. Disable the frontend flag
if present. Preserve the ledger/checkpoints; worker suspension and tracing
rollback are separate controls described above. No deployed privileges,
scheduling or reporting flags were changed by these offline checks.

## Covered requests

Paths below are relative to `API_V1_STR` (normally `/api/v1`).

| POST path | Model calls covered |
| --- | --- |
| `/qna/chat/agent` | Non-streamed chat agent model calls. |
| `/qna/chat/agent_stream` | Streamed calls, including execution while the response is consumed. |
| `/tutor/files/content` | Structured document summaries. |
| `/tutor/syllabus` | Single-pass generation or all three legacy agents, depending on `TUTOR_SINGLE_PASS`. |
| `/tutor/syllabus/feedback` | Feedback agent. |
| `/tutor/course/read` | Initial reading and every additional outline call. |
| `/tutor/course/connection_ideas` | Structured connection suggestions. |
| `/tutor/course/connection_evidence` | Candidate judgement, when search finds candidates. |
| `/tutor/course/adaptation` | Proposals, verification, and any re-proposal/recheck. |

Structured-output retries retain attribution on each underlying model run.
Some requests legitimately make no model call, for example evidence lookup
without candidates or a request rejected by validation, authorization or quota.
BAML routes, search embeddings and other uninstrumented calls are excluded.

## Identity resolution

Resolution reads existing identity once at the request boundary. It does not
authorize requests, create/link users, renew sessions or change quotas.

| Request identity | Attribution |
| --- | --- |
| Verified bearer token linked to an existing WeLearn account, no supplied session | `account`, with that account's WeLearn UUID. |
| Same verified account with a session owned by it | `account`; this lookup accepts an owned session even if ended. |
| No bearer token, active session belonging to an anonymous user | `guest`, with that guest's WeLearn UUID. |
| Invalid/malformed authorization or session; unknown account; supplied session not owned by the verified account | `unattributed`, no UUID; never fall back to another user or a guest. |
| Missing identity, expired/unknown guest session, or account-linked session without a bearer token | `unattributed`, no UUID. |
| Expected token-verification or database lookup failure | `unattributed`, no UUID, with a non-sensitive diagnostic. |

The resolver never trusts a client-supplied user UUID. It verifies tokens directly:
the separate account-access helper can write a first-login access date to
Keycloak, which would violate this resolver's read-only purpose.

Diagnostics use the `impact_attribution_unattributed` log prefix with bounded
fields: `invalid_session_format`, `invalid_authorization`, `account_not_linked`,
`session_mismatch`, `no_verified_identity`, or an exception class in `error`.
They do not log the token or user/session ID. Existing authorization can still
reject an invalid identity before any model call; do not bypass it for telemetry.

## Privacy approval before release

Record the reviewer, decision, date and restricted evidence location in the
release/change record. Do not put credentials, real user IDs or trace contents
in public issues or release notes.

- [ ] Treat the UUID as persistent, pseudonymous personal data, not anonymous
  data: WeLearn can link it back to an account or guest.
- [ ] Approve the purpose, applicable legal basis and user-facing privacy notice.
  Review the processor agreement, destination region and authorized project.
- [ ] Review the combined trace data, not only these two metadata fields.
  Existing tracing may contain prompts, outputs, thread/session references and
  function arguments. Decorated tutor functions receive the attribution object
  as an argument; chat run metadata can also be copied into checkpoints.
- [ ] Confirm project access controls, retention and deletion procedures,
  including parent traces, exports and checkpoint copies where applicable.
  This attribution change adds no automatic LangSmith trace-deletion workflow.
- [ ] Keep LangSmith credentials in the existing secret-management mechanism.
  Do not place keys in Helm values, examples, screenshots or monitoring labels.
- [ ] Record that guest-to-account history treatment is unresolved. The trace
  records the principal kind at execution time; it does not decide whether earlier
  guest activity counts toward a later account or reclassify historical runs.

## Configuration and deployment gates

The following is checked-in configuration, **not an assertion about live pods**:

| Configuration | `LANGSMITH_TRACING_ENABLED` | `LANGSMITH_PROJECT` |
| --- | --- | --- |
| [Python default](../src/app/core/config.py) | `false` | Unset |
| [values.dev.yaml](../k8s/welearn-api/values.dev.yaml) | `"true"` | `WeLearn_Dev` |
| [values.staging.yaml](../k8s/welearn-api/values.staging.yaml) | `"true"` | `WeLearn_Staging` |
| [values.prod.yaml](../k8s/welearn-api/values.prod.yaml) | `"true"` | `WeLearn_Prod` |

All three environment values also set `LANGSMITH_TRACING_V2="true"` and
`LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. Verify the effective
project, endpoint, flags, credentials and overrides before sending any trace.
The [startup configuration](../src/app/core/langsmith.py) logs enablement and
warns about missing settings; an enablement log alone does not prove delivery.
See [generated settings](settings.md) and
[Helm values](../k8s/welearn-api/) for configuration sources.

1. **Approve:** complete the privacy checklist, name the rollout/rollback owner,
   and record the candidate image revision and last known-good revision.
   The [CI workflow](../.github/workflows/ci.yml) can push/deploy images for `main`,
   version tags, preview-labelled PRs and manual runs. Approval must precede a
   deployment-triggering action; do not assume a preview is a privacy sandbox.
2. **Verify locally:** run the mocked checks below and review ordinary identity,
   thread-access and guest-quota regressions. They do not upload traces.
3. **Pilot in isolation:** deploy only to an approved non-production environment
   and project using synthetic users/content, without real-user traffic. Confirm
   every replica runs the intended image and effective tracing configuration.
   A shared preview or staging environment is not automatically isolated.
4. **Inspect live traces:** complete the acceptance checks below, recording the
   image, project, time window and restricted run references. Confirm reception
   after a restart; old traces are not backfilled.
5. **Observe, then promote:** agree a monitoring window, minimum sample size and
   baseline/alert thresholds before production promotion. Repeat the smoke checks
   on the approved production deployment and record its coverage start time.
   During mixed-version rollout, separate revisions/time windows; legacy runs
   without attribution are not evidence of an unattributed identity.

There is no built-in per-user canary or attribution kill switch. Limiting exposure
requires an independently isolated deployment/routing arrangement; otherwise
keep the release blocked until approval or disable tracing before deploying.

### Verification

From the API repository:

```bash
poetry run pytest src/app/tests/shared/test_llm_impact.py src/app/tests/tutor/test_tutor_api.py -q --no-cov
```

These tests inspect serialized completed model updates, not only invocation
configs. They cover both chat modes, every listed tutor entry point, all principal
kinds, retries, concurrent requests, multi-part reading and adaptation rechecks.
Tutor payloads are compared with tracing enabled and disabled; disabled tracing
must not calculate EcoLogits estimates. Identity-resolution, thread-ownership and
quota tests remain separate regression checks under [user](../src/app/tests/user/),
[chat](../src/app/tests/chat/) and [tutor](../src/app/tests/tutor/).

The live acceptance check is manual and is not performed by those tests:

- Exercise both chat modes and every covered tutor path, including both syllabus
  implementations and retry/multi-call flows. Use account, guest, missing and
  invalid/conflicting identity cases where existing authorization allows them.
  Rejected requests should have no model run, not forced unattributed execution.
- Inspect each completed model child: correct principal kind; correct UUID only
  when attributed; preserved prompt/language/operation metadata where applicable;
  `ecologits` with an estimate or explicit estimation error.
- Run two synthetic users concurrently and match each model child to its request.
  Also verify an unattributed request after an attributed one, with no stale UUID.
- Check normal responses, existing thread access and guest quota behavior. In the
  isolated pilot, disable tracing, restart and verify requests still work without
  new traces or environmental estimation; restore only the approved configuration.

## Post-deployment monitoring

For each project/environment, deployment window and covered operation, count
distinct model-run IDs, not requests, parent traces or repeated run updates.
Retries are separate model calls. Define `N` as successfully completed covered
Mistral model calls after the rollout cutoff, even if a parent parser/operation
failed. Exclude BAML and embeddings. Do **not** prefilter on the new metadata keys
or `ecologits`: that would hide missing instrumentation.

| Count | Classification |
| --- | --- |
| `A` | `account` and a valid WeLearn UUID string. |
| `G` | `guest` and a valid WeLearn UUID string. |
| `U` | `unattributed` and no user-ID key. |
| `X` | Missing/invalid attribution, including unattributed with a user-ID key. |
| `M` | Missing `ecologits` object, counted independently of attribution. |
| `E` | A nonempty `ecologits.error` or `ecologits.errors`, counted independently of attribution; warnings alone are not errors. |

`N = A + G + U + X`. Track attributed share `(A + G) / N`, unattributed share
`U / N`, invalid-contract share `X / N`, missing-impact share `M / N` and
estimation-error share `E / N`. Report an empty window as **no data**, not zero
cost or perfect coverage. UUID syntax does not prove correct ownership: retain
the synthetic live checks as evidence of correct attribution.

Use the approved LangSmith run view or a restricted read-only export to collect
these counts. Group by operation and window, never by user/token/session ID in
monitoring labels. Review the bounded resolver diagnostics alongside Keycloak/DB
errors when unattributed share rises. One resolver event can produce zero or many
model runs, so log counts are not a model-run denominator.

Wrong-user attribution, cross-request leakage or an unattributed run with an ID
is a release stop. Investigate missing/invalid metadata on the controlled sample
before promotion. Set production unattributed/error alerts from the staged
baseline and traffic mix; do not assume all legitimate requests identify a user.
Keep failed/incomplete calls and untraced traffic visible as coverage limitations.
No monitoring dashboard, exporter or automatic alert is installed by this change.

## Rollback and coverage limits

If privacy approval is missing/revoked or attribution is incorrect:

1. Halt promotion and involve the release/privacy owner.
2. Through the approved deployment process, set `LANGSMITH_TRACING_ENABLED=false`
   and `LANGSMITH_TRACING_V2="false"`; clear competing `LANGCHAIN_TRACING`/
   `LANGCHAIN_TRACING_V2` overrides and restart all replicas. Check independently
   injected callbacks/tracers as well. Verify effective settings and that a
   controlled request produces no new LangSmith run.
3. If necessary, restore the recorded pre-attribution image revision. Tracing off
   also removes EcoLogits estimates and other default LangSmith observability;
   it does not remove local identity resolution or checkpoint metadata.
4. Existing remote traces/exports are not erased by disabling tracing or rolling
   back. Apply the approved retention/incident/deletion procedure separately.

Record the rollback time and any untraced interval. A future total can only
describe observed, covered model calls since the recorded coverage start, not
the full environmental cost since account creation. Historical attribution,
guest linking, failed/incomplete streams and excluded model/embedding paths must
remain explicit limitations. EcoLogits values are estimates, not measurements;
use top-level impact totals per model run, not parent traces or usage/embodied
breakdowns added again to those totals.
