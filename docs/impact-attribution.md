# Environmental-impact attribution: contract and rollout

This runbook covers model-call attribution (Step 1) and the ingestion building
blocks added in Step 2. There is no scheduled synchronization, automated
historical backfill, totals endpoint or frontend feature yet.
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

Read/normalization/database failures and cancellation preserve the prior
checkpoint and success timestamp. If failure status cannot be saved, the job
still fails and logs `impact_sync_failure_state_unavailable`; status may remain
`running`. Unexpected process death can likewise leave `running`; the session
lock is released when its PostgreSQL connection dies, allowing safe replay.
If unlocking fails after successful ingestion, the connection is invalidated and
the command reports `lock_release_failed`; already committed progress is retained.
The ledger can contain partial, already committed progress beyond the checkpoint;
do not expose it as a complete cumulative total without the coverage state.
Scheduling, retry policy/alerts and the frontend remain later parts;
this command is not registered at FastAPI startup.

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
