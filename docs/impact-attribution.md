# Environmental-impact attribution: contract and rollout

This runbook covers model-call attribution (Step 1) and the ingestion building
blocks added in Step 2. There is no scheduled synchronization, automated
historical backfill, aggregation, totals endpoint or frontend feature yet.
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
pure, SDK-independent boundary for the future importer. They do not fetch traces,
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
        # Persistence and checkpoint management belong to the next part.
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
after earlier pages, is **not** successful completion of the window. The future
worker must leave its checkpoint unchanged in those cases and safely replay.

Each request has a 30-second timeout and at most three attempts. Connection
failures, timeouts, HTTP 408/409/429 and 5xx responses get exponential backoff
with jitter. `Retry-After` seconds and HTTP dates are respected, and
`x-should-retry: false` stops retries. If the requested wait exceeds 60 seconds,
the read fails rather than retrying early; the future worker must reschedule.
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
