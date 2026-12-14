-- Run with psql --set=ON_ERROR_STOP=1 --set=environment=staging --file=... .
-- Connection/credentials belong in the approved secret mechanism, not arguments.
WITH expected AS (
    SELECT CAST(:'environment' AS text) AS environment
)
SELECT expected.environment,
       source.coverage_started_at, source.processed_through,
       source.last_success_at, source.last_attempt_at,
       source.last_outcome, source.failure_code,
       EXTRACT(EPOCH FROM CURRENT_TIMESTAMP - source.processed_through) AS sync_lag_seconds,
       source.reconciled_from, source.reconciled_through,
       EXTRACT(EPOCH FROM CURRENT_TIMESTAMP - source.reconciled_through) AS reconciliation_lag_seconds,
       COALESCE(
           source.reconciled_from <= GREATEST(
               source.coverage_started_at, source.reconciled_through - INTERVAL '7 days'
           ), false
       ) AS seven_day_reconciliation_complete,
       CASE
           WHEN source.id IS NULL THEN 'source_not_initialized'
           WHEN source.processed_through IS NULL THEN 'unavailable'
           WHEN source.last_outcome = 'failed'
             OR source.processed_through > CURRENT_TIMESTAMP
             OR source.processed_through < CURRENT_TIMESTAMP - INTERVAL '15 minutes'
               THEN 'stale'
           ELSE 'fresh'
       END AS freshness
FROM expected
LEFT JOIN user_related.llm_impact_sync_state AS source USING (environment);

-- This coverage/quality census can scan source history. Use a lower dashboard
-- refresh frequency than the cheap source-health query above.
SELECT source.environment,
       COUNT(run.run_id) AS observed_runs,
       COUNT(*) FILTER (WHERE run.principal_kind = 'unattributed') AS unattributed_runs,
       COUNT(*) FILTER (WHERE run.attribution_status = 'missing') AS missing_attribution_runs,
       COUNT(*) FILTER (WHERE run.attribution_status = 'invalid') AS invalid_attribution_runs,
       COUNT(*) FILTER (
           WHERE run.principal_kind IN ('account', 'guest')
             AND run.inferred_user_id IS NULL
       ) AS unlinked_runs,
       COUNT(*) FILTER (WHERE run.energy_kwh_status = 'missing') AS energy_missing,
       COUNT(*) FILTER (WHERE run.energy_kwh_status = 'error') AS energy_error,
       COUNT(*) FILTER (WHERE run.energy_kwh_status = 'invalid') AS energy_invalid,
       COUNT(*) FILTER (WHERE run.gwp_kgco2e_status = 'missing') AS gwp_missing,
       COUNT(*) FILTER (WHERE run.gwp_kgco2e_status = 'error') AS gwp_error,
       COUNT(*) FILTER (WHERE run.gwp_kgco2e_status = 'invalid') AS gwp_invalid,
       COUNT(*) FILTER (WHERE run.water_l_status = 'missing') AS water_missing,
       COUNT(*) FILTER (WHERE run.water_l_status = 'error') AS water_error,
       COUNT(*) FILTER (WHERE run.water_l_status = 'invalid') AS water_invalid
FROM user_related.llm_impact_sync_state AS source
LEFT JOIN user_related.llm_impact_run AS run
       ON run.source_id = source.id
      AND run.started_at >= source.coverage_started_at
      AND run.ended_at < source.processed_through
WHERE source.environment = :'environment'
  AND source.processed_through IS NOT NULL
GROUP BY source.environment;
