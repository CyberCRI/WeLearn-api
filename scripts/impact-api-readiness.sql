-- Run as the actual web API role, not the migration/ingestion role:
-- psql --set=ON_ERROR_STOP=1 --file=scripts/impact-api-readiness.sql
-- Supply connection credentials through the approved secret mechanism.
BEGIN READ ONLY;

WITH required(name) AS (
    VALUES ('llm_impact_sync_state'), ('llm_impact_run')
), relations AS (
    SELECT name, to_regclass('user_related.' || name) AS relation
    FROM required
)
SELECT name AS table_name,
       relation IS NOT NULL AS table_exists,
       COALESCE(
           has_schema_privilege(to_regnamespace('user_related'), 'USAGE'), false
       ) AS schema_usage,
       COALESCE(has_table_privilege(relation, 'SELECT'), false) AS can_select,
       COALESCE(
           has_table_privilege(relation, 'INSERT,UPDATE,DELETE,TRUNCATE'), false
       ) AS can_write
FROM relations
ORDER BY name;

COMMIT;
