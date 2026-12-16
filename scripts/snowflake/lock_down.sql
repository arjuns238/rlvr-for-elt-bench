-- Run once, as the account owner, in a Snowflake worksheet. scripts/snowflake/bootstrap.sh
-- prints this after its own block, so a new account needs only one paste.
--
-- Snowflake gives every login on an account a set of rights by itself, through the role
-- PUBLIC. A rollout's login gets them too, whatever else it is or is not granted. These
-- take back the ones a rollout has no use for:
--   AI functions        another model could write the rollout's solution, on the account's bill
--   learning role       one database that every login may write to, so rollouts could pass things on
--   compute pools and   programs and queries on the account's bill, outside the warehouse made for this
--   notebook warehouse
--   package sites       Snowflake would fetch Python packages from the internet for a rollout
-- and the last four let Snowflake read from or write to outside storage only through a
-- connection the account owner has made. Loading by Airbyte and dbt uses none of this.
--
-- One role stays, because Snowflake does not let anybody take it back: ML_USER, for forecasting
-- and classification on a login's own data. It reaches nothing shared and nothing outside.
--
-- It affects every login on the account except the owner's own roles, so use an account made
-- for this. Each line can be undone: `grant ... to role public`, or `alter account unset ...`.
-- A line that does not apply to an account is reported at the end and does not stop the rest.
use role accountadmin;

execute immediate $$
declare
  statements array default [
    'revoke use ai functions on account from role public',
    'revoke database role snowflake.cortex_user from role public',
    'revoke database role snowflake.copilot_user from role public',
    'revoke usage on ai gateway snowflake from role public',
    'revoke execute agent task on account from role public',
    'revoke role snowflake_learning_role from role public',
    'revoke usage on compute pool system_compute_pool_cpu from role public',
    'revoke usage on compute pool system_compute_pool_gpu from role public',
    'revoke bind service endpoint on account from role public',
    'revoke usage on warehouse system$streamlit_notebook_wh from role public',
    'revoke database role snowflake.pypi_repository_user from role public',
    'revoke database role snowflake.anaconda_repository_user from role public',
    'alter account set require_storage_integration_for_stage_creation = true',
    'alter account set require_storage_integration_for_stage_operation = true',
    'alter account set prevent_load_from_inline_url = true',
    'alter account set prevent_unload_to_inline_url = true'
  ];
  statement varchar;
  not_done varchar default '';
begin
  for i in 0 to array_size(statements) - 1 do
    statement := get(statements, i)::varchar;
    begin
      execute immediate :statement;
    exception
      when other then
        not_done := not_done || '[' || statement || ': ' || sqlerrm || '] ';
    end;
  end for;
  return iff(not_done = '', 'Done: every line was applied.', 'These lines were not applied: ' || not_done);
end;
$$;
