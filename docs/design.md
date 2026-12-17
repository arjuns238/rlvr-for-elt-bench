# An ELT-Bench environment for RL with verifiable rewards: design

This is the design of the environment in this repository: what a rollout is,
how it is rewarded, how the pieces fit together, which ways of cheating were
found and closed, and where the time goes. Numbers are from runs on
2026-12-13 to 16 unless marked as estimates. The README has the commands.

## 1. The task

[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench) has 100 tasks. In each
one an agent is given a folder with a task description, connection details
and documentation, and has to build a data pipeline end to end:

1. **Extract and load.** Configure Airbyte, through Terraform, to copy the
   task's source tables (in Postgres, MongoDB, files on an S3 stand-in, files
   on Google Drive, a REST API) into a warehouse, and run the syncs.
2. **Transform.** Write dbt models that turn the loaded tables into the data
   models the task asks for (202 across the benchmark).

The benchmark grades the warehouse afterwards. A task passes the load stage
when every source table in the warehouse is identical to its source. A data
model is right when it matches a published ground-truth table, compared
column by column after sorting on a key. Data models count only for tasks
that passed the load stage.

A rollout here is one attempt at one task by the model being trained. The
model sees the benchmark's own instruction and has one tool, a shell in a
container prepared for the task.

## 2. The reward

The reward is the official grader's verdicts turned into one number:

```
reward = 0.5 x (share of source tables loaded)
       + 0.5 x (share of data models right)     if every table is loaded, else + 0
```

- **A table is loaded** when the benchmark's own content check says it is
  identical to the source, and Airbyte has a record of loading it: a sync that
  succeeded, wrote into this rollout's own database, read from the source the
  task declares for that table, and committed exactly the expected rows.
- **A data model is right** when the benchmark's own comparison function says
  so. That function is imported from the benchmark, not reimplemented, and it
  is fed tables read the way the benchmark's grader reads them.
- **Data models count only when every table is loaded**, as in the
  benchmark's published numbers, and only if Airbyte's records show nothing
  loaded from a source that is none of the task's own. This last condition is
  the one rule the official grader has no counterpart for. It is narrow on
  purpose: an extra table synced from one of the task's own sources costs
  nothing. It is also a backstop, not the defence: the environment does not
  let such a source exist (section 4), which is the usual order of things,
  because a penalty only teaches what its detector can see.

Choices, and why:

- **All or nothing per table and per model; no credit for a nearly right
  model.** A data model with a missing row usually means the logic is wrong,
  and credit per column would pay for the easy columns of a wrong query. The
  per-column result is logged, not rewarded.
- **The final state is graded, not the path.** There is no reward for running
  Terraform or dbt as such; those are easy to satisfy with empty work.
- **Airbyte must have done the loading.** The official grader does not check
  how a table got there. Writing rows straight into the warehouse is easier
  than configuring Airbyte and would be learned first.
- **A failed grading is not a zero, and a rollout cannot cause one.** If the
  warehouse, Airbyte or the VM does not answer, the rollout is dropped from
  its group instead of being trained on as a failure. A dropped rollout is not
  pushed down, and a 0 is, so a rollout on its way to a 0 must not be able to
  get itself dropped ("Who is at fault" in section 3).
- **The benchmark's own numbers are logged next to the reward**, so a rollout
  the benchmark would count and this reward does not shows up as a difference.

**Is all-or-nothing too coarse to train on?** Maybe but there's no evidence to prove 
that going more granular helps training. In the twelve-step run on `youtube_analytics`
(section 6), 32 rollouts were paid 0.67; half of them had 30 to 33 of the task's 37 data-model 
columns right and half had 16. Three rollouts with 19 columns right were paid 0.83, more than rollouts with
33. On one data model no rollout was ever right, yet 15 had 17 of its 18
columns right and 25 had not aggregated at all. A reward per column would
have told these apart.

Whether training on such a reward gives a better model is not settled in
published work, and could not be measured here. What the studies that
compare the two report:

| Study | Compared | Result |
|---|---|---|
| Li et al. 2026, code, three models | right-or-wrong vs share of tests passed | no gain (40.6 vs 40.9 and 46.4 vs 44.2, right-or-wrong first); partial credit learns faster early and reaches the same ceiling |
| Magistral (Mistral 2025), code | the same | partial credit discarded a third as much data and ended 2% lower |
| VeRPO (Wang et al. 2026), code | right-or-wrong, plain share of tests, share weighted towards hard tests | plain share slightly worse than right-or-wrong; the weighted share clearly better. In over half the problems more than 90% of the tests were easy ones |
| SWE-RL (Meta 2025), code changes | exact match vs a 0-to-1 similarity score | similarity much better (34.8 vs 29.0); the exact-match reward stayed near zero all through training |
| Reasoning-SQL (Google 2025), SQL | result right-or-wrong vs added partial rewards | partial better by 1.7 points |
| Arctic-Text2SQL-R1 (Snowflake 2025), SQL | 1 if right, 0.1 if the query runs, else 0, vs Reasoning-SQL's reward | the simple reward better, with the training data also changed; finer rewards "induced lazy behaviors" |
| WorkForceAgent-R1 (2025), web agent | sparse vs rewards based on text similarity | the similarity rewards were gamed: the model repeated the commonest action to collect partial credit |

None of these reports repeated runs or a spread, in the parts read. Read together: partial credit helps
where full success almost never happens, because otherwise there is nothing
to learn from; it adds nothing, or costs a little, where full success is
already common; counting checks equally lets the easy ones dominate; and
credit for resemblance, as opposed to verified checks, gets gamed. This
benchmark has both cases at once: of the first six tasks run, this model solves two
every time and one data model never.

The reward is left all-or-nothing, for three reasons. It is the benchmark's
own score, so the number trained on is the number reported. It cannot be
collected by copying columns through, which is what a per-column reward pays
for first. And the comparison that would justify a finer one is out of reach:
these studies trained on between 14,000 and 800,000 rollouts a run, against
48 here; two runs of 800 rollouts would cost about $250 (about $155 of Tinker
and $95 of VM time) and five days, on one task, and would still be one run
each. What a finer reward would need is known: the share of matching columns
per data model, still zero for a wrong row count and still behind the Airbyte
rule, counting only columns that are computed and not copied. The per-column
result is already logged with every rollout (`columns_matched`), so the
comparison can be made on saved rollouts before any training is paid for.

**The grader decides the reward at every ending.** The cookbook's loop calls
the reward function when the model stops making tool calls or the turns run
out. In three other cases it ends the rollout without calling it, and by
default hands out -0.1 of its own: a reply that reaches the token limit for
one turn, a conversation that no longer fits the context window, and a reply
that cannot be read as a tool call. (The run scripts ask the cookbook for two
retries after such a reply. With Qwen4's prompt format it gives none: the
cookbook treats such a reply as broken off, and the rollout ends there and is
graded. None of 125 rollouts trained on ended that way.)
That number is about the shape of the last reply and says nothing about the
pipeline, so it is not used. Both of the cookbook's flat rewards are set to
zero, and a rollout that ends in one of those ways is graded on its warehouse
like any other (`GradedHoweverItEnds` in `elt_env/env.py`): cut off before
anything was loaded, it scores 0.0; cut off after finishing, it scores what
it built. The cookbook's note on why the rollout ended is still logged.

This was found in the twelve-step run of section 6: one rollout's sixth reply
ran to the 8,192-token limit, and it went into training at -0.1, ungraded. It
happened once in the 90 rollouts of the five real training runs. Its
warehouse was empty, so the grader would have said 0.0. The cost of the rule
is that nothing pushes against a malformed reply as such; a rollout that
breaks off early is paid for its unfinished work, and the model already makes
a valid tool call on about 97% of turns.

**Who is at fault when grading fails.** Advantages are rewards minus the
group's mean. A dropped rollout has none, so a model would learn to prefer
being dropped over scoring 0 if its own behaviour could bring that about. Two
things could:

- *Running out of time.* The cookbook's timeout drops a rollout. Here the time
  limit (30 minutes) stops the running command and the rollout is graded on
  what it left, as when the turns run out (`TimeLimit` in `elt_env/env.py`).
  Stalling is then worth exactly what stopping is worth. The cookbook's
  timeout is set an hour later and only ends what hangs on our side.
- *Leaving tables that cannot be read.* A dbt model is a view by default, and a
  view with a bad conversion in it is built without an error and fails when
  it is read. The official grader counts every such error as a wrong table.
  So does this one, after finding out whose fault it is: the read is tried
  again, and then the warehouse is asked something that does not involve the
  rollout. If it answers, the table is at fault and counts as wrong; if not,
  the rollout is dropped. A read that takes longer than ten minutes, or a data
  model with far more rows than the ground truth, counts as wrong too. For a
  source table that takes too long the rollout is blamed only if it is a view
  or has more rows than the source, because a large source takes long as well.

Before grading, the rollout's container is paused and its queries in the
warehouse are cancelled, so nothing changes while it is read. What a command
prints is cut inside the container, and a container has a limit on memory and
processes, so that one rollout cannot end the process that trains or keep its
siblings from being graded. Every rollout that was ended by the time limit or
not graded is named at the end of a run, with the reason.

## 3. How it is built

```
laptop (trainer, grader)                          VM (Docker)
---------------------------------                 ------------------------------------------
Tinker cookbook RL loop                            rollout container (benchmark's agent image)
  samples the model on Tinker                        only /workspace mounted, no capabilities
  runs each tool call  --- SSH: docker exec --->     shell commands run here
                                                   network guard + Airbyte gateway (per rollout)
reward:                                            Airbyte 1.5.1, one instance
  content check, model tables <--- Snowflake      source containers: Postgres, MongoDB, S3, API
  Airbyte records <------------- SSH: script
```

The episode loop, tool calling, group-centred advantages and the optimizer
step are the Tinker cookbook's (`build_agent_tool_env`, `rl/train.py`). This
repository adds what is specific to ELT-Bench:

| File | What it does |
|---|---|
| `elt_env/reward.py` | The rules of section 2, as a function of evidence. Talks to nothing. |
| `elt_env/official.py` | The only file that touches the benchmark's code: its comparison function, content check, prompts and task list, pinned by file hash. |
| `elt_env/env.py` | One group of rollouts: sets each one up, gives it the shell tool, collects evidence and grades at the end, cleans up whatever happened. |
| `elt_env/sandbox.py` | Runs commands in a rollout's container, locally or over SSH, with a time limit enforced inside the container. |
| `elt_env/destination.py`, `snowflake.py` | What the environment needs from a warehouse, and Snowflake's answers. |
| `elt_env/conformance.py`, `scripts/check_destination.py` | The checks every destination has to pass, and the command that runs them on a real account. |
| `elt_env/airbyte.py` | Reads Airbyte's records and turns them into what the reward checks. |
| `elt_env/dataset.py`, `scripts/train.py` | Batches of task groups for the cookbook's training loop. |
| `scripts/vm/` | Everything that runs on the VM: installing Airbyte, loading sources, starting and removing a rollout, the guard and the gateway. |

**The training algorithm** is the scheme of GRPO, on the cookbook's training
loop. Each step runs groups of rollouts of one task. A rollout's advantage is
its reward minus the mean reward of its group, and every token the model
wrote in that rollout is trained on with that advantage. There is no learned
value function: with a verifiable reward only at the end of a rollout, the
other rollouts of the same task are the baseline. The loss is the clipped
policy-gradient loss that GRPO uses. Tinker's name for that loss is `ppo`,
after the algorithm the clip comes from; nothing here is PPO in the sense of
an actor and a critic. It is the default of `scripts/train.py` and what every
real run used.

Two things GRPO as published does are not done, because the cookbook's loop
does not do them by default: the advantages are not divided by the group's
standard deviation, and there is no KL penalty (`kl_penalty_coef` 0; the
cookbook's own recipes for agents and for code leave it at 0 as well, and
take one update per batch).

At the settings used the clip does not bind. There is one optimizer update
per batch (`num_substeps` 1), taken from the weights the rollouts were
sampled with, so the ratio the clip acts on is exactly 1 (the runs log the
difference between sampling and training log-probabilities as 0.0 at every
step), and the update is the same as with the cookbook's unclipped default
loss, `importance_sampling`. The clip would matter with more than one update
per batch. LoRA rank 32 and learning rate 1e-5, the latter from the
cookbook's agent recipe; neither was tuned.

**Each rollout gets its own:** warehouse database with a user and role that
can reach only it, Airbyte workspace, container, and a guard process that
decides what the container can reach. All are removed afterwards, whether or
not the rollout was graded.

Every run ends by looking for what is left (`elt_env/leftovers.py`): on the
VM, in Airbyte and in the warehouse. No answer is not "nothing there". If the
VM cannot be asked, the report says it could not check and names the scripts
that remove what is there, because the lost connection that stops the
question is the same one that stops the cleanup. It did not always: a run
that lost its connection while the laptop slept reported "nothing left
behind" with four containers on the VM (section 6).

**Adding a warehouse.** The environment never names Snowflake. It is handed a
destination and asks it nine things (`elt_env/destination.py`): what every login
on the warehouse can do that a rollout must not, make and drop
a rollout's private space, list the ones that exist, what to write into the
task's config for it, whether an Airbyte destination points at it, the
warehouse's addresses, the content check, and reading one data model. The
isolation rule (one rollout cannot reach another's space) is stated there once
and checked by the suite below, which each warehouse has to pass.

What another warehouse has to add:

- **one file with those nine methods**, as `snowflake.py` is Snowflake's.
  This is nearly all of the work, and per-rollout isolation is the hard part
  of it;
- **one line in `make_destination`** (`elt_env/destination.py`), where every
  script gets its destination from a `--destination` name;
- **the benchmark's content check for it, pinned** in `elt_env/official.py`.
  The benchmark has a script for each warehouse, but a pin here means the
  script was read and run, and only Snowflake's has been;
- **its own account set-up**, as `scripts/snowflake/` and
  `scripts/vm/push_snowflake_credential.sh` are Snowflake's, including taking
  back what the warehouse gives every login by itself;
- **a kit for the checks below**: how to sign in as a rollout, and one
  statement for each thing a rollout must not be able to do to another's
  space.

**Checks every destination has to pass** (`elt_env/conformance.py`, run on a
real account with `scripts/check_destination.py`). A new destination decides
how rollouts are kept apart, and getting that wrong would let one rollout
copy another's finished model. So the outcomes are checked, in the same way
for every warehouse, and never how they are reached: a database, a schema or
a catalog per rollout are all fine. A check is in the suite only if failing
it means a rollout could be paid for what it did not do, could reach another
rollout's data or the grading login, or would be graded wrongly or leave
something behind.

| What is checked | Needs the account |
|---|---|
| One rollout cannot read, copy, create in, change or drop another's table | yes |
| It cannot see the other's space, take on its role or read its queries (each may be left out with a written reason, where a warehouse has no such thing) | yes |
| A rollout can work in its own space: refusing everything is not isolation | yes |
| After the attempts the owner's space is as it was, seen with the grading login | yes |
| Both spaces are on the leftover list while they exist and off it once dropped; a dropped login no longer signs in; dropping twice is safe | yes |
| A content check that cannot sign in gives no verdict; an empty space is not graded as loaded; a model that was not built is reported as not there | yes |
| A data model that fails when it is read counts as wrong and a source table as not loaded; neither stops the grading | yes |
| The addresses a rollout may reach are the warehouse's own names, never a wildcard | yes |
| The account gives every login nothing a rollout must not have, by the destination's own account of it (`excess_rights`; Snowflake: `scripts/snowflake/lock_down.sql`) | yes |
| The same, tried: a rollout cannot ask an AI model, write where other logins can read, read from outside storage, or use other compute (each may be left out with a written reason) | yes |
| The destination answers everything the environment asks | no |
| A rollout is handed its own login and nothing of the grading login | no |
| Only an Airbyte load into the rollout's own space counts: not another rollout's, not a space with a longer or shorter name, not empty or deleted settings | no |

Two things keep a pass from being empty. Every statement is first run by the
owner of the space, where it has to work, so a refusal later is a refusal and
not a typing mistake. And the tests run
the suite against a small warehouse kept in memory with one flaw at a time,
32 of them: each must fail exactly the checks it breaks.

Two things keep it from being too hard. One statement per kind is enough, and
only reading, copying, creating, changing and dropping cannot be left out.

Snowflake passes all 56 checks on the real account (2026-12-17, about a minute,
two temporary spaces made and dropped). With every rollout's role
deliberately given to every login, 10 of them failed, as they should. The
check on reading another rollout's queries was not among those ten: that
weakening does not expose queries, so on the real account this check has only
been shown to work for the owner, and that it can fail is shown in the tests
alone. The three rows marked "no" also run in the tests for every listed
destination. For Redshift or Databricks the suite is ready and has never been
run. The suite starts the account's warehouse for a few small statements,
because the owner has to run each one.

**Once per warehouse, and training asks for it.** `excess_rights` is a
destination's own word about itself, and a destination with all its methods
can still have a mistake in one of them. These checks try things instead of
asking, so `scripts/train.py` does not start before they have passed. The pass
is remembered and holds until the destination's code, the checks or the
account change; it is not repeated at every run. This is there for honest
mistakes: whoever runs the training wants a sound environment, and nothing
here is meant to stop them from editing it.

Unlike the attempts on another rollout's space, the four attempts at what a
warehouse gives by itself cannot be shown to be right first, because nobody is
meant to have those rights. A mistyped one would look refused.

What a pass does not show is that a destination is safe. It shows the things
listed hold. A warehouse can have a way in that nobody listed. Two things
known to be outside it: no rollout tries to take on the grading login's own
role (the grading login is only looked for in what a rollout is handed), and
a data model that cannot be read because the warehouse is unreachable is not
brought about (only the table side of "could not grade" is).

Everything else takes the warehouse's name and follows the benchmark's own
naming for it: the task files (`elt-bench/<name>/`), the prompt wording, the
section of `config.yaml`, the input folder on the VM (`inputs/`,
`inputs_redshift/`, `inputs_databricks/`, read from the benchmark's
`write_config.py`), the version of the REST API connector
(`setup/elt_<name>.yaml`; the three differ), and the ground truth
(`gt_<name>/`).

`tests/test_destination.py` covers each place the name is used, including a
run of the real start script against a made-up home folder, which must hand a
Redshift rollout Redshift's files and refuse to start when a warehouse's
files are missing.

On the real stack these scripts were run for Snowflake (section 6): the
set-up script, the folder lookup, and a rollout's start with the API
connector published. Asked for Redshift's folder, the lookup on the VM
refused, as it should, because that folder has not been written there.

What this does not show: the benchmark has every task for Redshift and
Databricks, but no real destination for either has been written, so no
rollout has run on them. The claim is that the shared code would hand such a
rollout the right things, not that one works.

**Why the trainer runs on another machine than the rollouts.** Grading needs
the ground truth and a login that can create and drop databases. With the
trainer on a laptop, neither is on the VM, where model-written commands run.
Everything can also run on the one machine (README); the two then sit on that
machine outside the rollouts' containers, which mount only their own
workspace.

## 4. Ways to cheat, and what stops each

Group-centred advantages mean anything that raises a rollout's reward, or
lowers a sibling's, is reinforced. Each row was tried.

| Way to score without building the pipeline | What stops it | Checked by |
|---|---|---|
| Write the source tables straight into the warehouse | A table counts only with Airbyte's record of loading it | reward tests; integration test |
| Download the published ground truth (it is public) | The container can reach only the warehouse, its Airbyte gateway and the task's sources; the benchmark's own firewall | probe from inside a container: Hugging Face, GitHub and direct connections refused |
| Have Airbyte fetch the ground truth instead | The rollout's Airbyte gateway keeps only sources the task declares and removes any other; behind it, a limit on the names Airbyte can look up, and a backstop rule in the reward (see below) | 16 cases from inside a rollout's container on the real stack, all as intended; the same cases in `tests/test_gateway.py` |
| Copy a sibling rollout's finished table | Each rollout has its own warehouse user and role | probe on the real account: cannot see, read, copy or write another's database, or read its queries |
| Use Airbyte's admin login to trigger or delete a sibling's syncs, or to load through a workspace nobody watches | A rollout is never given that login; it talks to a gateway that passes on only requests about its own workspace | probe from inside a container: other workspaces, creating workspaces and the internal API refused |
| Change a source table, so that everyone's content check compares against the wrong data | A rollout can only read the sources. Behind that, they are compared with what was loaded when a group starts and when a rollout is graded; on a difference nothing is started or graded | `scripts/vm/check_sources.sh`; `scripts/probes/source_access_probe`; `tests/test_sources.py` |
| Leave something for another rollout to find, in a shared source or through Airbyte | No shared place can be written to (see below) | the same; `tests/test_gateway.py` |
| Use a service a rollout may talk to as a way out to the published answers, or to another model's help | No admin login to any source; the source containers can open connections only to each other; Snowflake's account-wide rights are taken back | the same; `tests/test_snowflake.py` |
| Pass with a table that matches by luck of formatting | The benchmark's comparison rules are used unchanged | replay of an officially graded run: same verdicts, column by column |

The published answers get three layers. A rollout controls Airbyte, and
Airbyte reads whatever a source is pointed at, so the first layer is on the
one door a rollout has to Airbyte. The gateway is told which sources the task
declares: the connector, and the exact values of the settings that say where
it reads from. After every request that creates or changes a source it reads
what Airbyte saved and removes anything else. This is the layer that does the
work: it is exact, rewording a request does not get around it, and the model
gets a plain refusal that says what is allowed instead of a silent penalty.
The 16 cases: the five kinds of declared source are kept; the answers by name,
a numeric address, the declared address hidden inside another setting, another
machine or endpoint, a connector the task does not use, and a declared source
changed afterwards are refused and gone. The name limit on
Airbyte's cluster is weaker than it sounds: measured from inside the cluster,
a numeric address can be reached (the limit is on looking names up, not on
connecting). The reward rule is a backstop that should never fire; in every
rollout run so far it has not. Each refusal by the gateway is counted and
logged with the rollout's reward (`airbyte_sources_refused`), so a model that
starts trying shows up in the training logs without being paid or fined for it.

**What rollouts share, and why none can write to it.** A rollout's container,
warehouse database and Airbyte workspace are its own and are removed with it.
The rest is shared by the rollouts that run at the same time and by all that
come after:

| Shared | What a rollout may do there |
|---|---|
| Postgres source | read its task's tables, with a login of its own; it can store nothing, also not as a "large object" outside the tables |
| MongoDB source | read its task's collections, with a login of its own |
| S3 source | read: its web proxy passes on nothing but `GET` and `HEAD` |
| REST API source | nothing; only Airbyte reads it |
| Airbyte | use its own workspace, through its gateway; read only from declared sources, write only to the warehouse |
| Snowflake account | use its own database; what Snowflake gives every login by itself is taken back |
| The VM | use CPU, up to 4 GB of memory and 1,024 processes, so a heavy rollout can slow the others. Its disk space has no limit |

The rule behind the table is least privilege: a rollout gets what the task
needs, also where the benchmark hands out more. The benchmark gives its agent
Postgres's admin login, a MongoDB and an S3 without logins, and Airbyte's
admin. That is fine for one agent that is scored once. Here rollouts are
trained on a reward, and whatever one could leave in a shared place another
could find. The sources are not wiped between rollouts, because the rollouts
of a group read them at the same time; nothing in them can be written, so
there is nothing to wipe.

- **Logins** (`scripts/vm/source_login.sh`, `mongo_login.sh`). One per rollout
  in Postgres and in MongoDB, for reading one database, dropped with the
  rollout. Postgres's admin cannot sign in over the network except while the
  benchmark's loader runs. MongoDB, which the benchmark starts without logins,
  asks for one; its loader is run unchanged, signed in.
- **S3** (`scripts/vm/read_only_proxy.py`). The stand-in has no logins worth
  the name, so the rule is in the rollout's proxy, its only way there. The
  stand-in offers S3 only and, unlike in the benchmark, does not have the VM's
  Docker socket (`scripts/vm/sources.override.yml`).
- **Airbyte's destinations** (`scripts/vm/airbyte_gateway.py`). As with
  sources, anything but the task's warehouse is removed again and refused.
- **Network** (`scripts/vm/source_network.sh`). The network guard confines a
  rollout's container, not the source containers it talks to. None of those
  can open a connection to the internet or to the VM, whatever it is made to
  do. Airbyte, on the same network, still can.
- **The warehouse account** (`scripts/snowflake/lock_down.sql`). Snowflake
  gives every login rights of its own accord: AI functions, compute pools, a
  role with a database that everybody may write to. A check between two
  rollouts' databases does not see these. The account's owner takes them back
  once; until then nothing is made, and the error names what is open. Which
  rights these are differs from warehouse to warehouse, so each destination
  has to say (`excess_rights`). That the question is asked does not differ:
  the environment asks it of any warehouse before a group is set up, and a
  destination that does not answer is refused like one that is open.

Behind all this is a backstop. After loading, `source_fingerprint.py` records
everything in S3 and MongoDB and the task's Postgres tables. When a group
starts and when a rollout is graded, the sources have to be exactly that,
including that nothing was added beside the task's own data.

`start_sources.sh` puts the sources' part in place, also when it fails half
way, and does not run while a rollout exists. No rollout starts unless it
holds. `scripts/vm/check_sources.sh` states what closed means, in 47 checks
for a task that uses MongoDB, and can be run at any time. On the real stack
all of them pass, as do 13 from inside a rollout of `address`
(`scripts/probes/source_access_probe`); Airbyte reads all five kinds of source
and loads the MongoDB table with the rollout's login; and the saved hand
solution of `human_resources` still scores 1.0. None of the 105 real rollouts
whose commands were saved had written to a source, made a destination other
than the warehouse, or used one of those account rights.

Google Drive stays on a rollout's list of allowed hosts, because flat-file
sources live there, and the benchmark's answers are published there too. It
gives a rollout nothing: Drive hands out file contents from a second host,
which is not on the list, so not even the task's own file can be downloaded
from inside a rollout (checked by the same probe). Airbyte fetches that file.

The attacks can be run again. From the laptop, 16 cases against a rollout's
Airbyte gateway, from inside its container (the last line printed says how many
went as intended):

```bash
uv run --extra snowflake python scripts/scripted_rollout.py --host azureuser@<vm address> --task address \
    --policy solution --solution-dir scripts/probes/source_probe/files --commands-file scripts/probes/source_probe/commands.txt
```

On the VM, `bash ~/elt-env/scripts/vm/cluster_reach.sh` shows what Airbyte's own
cluster can reach.

Reading a failed job can be checked again in the same way. It needs a pipeline
whose sync fails (for example a scripted solution whose destination names a
database that does not exist). `scripts/probes/job_logs_probe/files/` holds two
scripts to add to that solution's files and run after the sync has failed:
`job_logs_probe.py` (what can and cannot be read) and `page_commands.py` (the
commands of `documentation/job_logs.md`, as printed). On the VM,
`bash ~/elt-env/scripts/vm/job_record_secrets.sh <job id>` counts Airbyte's own
secrets in a job's full record and prints no value.

`scripts/check_destination.py` runs the checks every destination has to pass
(section 3) on the real account.

**Why a sync failed.** Airbyte's public API, the one the benchmark points its
agent at, says that a job failed and nothing more. The reason and the log are
in Airbyte's internal API, the one its own screens read. The benchmark's agent
holds the admin login and could ask there; a rollout here could not, because
the gateway kept the whole internal API closed. In the twelve-step training run two
rollouts had a sync fail. Both read the job (`GET jobs/<id>`), saw only
"failed", then tried addresses for a log that Airbyte does not have
(`jobs/<id>/log`, `jobs/<id>/trace`) and went on changing their configuration
without knowing what was wrong. One of them failed five syncs and scored 0.

The internal API cannot simply be opened. Airbyte's own description of it
(267 addresses) shows that it is not only for reading: Airbyte's workers
report through it. A caller can mark a job as succeeded and write the rows it
loaded (`jobs/job_success_with_attempt_number`, `attempt/save_stats`), which
are the records the reward trusts; it answers for every workspace at once
(`workspaces/list`, `connections/list_all`); and it can register a new
connector, which Airbyte then runs (`source_definitions/create_custom`). The
benchmark can leave all of this open because its grader never looks at
Airbyte and it has one agent per Airbyte.

So the gateway opens four of those addresses and nothing else. Each only
reads, and each names one job, which must be the rollout's own:

| Address under `/api/v1/` | What Airbyte answers |
|---|---|
| `jobs/get_without_logs` | the job and each attempt, with the reason an attempt failed |
| `jobs/get` | the same with the logs |
| `jobs/get_debug_info` | the job with the connectors' versions, and the logs |
| `attempt/get_for_job` | one attempt and its log |

Airbyte's answer is passed on unchanged. The request is not: the gateway
checks whose job it names and sends on only the fields it checked.

The model never called these addresses by itself (0 of 82 saved rollouts; it
guessed addresses that do not exist). An engineer would learn where the logs
are from Airbyte's screen or its website, and a rollout has neither. So each
rollout's workspace gets one page that is not the benchmark's,
`documentation/job_logs.md`, next to the benchmark's own page on starting a
sync. It shows the four requests. This is the only addition to the materials
the benchmark gives its agent.

Considered and not done: adding the reason to the public answer about a job
(real Airbyte has no such field, so nothing learned from it carries over), and
a tool of its own for reading logs (it would exist only in this environment).

Each rollout's saved evidence now also keeps why each attempt failed, and the
number of failed syncs is logged with the reward (`airbyte_syncs_failed`).

Run on the real stack, with a scripted rollout whose destination names a
database that does not exist. Its sync failed after 38 seconds. From inside
its container the rollout then read the reason through the gateway
("Cannot perform CREATE SCHEMA. This session does not have a current
database."), the logs, and one attempt; ten jobs of other rollouts were
refused, and so were seven other internal addresses, among them the ones that
mark a job as succeeded and write its row counts (26 of 26 checks,
`scripts/probes/job_logs_probe`). The four commands printed on the page ran
as printed. A job's full record with logs was 45 to 90 thousand characters,
so it has to be saved and searched, as the page says.

What such a record holds was also checked (`scripts/vm/job_record_secrets.sh`):
none of the values in Airbyte's own Kubernetes secrets (its admin password,
its signing keys) appear in the records of three failed jobs, and neither do
the words "password" or "token". The login of Airbyte's own database is its
published default, the word "airbyte", which is in every log line as part of
names; a rollout cannot reach that database. The records of two succeeded
jobs, about 220 thousand characters each, gave the same result.

In the final check (section 6) a model rollout used this for the first time.
All 24 rollouts of that run saw the page's name when they listed the
documentation folder, and four opened it. One of those four, a `linkedin`
rollout, had read the page near its start; later all five of its syncs failed
when the destination was checked. Its next command asked
`jobs/get_without_logs` for the five jobs, the one after that rewrote its
destination, and then it synced again (five more jobs, all succeeded) and
scored 1.0. No other rollout of that run had a failed sync.

One thing in that run looks like a fault of the environment and is not: in
four rollouts the benchmark's own status script (`check_job_status.py`)
stopped with an error once. The model had given it the whole address
(`http://host:port/api/public/v1/`) where the script wants host and port only
and adds the rest itself. Each rollout corrected the call and went on.

The two rollouts of the training run that had syncs fail could both have been
put right by this. Airbyte's records of their jobs were still there: one had
misspelled the warehouse's host name by one letter, so every sync failed
when the destination was checked ("JDBC driver encountered communication
error" with the misspelled name in the message), and it scored 0; the other
had created connections with no tables in them ("The catalog contained no
streams").

Not closed:

- **Airbyte's own network is limited by name only.** A program inside the
  cluster can connect to a numeric address. A rollout has no way to give
  Airbyte such a source, so this matters only if the gateway's rule has a
  mistake. (Asking the address of the site that hosts the answers for the
  answer file by number got no reply; it is only served by name.)
- **Settings the rule does not look at.** The rule fixes the connector and the
  settings that say where it reads from (host, port, database, bucket,
  endpoint, address, kind of storage, no SSH tunnel). A setting of some
  connector that redirects it in a way not listed here would get through.

## 5. Where the time goes

Measured on two training steps of four `human_resources` rollouts each
(`Qwen4-35B-A3B`, 16 CPUs, four at once). A step took about ten minutes.
`scripts/time_breakdown.py` prints this from a run's records.

| Part | Average | Whose time |
|---|---|---|
| The model writing its replies | 243 s per rollout | the model |
| Waiting for Airbyte's syncs | 112 s per rollout | Airbyte |
| Terraform creating sources and connections | 44 s per rollout | Airbyte |
| Warehouse queries, dbt, reading and writing files | 49 s per rollout | the task |
| Setting up the group | 32 to 36 s per step | this environment |
| Grading | about 10 s per rollout | this environment |
| Cleaning up the group | 16 to 17 s per step | this environment |
| Optimizer step | 17 s per step | Tinker |

- **Computing the reward is not where the time is**: about ten seconds of a
  ten-minute step.
- **The environment's own part was setting up and cleaning up, about 50 s a
  step**, because a group's rollouts were started and removed one after
  another. They are now started and removed side by side: each rollout has a
  database, a workspace, a folder and a container of its own, so the starts
  share nothing, and the source fingerprint is taken once per group. Measured
  on the VM with four rollouts: set-up 12 s (from 32 to 36), clean-up about
  5 s (from 16 to 17), so about 33 s of a ten-minute step. Two things had to
  hold for it to be safe. A failed start waits for the
  others before it is passed on, and a run stopped in the middle of setting up
  lets the starts finish first; otherwise cleanup would run while a database
  or a container is still being created and leave it behind. (A test of the
  second case found exactly that leak in the code as it was.)
- **Airbyte's fixed cost per sync is the largest part the environment could
  touch**: 75 to 120 s for a table of 25 rows, which is Airbyte starting a job.
  The model waits with the benchmark's own job checker, which looks every ten
  seconds, so little of that is idle waiting. The one real cut is starting
  some rollouts with the tables already loaded (the benchmark's transform-only
  mode). That would make those rollouts about a third shorter and stops them
  practising the loading stage. Not built.
- **A step lasts as long as its slowest rollout** (617 s against 446 s for the
  fastest of the same group), whatever the group size, as long as the CPUs
  are there: about four per rollout of a three-table task. On 4 CPUs four
  rollouts at once took 15 to 18 minutes each and one correct solution was cut
  off by a time limit; on 16 they took the same time as one alone. The VM
  costs about $0.77 an hour at 16 CPUs against about $2 an hour of Tinker
  tokens at this rate, so more rollouts per hour is bought most cheaply with a
  larger VM. With several groups per step the cookbook's asynchronous mode
  would also stop one slow rollout holding up the step, at the price of
  training on rollouts from older weights. Not tried. Its streaming minibatches
  would not help here: they start training on groups that are complete while
  others still run, and a step here is one group; the optimizer step they would
  overlap is 17 seconds of about ten minutes.
- **One slow rollout holds up its whole step, and in the twelve-step run that
  cost about 40% of the time.** Seven steps took 8 to 12 minutes; five took 25
  to 31, each waiting for a single rollout: one scanned every port of the
  Docker host from inside its container until the ten-minute command limit
  stopped it, one had every sync fail and kept retrying, two ran to the
  30-minute rollout limit and were dropped. This is the largest latency cost
  measured that the environment controls. Both limits exist as settings; this
  run suggests 15 minutes for a rollout of a task this size (the slowest
  rollout of a normal step finished in 12), which would have dropped three
  more rollouts and saved about an hour. The longest command a correct
  solution needs is the wait for the syncs, about two minutes here, so the
  command limit could also be far below ten minutes. Neither default was
  changed: larger tasks have longer syncs, and the right limits depend on the
  task.
- **Considered, and mostly left out: a time budget that shapes the rollout.** Three
  designs were weighed for the slow rollout. (1) Grade a rollout at its time
  limit instead of dropping it, as the turn limit already does, so that
  wasting time costs the rollout and not only the step; the cookbook allows
  it, since a tool can end a rollout and have it graded. (2) Set the limit
  per task from a baseline measured on the machine in use, for example twice
  the median rollout time (16 minutes for the twelve-step run, where 38 of 44
  timed rollouts finished within 15 minutes and none of the six that ran
  longer scored above the usual). (3) Let each group set its own deadline
  from when most of it has finished. The first was built, for another reason
  than time: a dropped rollout escapes the push a 0 gets (section 3). The
  other two were not. A limit in minutes
  depends on the machine and on the task: about a third of a rollout's time
  is spent on the VM (syncs, Terraform), four rollouts on 4 CPUs took three
  times as long as on 16, and a task with more tables has more and longer
  syncs, so a number that is right here is wrong elsewhere, and a wrong one
  cuts off correct work. The third design also favours whichever rollout gives
  up first. And the benchmark has no time limit at all: its own runner limits
  turns (100, graded when they run out) and single commands (ten minutes).
  This environment does the same with 50 turns and ten minutes, and keeps
  the 30-minute limit only as a safety net, because a training step has to
  end. What that costs is VM time (about 40% of the twelve-step run, roughly
  $1.50).
  `--rollout-time-limit` and `--command-timeout` are there for anyone who
  measures a better value for their machine and task.
- **A rollout that reaches its time limit is stopped and graded**, and each
  rollout's sync durations and the environment's own set-up and grading times
  are logged with its grade, so an overloaded run can be recognised.
- **Token cost is small if the conversation is trained on once.** That depends
  on the model's prompt format: one that removes earlier reasoning from the
  conversation makes every turn a separate training example (20 times the
  tokens for a 50-turn rollout). The training script warns when that happens.

## 6. What has been run

| Check | Result |
|---|---|
| Tests, no credentials, network refused | pass (727 on the laptop; on Linux at every push, where the 7 that replay records kept out of git are skipped). Whole scripted groups through the cookbook's rollout runner on a simulated stack: every one of the 100 tasks, the benchmark's other two warehouse names, rollouts that fail or hang, a run stopped half way, and a group's rewards turned into the optimizer's inputs by the cookbook's own functions. Breaking the reward or the cleanup on purpose makes them fail. |
| Official grader replay | this reward reaches the official verdicts on a hand-solved task, column by column |
| Scripted rollouts on the real stack | do-nothing 0.0, correct solution 1.0, nothing left behind |
| Deliberate attacks on the real stack | Airbyte pointed at the published answers (by name, by number, hidden in other settings, by changing a declared source afterwards), a changed source row, other Airbyte workspaces: each stopped as section 4 says |
| One model rollout, `human_resources` (3 tables, 2 models) | `Qwen4-35B-A3B`: 1.0 (an earlier one: 0.75) |
| One model rollout, `address` (9 tables from all five kinds of source, 1 model) | `Qwen4-35B-A3B`: 0.5, every table loaded through Airbyte, the data model wrong |
| Four rollouts at once, set up and removed side by side | four scripted correct solutions: 1.0 each, set up in 12 s, nothing left behind; four rollouts of a task that needs the API connector published per workspace: the same |
| Baseline of four more tasks, 4 rollouts each, no training | `trains` and `instagram_business`: 1.0 every time. `amplitude`: 0.67 every time, the same 2 of 54 columns wrong. `youtube_analytics`: 0.83, 0.67, 0.67, 0.5 |
| Twelve training steps on `youtube_analytics`, 4 rollouts each, with 8 rollouts before and 8 after | 45 of 48 rollouts graded. Mean reward 0.69 in the first half, 0.67 in the second; before 0.69, after 0.71. 10 of 12 groups had differing rewards; 3 h 40 min; about $4.60 |
| Two training steps, 4 rollouts each, with the gateway's source rule in place | rewards 1.0, 1.0, 1.0, 1.0 then 0.75, 1.0, 1.0, 1.0; all 8 graded; both steps applied; about 10 minutes a step on 16 CPUs; $0.70; no source refused by the gateway. (An earlier run: 1.0, 1.0, 1.0, 0.5 then 1.0, 1.0, 0.75, 1.0.) |
| One step, small model | `Qwen3.5-4B`: 0, 0, 0, 0.17 |
| Final check (commit `ac9d648`): three tasks drawn at random from those not yet run (`cs_semester`, `linkedin`, `genes`), `Qwen4-35B-A3B`, 16 CPUs | six steps, each one group of four rollouts, each task twice. Rewards: `linkedin` 0.5, 1.0, 1.0, 0.5 then 1.0, 0.5, 1.0, 1.0; `genes` 1.0, 1.0, 0.5, 1.0 then 1.0, 1.0, 1.0, 0.5; `cs_semester` 0.83, 0.83, 1.0, 1.0 then 0.67, 0.83, 0.5, 1.0. All 24 rollouts graded, every table loaded through Airbyte in every one, all six groups had differing rewards, all six steps applied; 10 to 21 minutes a step, 97 minutes in all, $3.15 of Tinker; no source refused; nothing left behind. One rollout had five syncs fail, read the reason at the documented address, rewrote its destination and scored 1.0 |
| After the warehouse plumbing and the grading of every ending (commit `156cab1`): the changed VM scripts on the real stack, no model | scripts on the VM identical to the commit by checksum; `setup_airbyte_connector.sh address snowflake` ran through; one do-nothing rollout of `address` (nine tables, one behind the API): set up in 21 s with the API connector published by the new publisher, reward 0.0, nothing left behind. No model rollout or training step has run on the real stack with this code: the final check above is of commit `ac9d648` |
| The same code with a real model on Tinker, on stand-ins (no VM): the README's two commands, and a training step with the per-turn token limit set to 8 to force the cut-off ending | two training steps applied (rewards differed in both groups, 15,025 tokens trained on, under 2 cents); one model rollout ran 9 turns and was graded; in the forced run all four rollouts were ended by the cookbook at the token limit, all four were graded by the reward function (0.5, 0.5, 0.5, 1.0 from the stand-in), none below zero, and the step applied. Stand-in grades are not results |
| The README followed from nothing: a fresh clone and a second, new VM (2026-12-15, 42 minutes of a 4-CPU VM, deleted afterwards) | three things failed as written and are fixed: the copy step needed a folder that did not exist yet, the VM scripts were not marked executable, and the scripts' own usage lines disagreed with the README. After that every step ran through. From the fresh clone against the new VM: do-nothing rollout of `human_resources` 0.0, the saved hand solution 1.0 (every table loaded through Airbyte, both models right), nothing left behind. The Snowflake account was the existing one; its set-up from nothing was not repeated |
| Everything on one machine: the repository cloned on that VM, `--host azureuser@localhost` | do-nothing rollout 0.0 and the saved solution 1.0, nothing left behind |
| The README's second and third commands on the final code (commit `95f965f`, 2026-12-15, `human_resources`, `Qwen4-35B-A3B`, 16 CPUs) | **One model rollout:** ran its 60 turns, was graded 0.33 (two tables loaded through Airbyte, the one on S3 not, no data model built: the model spent its turns on that source's settings, and read why its sync failed at the documented address), nothing left behind. The saved hand solution scored 1.0 on the same VM straight after, so the stack was sound. **Two training steps of four rollouts:** rewards 1.0, 1.0, 1.0, 0.75 then 0.75, 0.75, 1.0, 1.0; all 8 graded, every table loaded through Airbyte in all 8, both groups had differing rewards, both steps applied; 12 and 13 minutes a step, $0.77 of Tinker; nothing left behind (checked with the corrected report of the next row, which was in the working tree for these two steps; the environment's code was otherwise that commit). Every rollout ended by itself, so the grading of rollouts the cookbook ends has still only run on stand-ins |
| The first attempt at those two training steps, cut off | the laptop went to sleep in the second step and came back on another network address, which the VM's firewall refused. The first step had applied (1.0, 0.75, 0.75, 1.0); the second did not: three rollouts were graded 1.0 and the fourth was 28 minutes into its 30 when the laptop slept. Its log has the cleanup's warnings that the VM could not be reached. The cleanup could not reach the VM, and the run still ended with "nothing left behind" while four containers, guards and Airbyte workspaces were there. That report is fixed (it now says it could not check, `tests/test_leftovers.py`), the leftovers were removed by hand with the VM scripts, and the README says to keep the machine awake |
| Everything again, with nothing the rollouts share open to writing (commit `a07a857`, 2026-12-16, `Qwen4-35B-A3B`) | from empty source databases: both tasks loaded; `check_sources.sh` 37 of 37 for `human_resources` and 45 of 45 for `address`; the 16 attacks on the gateway refused; 13 of 13 access checks from inside a rollout, and all five kinds of source readable by Airbyte; Snowflake 53 of 53; do-nothing rollout 0.0, the saved hand solution 1.0. **Two training steps of four rollouts** of `human_resources`: rewards 0.75, 0.75, 1.0, 1.0 then 1.0, 1.0, 1.0, 0.75; all 8 graded, every table loaded through Airbyte in all 8, both groups had differing rewards, both steps applied; about 8 minutes a step on 16 CPUs, $0.64 of Tinker. **One model rollout:** 0.75 in 31 turns. Nothing left behind. Starting from empty databases showed that MongoDB's first set-up failed on a new machine; that is fixed in this commit |
| A full run from nothing with nothing repaired on the way (commit `ecbaacb`, 2026-12-16, `Qwen4-35B-A3B`): a fresh clone, a brand-new VM, the README's commands in one script that stops at the first failure | every step passed, 76 minutes in all. Tests with no credentials and an empty home folder: 616 passed, 7 skipped. VM created, set up and checked in about 23 minutes. Do-nothing rollout 0.0, the saved hand solution 1.0, **one model rollout** 1.0. Snowflake 53 of 53. The VM stopped, resized to 16 CPUs and started again, with `start_sources.sh` waiting for Airbyte. **Two training steps of four rollouts** of `human_resources`: rewards 1.0, 1.0, 1.0, 1.0 then 0.75, 0.75, 1.0, 1.0; all 8 graded, both steps applied, $0.72 of Tinker. Nothing left behind; the VM deleted afterwards. A first pass on another new VM the same day had found what this commit fixes: the new login that Docker needs, the wait for Airbyte after a restart, a README command without `--host`. The Snowflake account was the existing one |
| A rollout reading why its own sync failed, and the log | on the real stack, a scripted rollout with a sync made to fail: reason and logs readable from inside the container (26 of 26 checks), the page's commands work as printed, other rollouts' jobs and the rest of the internal API refused, none of Airbyte's secrets in the records |

**What the training runs were sized for.** They were sized to show the loop
working on real rewards, within a budget of a few dollars a run: groups of
rollouts run side by side on the real stack, each graded by execution, rewards
that differ within a group, an optimizer step applied from them, the next
step sampling from the new weights, and everything removed afterwards. They
were not sized to produce a learning curve. The longest is twelve steps of
four rollouts, 48 rollouts in all, where the studies of section 2 trained on
14,000 and more.

What that run measured: on the one baseline task with differing outcomes, the
mean reward was 0.69 over the first six steps and 0.67 over the last six;
eight rollouts from the base weights gave 0.69 and eight from the trained
weights 0.71 ("before" is the baseline's four rollouts plus the first step's
four). Eight against eight can only separate a gap of about 0.1. Three things
bound what a run of this size can show. The learning rate, 1e-5 from the
cookbook's agent recipe, was not tuned (the cookbook's helper suggests about
5e-4 for this model in supervised training): the weights changed by the same
small amount at every step, about 0.01 nats per token, including two steps
whose rewards were all equal, so that figure is the optimizer's step size.
The reward had little room: one of the task's three data models was right in
none of 57 graded rollouts, which caps the task at 0.83, another was right in
53, and nearly all the difference between rollouts came from the third (right
in 13). And 48 rollouts is very little: the cookbook's simplest example trains
on about 2,000 a step. A data model, or a column, that every rollout misses
came up on two of the first six tasks run (`youtube_analytics` and `amplitude`; the
one rollout of `address` also missed two columns). Such a task gives the
optimizer nothing until some rollout gets it right.

For `youtube__video_report` the cause is one column that the task's
description does not pin down. The description says of
`video_duration_seconds` only "the total duration of the video in seconds",
and the source table of videos has a duration column. All 12 saved
conversations use that column and none works the duration out any other way
(the conversations of the other 45 graded rollouts were not checked). The benchmark's
reference does not: in all 452 of its rows that have a duration, the value is
the average view time divided by the average share of the video watched
(`average_view_duration_seconds / average_view_duration_percentage * 100`),
which is why it wobbles from day to day for the same video (2626.0,
2625.9999999999986). And the table of videos holds almost none of the videos:
it has 3 rows, the view figures cover 102 videos, and 448 of the reference's
454 rows have a duration but no title. So a rollout
that reads the duration from the table of videos gets an empty value where
the reference has a number, in nearly every row. Of the 57 graded rollouts,
15 got every other column of this model right and missed only this one; 12
also had the two weighted averages wrong; 25 did not aggregate to one row per
video and day (1000 rows where 454 are expected); 5 had other faults.

This is not a fault of the grading: the comparison is the benchmark's own,
and the reference is the benchmark's published one. It is a property of the
task. A rollout can still get there, by noticing that the table of videos is
nearly empty and working the duration out from the view figures, but nothing
in the task says so. Checked: the data model rebuilt from the task's source
table, with the duration worked out this way, matches the reference in all 18
columns under the benchmark's comparison; with the duration left empty, that
one column fails and the other 17 match.

The two columns that every `amplitude` rollout misses are the same kind of
thing, read from the reference and the four saved conversations.
`user_created_at` is described as "Event_time (UTC) of the user's first
event". The rollouts computed exactly that, the earliest event time per user.
The reference instead copies the source column `user_creation_time`, whose own
description is that same sentence, and for one user of seven the two differ:
the data holds none of that user's events before December 2021, and the
source column says April. `unique_event_type_id` is described as a key
"derived from event_type_id and project_name" made with dbt's helper, and the
rollouts applied the helper to those two columns of each event. In the
reference the key is empty for the 6 of 10 events that have no event type,
which the helper never returns: it gives a key even when a value is missing.
So the reference made the key per event type and joined it on. (Whether the
four events that do have a type matched is not known; the rollouts' tables
were not kept.) In both cases the rollout did what the description says, and
the reference did something the description does not say. Two of the six
tasks run on the real stack have a column like this.

That run ended with an error after its last step: with `--save-every 1` the
twelfth save reached Tinker's free checkpoint storage limit. The weights were
saved and the optimizer steps were all applied; the last step's line is
missing from the cookbook's metrics. A larger `--save-every` avoids it.

In the first of the earlier two training steps all four rewards were equal, so that
update carried no signal. On the smallest task the larger model is near the ceiling and the
small one near the floor. The one harder task tried so far points at where
the signal is: the larger model loaded everything and got the transformation
wrong. Whether that holds needs baseline rollouts on more tasks, which
`scripts/evaluate.py` runs: the same environment and runner, no optimizer
step, and the same command with saved weights for an "after".

**Where the training signal is.** Rewards are compared within a group of
rollouts of one task, so a task teaches something only when its rollouts end
differently. For this model that is rare on small tasks. Of the first six tasks run,
two were solved by every rollout, one was missed in exactly the same way by
every rollout (`amplitude`: the same two columns, which points at how the
description is read, or at the ground truth, and not at chance), one was
solved by most (`human_resources`), and one gave four different outcomes
(`youtube_analytics`: one rollout ran out of turns, the others differed in
which of the three data models they got right). So a training set has to be
chosen by measurement: tasks at the edge of what the model can do, found with
a baseline like this one, and groups large enough for a different outcome to
show up. A finer reward would not have changed that: the `amplitude` rollouts
agree column for column. The three tasks of the final check, drawn at random,
turned out to be of the useful kind: in all six of their groups the rewards
differed (14 rollouts at 1.0, the rest between 0.5 and 0.83), with every table
loaded each time and the differences in the data models.

Which code each row ran on. The rows that name a commit ran on it. The
side-by-side check, the baseline and the twelve training steps ran before a
rollout could read its failed jobs; the earlier two training steps, the single
scripted rollouts and the attacks ran before a group's rollouts were set up
and removed side by side (section 5); the first two single model rollouts ran
before the gateway refused sources the task does not declare.

Nine of the 100 tasks have been run on the real stack. The last three
(`cs_semester`, `linkedin`, `genes`) were drawn at random from those not yet
run, as a final check, and needed no change to anything:
their data was loaded, the list of names Airbyte may look up was rebuilt, and
they ran. In that run 14 of 24 rollouts scored 1.0 and every group had
differing rewards, so for this model these three tasks sit where training has
something to compare, unlike the two the model always solves and the one it
never can. The other 91 use the
same five kinds of source, all of which the Airbyte check has been verified
for, and all 100 run end to end on the simulated stack, which exercises what
is read from each task's files: its tables, where each must come from, its
data models and its instruction. But each task needs its sources loaded on
the VM and has not been tried there.

## References for section 2

- Li et al., "Exploring Pass-Rate Reward in Reinforcement Learning for Code Generation", arXiv 2605.02944
- Mistral AI, "Magistral", arXiv 2506.10910 (section 7.4.1)
- Wang et al., "Beyond Binary: Turning Partial Success into Dense Verifiable Rewards for Reinforcement Learning in Code Generation" (VeRPO), arXiv 2601.03525
- Wei et al., "SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution", arXiv 2502.18449 (section 3.6)
- Pourreza et al., "Reasoning-SQL: Reinforcement Learning with SQL Tailored Partial Rewards for Reasoning-Enhanced Text-to-SQL", arXiv 2503.23157 (table 1)
- Yao et al., "Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL", arXiv 2505.20315 (sections 3, 4.2 and 6)
- "WorkForceAgent-R1: Incentivizing Reasoning Capability in LLM-based Web Agents via Reinforcement Learning", arXiv 2505.22942 (section 5.4)
- Mehta et al., "Cross-Benchmark Transfer from RL on Agentic Coding Tasks", arXiv 2610.00890 (the smallest training run cited: about 14,000 rollouts)
