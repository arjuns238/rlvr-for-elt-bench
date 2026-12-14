# An ELT-Bench environment for RL with verifiable rewards: design

This is the design of the environment in this repository: what a rollout is,
how it is rewarded, how the pieces fit together, which ways of cheating were
found and closed, and where the time goes. Numbers are from runs on
2026-12-13 and 14 unless marked as estimates. The README has the commands.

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
- **A failed grading is not a zero.** If the warehouse or Airbyte cannot be
  read, the rollout is dropped from its group instead of being trained on as a
  failure.
- **The benchmark's own numbers are logged next to the reward**, so a rollout
  the benchmark would count and this reward does not shows up as a difference.

What the surrounding loop adds (the Tinker cookbook's defaults): a rollout
that hits its turn limit is still graded on what it left; one that runs out of
context, or whose reply cannot be parsed twice in a row, gets -0.1 ungraded.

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
| `elt_env/airbyte.py` | Reads Airbyte's records and turns them into what the reward checks. |
| `elt_env/dataset.py`, `scripts/train.py` | Batches of task groups for the cookbook's training loop. |
| `scripts/vm/` | Everything that runs on the VM: installing Airbyte, loading sources, starting and removing a rollout, the guard and the gateway. |

**Each rollout gets its own:** warehouse database with a user and role that
can reach only it, Airbyte workspace, container, and a guard process that
decides what the container can reach. All are removed afterwards, whether or
not the rollout was graded.

**Adding a warehouse.** The environment never names Snowflake. It is handed a
destination and asks it eight things (`elt_env/destination.py`): make and drop
a rollout's private space, list the ones that exist, what to write into the
task's config for it, whether an Airbyte destination points at it, the
warehouse's addresses, the content check, and reading one data model. Another
warehouse is one more file with those methods. The isolation rule (one rollout
cannot reach another's space) is stated there once and checked by a probe each
warehouse has to pass. The benchmark itself has every task for Redshift and
Databricks as well; the tests run whole groups under both names with a
stand-in destination, and the task files, the prompt wording and the config
section all follow the name. No real destination for either has been written.

**Why the trainer runs on the laptop.** Grading needs the ground truth and a
login that can create and drop databases. Neither is on the VM, where
model-written commands run.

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
| Change a source table, so that everyone's content check compares against the wrong data | Sources are fingerprinted when a rollout starts and when it is graded; on a mismatch nothing is graded, and no later group of the run is started until the source is reloaded | tests; a scripted rollout that changed one source row on the real stack was not graded |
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

The probes can be run again: `scripts/probes/source_probe/` (inside a rollout,
through `scripts/scripted_rollout.py`), `scripts/vm/cluster_reach.sh` (what
Airbyte's cluster can reach) and `scripts/snowflake/probe_cross_rollout_access.py`.

A cost of the gateway: a rollout sees whether a sync succeeded but not why it
failed. The gateway passes on a job's status and refuses Airbyte's job logs
and schema-discovery requests, which the benchmark's own agent can read with
the admin login. One training rollout had every sync fail and saw only
"failed" five times. Letting a rollout read the logs of its own jobs would
give that feedback back; it has not been built.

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
- **Source tampering is detected, not prevented.** The benchmark gives a
  rollout logins that can write to the sources. A run that starts on sources
  that were already changed is not noticed by the fingerprint; it shows as a
  correct solution failing the content check
  (`scripts/scripted_rollout.py --policy solution`).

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
  would also stop one slow rollout holding up the step. Not tried.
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
- **A rollout that outlives its time limit is dropped**, not scored, and each
  rollout's sync durations and the environment's own set-up and grading times
  are logged with its grade, so an overloaded run can be recognised.
- **Token cost is small if the conversation is trained on once.** That depends
  on the model's prompt format: one that removes earlier reasoning from the
  conversation makes every turn a separate training example (20 times the
  tokens for a 50-turn rollout). The training script warns when that happens.

## 6. What has been run

| Check | Result |
|---|---|
| Tests, no credentials, network refused | pass (about 320). Whole scripted groups through the cookbook's rollout runner on a simulated stack: every one of the 100 tasks, the benchmark's other two warehouse names, rollouts that fail or hang, a run stopped half way, and a group's rewards turned into the optimizer's inputs by the cookbook's own functions. Breaking the reward or the cleanup on purpose makes them fail. |
| Official grader replay | this reward reaches the official verdicts on a hand-solved task, column by column |
| Scripted rollouts on the real stack | do-nothing 0.0, correct solution 1.0, nothing left behind |
| Deliberate attacks on the real stack | Airbyte pointed at the published answers (by name, by number, hidden in other settings, by changing a declared source afterwards), a changed source row, other Airbyte workspaces: each stopped as section 4 says |
| One model rollout, `human_resources` (3 tables, 2 models) | `Qwen4-35B-A3B`: 1.0 (an earlier one: 0.75) |
| One model rollout, `address` (9 tables from all five kinds of source, 1 model) | `Qwen4-35B-A3B`: 0.5, every table loaded through Airbyte, the data model wrong |
| Four rollouts at once, set up and removed side by side | four scripted correct solutions: 1.0 each, set up in 12 s, nothing left behind; four rollouts of a task that needs the API connector published per workspace: the same |
| Baseline of four more tasks, 4 rollouts each, no training | `trains` and `instagram_business`: 1.0 every time. `amplitude`: 0.67 every time, the same 2 of 54 columns wrong. `youtube_analytics`: 0.83, 0.67, 0.67, 0.5 |
| Twelve training steps on `youtube_analytics`, 4 rollouts each, with 8 rollouts before and 8 after | 45 of 48 rollouts graded. Mean reward 0.69 in the first half, 0.67 in the second; before 0.69, after 0.71. No learning visible. 10 of 12 groups had differing rewards; 3 h 40 min; about $4.60 |
| Two training steps, 4 rollouts each, with the gateway's source rule in place | rewards 1.0, 1.0, 1.0, 1.0 then 0.75, 1.0, 1.0, 1.0; all 8 graded; both steps applied; about 10 minutes a step on 16 CPUs; $0.70; no source refused by the gateway. (An earlier run: 1.0, 1.0, 1.0, 0.5 then 1.0, 1.0, 0.75, 1.0.) |
| One step, small model | `Qwen3.5-4B`: 0, 0, 0, 0.17 |

**Does the model learn?** Not visibly, in what could be afforded. Twelve steps
of four rollouts on the one baseline task with differing outcomes left the
reward where it was (0.69 before, 0.71 after, eight rollouts each, which can
only separate a gap of about 0.1; "before" is the baseline's four rollouts
plus the first step's four, all from the base weights). Three things limit
what such a run can show. The learning rate, 1e-5 from the cookbook's agent
recipe, was not tuned: the weights changed by the same small amount at every
step, including two steps whose rewards were all equal, so that figure is the
optimizer's step size and not a sign that the reward steered anything.
The reward had little room: one of the task's three data models was right in
none of 57 graded rollouts, which caps the task at 0.83, another was right in
53, and nearly all the difference between rollouts came from the third (right
in 13). And 48 rollouts is very little: the cookbook's simplest example trains
on about 2,000 a step. A data model, or a column, that every rollout misses
came up on two of the six tasks run (`youtube_analytics` and `amplitude`; the
one rollout of `address` also missed two columns). Whether that is the model reading the
description one way or the ground truth being unreachable from the
description has not been looked into; either way such a task gives the
optimizer nothing until some rollout gets it right.

The earlier two training steps show that the loop runs on real rewards. They do not show
learning, and in the first of the two all four rewards were equal, so that
update carried no signal. On the smallest task the larger model is near the ceiling and the
small one near the floor. The one harder task tried so far points at where
the signal is: the larger model loaded everything and got the transformation
wrong. Whether that holds needs baseline rollouts on more tasks, which
`scripts/evaluate.py` runs: the same environment and runner, no optimizer
step, and the same command with saved weights for an "after".

**Where the training signal is.** Rewards are compared within a group of
rollouts of one task, so a task teaches something only when its rollouts end
differently. For this model that is rare on small tasks. Of the six tasks run,
two were solved by every rollout, one was missed in exactly the same way by
every rollout (`amplitude`: the same two columns, which points at how the
description is read, or at the ground truth, and not at chance), one was
solved by most (`human_resources`), and one gave four different outcomes
(`youtube_analytics`: one rollout ran out of turns, the others differed in
which of the three data models they got right). So a training set has to be
chosen by measurement: tasks at the edge of what the model can do, found with
a baseline like this one, and groups large enough for a different outcome to
show up. A finer reward would not have changed that: the `amplitude` rollouts
agree column for column.

The side-by-side check and the baseline ran on the code as it is; the other
real-stack rows were run before a group's rollouts were set up and removed
side by side (section 5).

Six of the 100 tasks have been run on the real stack. The other 94 use the
same five kinds of source, all of which the Airbyte check has been verified
for, and all 100 run end to end on the simulated stack, which exercises what
is read from each task's files: its tables, where each must come from, its
data models and its instruction. But each task needs its sources loaded on
the VM and has not been tried there.
