# rlvr-for-elt-bench

A reinforcement-learning environment for
[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on the
[Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).

In each rollout a language model is given an ELT-Bench task and a shell. It
has to configure Airbyte through Terraform to load the task's source tables
into a warehouse, write dbt models for the data models the task asks for, and
stop. The environment then reads the warehouse and Airbyte's records and
returns a reward. The design, the reward's rules and the ways of cheating that
were closed are in [docs/design.md](docs/design.md).

## The three things to run

### 1. Tests, with no credentials

```bash
# needs git and uv (https://docs.astral.sh/uv/getting-started/installation/)
scripts/setup_benchmark.sh      # fetches ELT-Bench at the pinned commit into third_party/ (no account needed)
uv sync                         # uses Python 3.11 (.python-version), which uv downloads if it is missing
uv run pytest
```

About 490 tests, a minute and a half. They need no account, no key and no network:
every test runs with outside connections refused. `.github/workflows/tests.yml`
runs the same three commands on Linux at every push.

`tests/test_integration.py` is the end-to-end one. It runs whole groups of
rollouts through the cookbook's own rollout runner and this environment, with
a scripted policy in place of the model and a small simulated stack in place
of the VM, the warehouse and Airbyte. The reward is the real one, so different
behaviour earns different rewards: loading through Airbyte and building both
models scores 1.0, doing nothing 0.0, writing the tables directly 0.0.
`uv run pytest tests/test_integration.py -v` lists what it checks:

- **every task**: each of the benchmark's 100 tasks runs end to end, with its
  own tables, sources, data models and instruction read from the benchmark;
- **other warehouses**: the same environment under the benchmark's other two
  warehouse names, with nothing else changed;
- **behaviour**: the rewards above, and a group whose rollouts behave
  differently;
- **what the model sees**: the official instruction, and the output of its
  own commands;
- **when things fail**: a rollout that cannot be graded or hangs is dropped
  and the rest of its group goes on; everything is removed in every case;
- **towards training**: a group's rewards become the per-token numbers the
  optimizer is given, through the cookbook's own functions.

| Other test file | What it covers |
|---|---|
| `test_reward.py` | each rule of the reward on a small example |
| `test_env.py` | one group's set-up, tool, grading and cleanup, including a run stopped half way |
| `test_airbyte.py`, `test_gateway.py` | reading Airbyte's records; the gateway that keeps only declared sources and lets a rollout read the record and log of its own jobs; the page that documents this |
| `test_snowflake.py` | what the Snowflake destination asks Snowflake to do, against a recording connection; that every destination has the same methods |
| `test_conformance.py` | the checks every destination has to pass, run against a small warehouse kept in memory with one flaw at a time: each flaw must fail exactly the checks it breaks |
| `test_leftovers.py` | the report on what a run left behind: it names what is left, and when the VM cannot be asked it says so instead of "nothing left behind" |
| `test_destination.py` | every place outside the destination file that depends on the warehouse: the lookup by name, the task files a rollout is given (the real start script, run against a made-up home folder), the API connector's version, the content check |
| `test_dataset.py`, `test_scripts.py` | the training batches; cutting a training run short; the evaluation summary; the timing breakdown |
| `test_official.py`, `test_sandbox.py`, `test_dry_run_parity.py` | the benchmark's own code as used here; running commands; replay of a hand-solved task against the official grader |

Seven tests replay records of real runs that are kept out of git; they are
skipped on a fresh clone.

### 2. One rollout of an official task with a real model

```bash
uv run --extra snowflake python scripts/model_rollout.py --host azureuser@<vm address>
```

This samples `Qwen/Qwen4-35B-A3B` on Tinker, lets it work on `human_resources`
in a container on the VM, grades what it left in Snowflake, prints both the
reward the environment paid and the grade, and removes everything again. It
needs the set-up under "The real stack" below, and spends a few cents of Tinker
credit.

To see the same path without a model:
`scripts/scripted_rollout.py --policy nothing` must score 0.0.

### 3. Training steps on real rewards

```bash
uv run --extra snowflake python scripts/train.py --host azureuser@<vm address> --steps 2 --group-size 4 --loss-fn ppo
```

Each step runs a group of rollouts of a task at the same time, grades each one,
centres the rewards within the group and takes one optimizer step on Tinker.
A group of four needs a 16-CPU VM (see "Capacity").

**Keep the machine that runs these commands awake and connected for the whole
run.** The rollouts' commands and the grading go from this machine to the VM
over SSH, so a laptop that goes to sleep stops the run where it is: rollouts
are dropped, their step is lost, and the cleanup cannot reach the VM. On
macOS, put `caffeinate -i` in front of the command and leave the lid open; or
run everything on the VM itself (see "Everything on one machine"). Every
command ends by saying what was left behind. If it could not ask the VM, it
says so ("COULD NOT CHECK ...") and names the two scripts that remove what is
there; it does not report "nothing left behind" on no answer.

For a run of many steps, `--save-every 5 --keep-checkpoint` saves the weights
on the way (a run that dies goes on from there with `--log-path <its folder>`;
do not save every step, Tinker's free checkpoint storage ran out at the
twelfth save),
`--compute-post-kl` logs how far each update moved the model,
`--stop-after-equal-groups 4` stops a run whose groups keep coming out with
equal rewards, and `--time-limit` has to be raised above its two hours.

To try the training loop itself for a few cents, with nothing real behind it:

```bash
uv run python scripts/train.py --stand-ins --steps 2 --group-size 4 --max-turns 2
```

Do this first for any new model and read the line "tokens trained on". If it
is several times the size of the rollouts' final prompts, the model's prompt
format makes every turn a separate training example and training costs many
times more; pick another format with `--renderer-name`.

### Measuring a model, without training

```bash
uv run --extra snowflake python scripts/evaluate.py --host azureuser@<vm address> --task human_resources --rollouts 8
```

The same environment and rollout runner as training, no optimizer step. Use it
before training to find tasks where rewards differ between rollouts (a task
every rollout solves gives the optimizer nothing), and after training with
`--checkpoint <sampler path>` for the "after" to put next to the "before".
`python3 scripts/time_breakdown.py runs/train/<time>` shows where each rollout
of a training run spent its time.

## What has been run

| Check | Result |
|---|---|
| Tests | pass |
| Scripted rollouts on the real stack | do-nothing 0.0; a correct solution 1.0; nothing left behind |
| Deliberate attacks on the real stack | Airbyte pointed at the published answers, by name, by numeric address, hidden in other settings, or by changing a declared source afterwards: refused by the gateway and the source removed (16 of 16 cases as intended). A source row changed: the rollout was not graded. Other workspaces through the gateway: refused. |
| One model rollout of `human_resources` (3 tables, 2 data models) | `Qwen4-35B-A3B` scored 1.0 (24 turns, about 6.5 minutes, under $0.10) |
| One model rollout of `address` (9 tables from all five kinds of source, 1 data model) | `Qwen4-35B-A3B` scored 0.5: every table loaded through Airbyte, the data model wrong (58 turns, 14 minutes, under $0.30) |
| Four rollouts at once, set up and removed side by side | four scripted correct solutions of `human_resources`: set up in 12 s together (32 to 36 s when started one after another), all four 1.0, removed in about 5 s (16 to 17 s before), nothing left behind. Four rollouts of `address`, each publishing the API connector into its own workspace at the same time: set up, graded and removed, nothing left behind |
| Baseline of four more tasks, 4 rollouts each, no training (`scripts/evaluate.py`, `Qwen4-35B-A3B`) | `trains` 1.0, 1.0, 1.0, 1.0; `instagram_business` 1.0, 1.0, 1.0, 1.0; `amplitude` 0.67 four times (the same 2 of 54 columns wrong each time); `youtube_analytics` 0.83, 0.67, 0.67, 0.5. All 16 graded, every table loaded through Airbyte, nothing left behind |
| Twelve training steps on `youtube_analytics`, 4 rollouts each (`Qwen4-35B-A3B`, `ppo`, learning rate 1e-5, 16 CPUs), with 8 rollouts before (the baseline's four plus the first step's four, all from the base weights) and 8 after | 48 rollouts started, 45 graded (2 dropped by the 30-minute limit, 1 ended by the cookbook's loop without grading). Mean reward 0.69 over steps 0 to 5 and 0.67 over steps 6 to 11. Before, from the base weights: 0.69. After, from the trained weights: 0.71. **No learning is visible**, and 8 rollouts against 8 could only show a gap of about 0.1 or more. 10 of the 12 groups had rewards that differed, set-up took 9 to 11 s a step, nothing was left behind. 3 h 40 min, about $4.60 of Tinker |
| Two training steps, 4 rollouts of `human_resources` each (`Qwen4-35B-A3B`, `ppo`, 16 CPUs) | rewards 1.0, 1.0, 1.0, 1.0 then 0.75, 1.0, 1.0, 1.0; all 8 rollouts graded; both steps applied; about 10 minutes a step; $0.70 of Tinker; no source refused by the gateway; nothing left behind |
| Final check (commit `ac9d648`): three tasks drawn at random from those not yet run (`cs_semester`, `linkedin`, `genes`), six training steps (`Qwen4-35B-A3B`, `ppo`, 16 CPUs) | six steps, each one group of four rollouts, each task twice. Rewards: `linkedin` 0.5, 1.0, 1.0, 0.5 then 1.0, 0.5, 1.0, 1.0; `genes` 1.0, 1.0, 0.5, 1.0 then 1.0, 1.0, 1.0, 0.5; `cs_semester` 0.83, 0.83, 1.0, 1.0 then 0.67, 0.83, 0.5, 1.0. All 24 rollouts graded, every table loaded through Airbyte in every one, all six groups had differing rewards, all six steps applied; 10 to 21 minutes a step, 97 minutes in all, $3.15 of Tinker; no source refused; nothing left behind. One rollout had five syncs fail, read the reason at the documented address, rewrote its destination and scored 1.0 |
| After the warehouse plumbing and the grading of every ending (commit `156cab1`): the changed VM scripts on the real stack, no model | scripts on the VM identical to the commit by checksum; `setup_airbyte_connector.sh address snowflake` ran through; one do-nothing rollout of `address` (nine tables, one behind the API): set up in 21 s with the API connector published by the new publisher, reward 0.0, nothing left behind. No model rollout or training step has run on the real stack with this code: the final check above is of commit `ac9d648` |
| The same code with a real model on Tinker, on stand-ins (no VM): the README's two commands, and a training step with the per-turn token limit set to 8 to force the cut-off ending | two training steps applied (rewards differed in both groups, 15,025 tokens trained on, under 2 cents); one model rollout ran 9 turns and was graded; in the forced run all four rollouts were ended by the cookbook at the token limit, all four were graded by the reward function (0.5, 0.5, 0.5, 1.0 from the stand-in), none below zero, and the step applied. Stand-in grades are not results |
| The README followed from nothing: a fresh clone and a second, new VM (2026-12-15, 42 minutes of a 4-CPU VM, deleted afterwards) | three things failed as written and are fixed: the copy step needed a folder that did not exist yet, the VM scripts were not marked executable, and the scripts' own usage lines disagreed with the README. After that every step ran through. From the fresh clone against the new VM: do-nothing rollout of `human_resources` 0.0, the saved hand solution 1.0 (every table loaded through Airbyte, both models right), nothing left behind. The Snowflake account was the existing one; its set-up from nothing was not repeated |
| Everything on one machine: the repository cloned on that VM, `--host azureuser@localhost` | do-nothing rollout 0.0 and the saved solution 1.0, nothing left behind |
| The README's second and third commands on the final code (commit `95f965f`, 2026-12-15, `human_resources`, `Qwen4-35B-A3B`, 16 CPUs) | **One model rollout:** ran its 60 turns, was graded 0.33 (two tables loaded through Airbyte, the one on S3 not, no data model built: the model spent its turns on that source's settings, and read why its sync failed at the documented address), nothing left behind. The saved hand solution scored 1.0 on the same VM straight after, so the stack was sound. **Two training steps of four rollouts (`ppo`):** rewards 1.0, 1.0, 1.0, 0.75 then 0.75, 0.75, 1.0, 1.0; all 8 graded, every table loaded through Airbyte in all 8, both groups had differing rewards, both steps applied; 12 and 13 minutes a step, $0.77 of Tinker; nothing left behind (checked with the corrected report of the next row, which was in the working tree for these two steps; the environment's code was otherwise that commit). Not evidence of learning. Every rollout ended by itself, so the grading of rollouts the cookbook ends has still only run on stand-ins |
| The first attempt at those two training steps, cut off | the laptop went to sleep in the second step and came back on another network address, which the VM's firewall refused. The first step had applied (1.0, 0.75, 0.75, 1.0); the second did not: three rollouts were graded 1.0 and the fourth was 28 minutes into its 30 when the laptop slept. Its log has the cleanup's warnings that the VM could not be reached. The cleanup could not reach the VM, and the run still ended with "nothing left behind" while four containers, guards and Airbyte workspaces were there. That report is fixed (it now says it could not check, `tests/test_leftovers.py`), the leftovers were removed by hand with the VM scripts, and the README says to keep the machine awake. The VM ran at 16 CPUs for 4.8 hours in all, not the 45 minutes planned |

Which state of the code each row ran on: the final check ran on the code as it is; the side-by-side check, the baseline
and the twelve training steps ran before a rollout could read its failed jobs. The two training steps, the single scripted
rollouts and the attacks were run before a group's rollouts were changed to be
set up and removed side by side instead of one after another. The two single
model rollouts were run before the gateway learned to refuse sources the task
does not declare. An earlier training run, before the gateway existed, gave
1.0, 1.0, 1.0, 0.5 then 1.0, 1.0, 0.75, 1.0.

Neither training run shows the model learning. The two-step run shows the
loop running on real rewards (in its first step all four rewards were equal,
so that update carried no signal). The twelve-step run was the attempt to see
learning, on the one task of the baseline whose rollouts ended differently:

- **The reward had little room to move.** One of the task's three data models
  (`youtube__video_report`) was right in none of 57 graded rollouts, before,
  during or after training, which caps the task at 0.83. The cause is one
  column the task's description does not pin down: the reference works the
  video's duration out from the view figures, and the rollouts whose
  conversations were kept (12) all read it from the table of videos, which
  holds 3 of the 102 videos (`docs/design.md`, section 6). A second was right in
  53 of 57. Almost all the difference between rollouts came from the third,
  right in 13 of 57.
- **48 rollouts is very little.** The cookbook's simplest example trains on
  about 2,000 a step.
- **The learning rate was not tuned.** 1e-5 is what the cookbook's agent recipe
  uses; its helper suggests about 5e-4 for this model in supervised training.
  The weights changed by about the same small amount at every step (0.01 nats
  per token), including the two steps whose rewards were all equal, so that
  figure is the optimizer's step size and says nothing about the reward.
- **What it does show:** twelve steps in a row of four rollouts each, graded
  and cleaned up on the real stack, with saved weights that a separate run
  sampled from afterwards.

The run ended with an error after its last step: with `--save-every 1` the
twelfth save reached Tinker's free checkpoint storage limit. The weights were
saved and the optimizer steps were all applied; the last step's line is
missing from the cookbook's metrics. Use a larger `--save-every`.

**One slow rollout holds up its whole step, and that cost about 40% of this
run.** Seven steps took 8 to 12 minutes; five took 25 to 31, each waiting for a
single rollout. One of those scanned every port of the Docker host from inside
its container until the ten-minute command limit stopped it (it found
nothing); one had every sync fail and kept retrying; two ran to the 30-minute
limit and were dropped. With `--rollout-time-limit 900` those five steps would
have ended at 15 minutes, at the price of three more rollouts dropped.

**A rollout could not see why a sync failed.** Airbyte's public API says only
that a job failed; the reason is in its internal API, which the gateway keeps
closed. The rollout whose syncs all failed saw "failed" five times and looked
for a log at addresses Airbyte does not have. (Its three siblings synced at
the same time, so the fault was probably in its own configuration; Airbyte's
reason was not in the saved records either.) A rollout can now read the
record and the log of its own jobs through four read-only addresses of
Airbyte's internal API, and its workspace has a page that shows how
(`documentation/job_logs.md`); the saved evidence keeps the reasons. See
`docs/design.md`. Checked on the real stack with a sync made to fail: the
rollout read the reason and the logs, and everything else stayed refused.
Airbyte still had the training run's records: that rollout had misspelled the
warehouse's host name by one letter, which the reason states.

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

## The reward, in short

```
reward = 0.5 x (share of source tables loaded)
       + 0.5 x (share of data models right)     if every table is loaded, else + 0
```

A table is loaded when the benchmark's own content check says it is identical
to its source and Airbyte has a valid record of loading it. A data model is
right when the benchmark's own comparison function says it matches the ground
truth. Nothing in between earns credit. `elt_env/reward.py` has the rules and
`tests/test_reward.py` shows each one on a small example.

The grader decides the reward however a rollout ends. The cookbook's loop ends
a rollout by itself when a reply is cut off at the token limit, the
conversation outgrows the context window or a reply cannot be read, and by
default gives it -0.1 without grading. Here those rollouts are graded on their
warehouse like any other, and the cookbook's flat rewards are set to zero.

## Layout

| Path | What is there |
|---|---|
| `elt_env/reward.py` | The reward, as a function of evidence. |
| `elt_env/official.py` | The only file that touches the benchmark's code. |
| `elt_env/env.py` | One group of rollouts: set-up, the shell tool, grading, cleanup. |
| `elt_env/sandbox.py` | Running commands in a rollout's container, over SSH. |
| `elt_env/destination.py`, `elt_env/snowflake.py` | What a warehouse must provide and what adding one takes, and Snowflake's version. |
| `elt_env/conformance.py` | The checks every destination has to pass; `scripts/check_destination.py` runs them on a real account. |
| `elt_env/airbyte.py` | Reading Airbyte's records. |
| `elt_env/dataset.py` | Batches of task groups for the cookbook's training loop. |
| `elt_env/standins.py` | Stand-ins for the VM, warehouse and Airbyte, for tests. They work for every task and warehouse name. |
| `scripts/` | The commands above (`model_rollout.py`, `train.py`, `evaluate.py`, `scripted_rollout.py`, `time_breakdown.py`), `rollouts_page.py` (one HTML page for reading a training run's rollouts turn by turn, with secrets masked), plus set-up scripts for Azure, Snowflake and the VM. |
| `tests/` | The tests. |
| `docs/design.md` | The design. |

## The real stack

A real rollout needs three things outside this repository.

**A Linux VM** that runs Docker, Airbyte 1.5.1 and the benchmark's source
containers. `scripts/azure/vm.sh` creates, starts, stops and resizes one on
Azure. First copy this repository's VM scripts to it, from the laptop, and
again whenever they change. They have to be at `~/elt-env/scripts/vm/`, with
their subfolder `documentation/`; the scripts call each other from there, and
a rollout cannot start without them:

```bash
ssh azureuser@<vm address> 'mkdir -p elt-env/scripts'      # the first time
rsync -az scripts/vm/ azureuser@<vm address>:elt-env/scripts/vm/
```

`vm.sh create` opens SSH to the address you create it from and to nothing
else. If SSH to the VM later times out, your address has changed:
`scripts/azure/vm.sh allow-ssh` points the rule at the current one. Any other
Linux machine you can reach over SSH works as well; nothing here depends on
Azure or on the user name `azureuser`, which is only what `vm.sh` creates.

Then on the VM, from `~/elt-env`, in this order:

```bash
scripts/vm/install_base.sh
scripts/vm/install_airbyte.sh
scripts/vm/download_benchmark.sh
scripts/vm/start_sources.sh <task>          # once per task, and again after every restart of the VM
scripts/vm/setup_airbyte_connector.sh       # after push_snowflake_credential.sh, which runs on the laptop (see below)
scripts/vm/build_agent_image.sh             # builds elt-swe and elt-swe:restricted
```

Each script's first lines say what it does and what it needs. On a new 4-CPU
VM they took about 22 minutes in all: the base install 1.5, Airbyte 11, the
benchmark and its data 2.5, one task's sources 1.5, the connector a few
seconds, the two images 4.5. Then, from the laptop, the list of names Airbyte
may look up:

```bash
uv run --extra snowflake python scripts/airbyte_allowlist.py <task> ... > allowed_names.txt
# copy it to the VM, then on the VM: scripts/vm/airbyte_dns.sh restrict allowed_names.txt
```

**Everything on one machine.** The commands above can also be run on the
Linux machine itself, with `--host <user>@localhost`. That needs three things
there: this repository cloned and `uv` installed; the VM scripts copied to
`~/elt-env/scripts/vm/` as above (`rsync` to `<user>@localhost` works); and
SSH from the machine to itself without a password
(`ssh-keygen -t ed25519`, then append `~/.ssh/id_ed25519.pub` to
`~/.ssh/authorized_keys`, then `ssh <user>@localhost true` once to accept the
host key). The grading credential then sits on the machine where the model's
commands run, inside containers that cannot read the host's files; the
two-machine set-up keeps it off that machine altogether.

**A Snowflake account.** `scripts/snowflake/bootstrap.sh` prints SQL for the
account's owner to run once; `scripts/snowflake/setup_account.py` does the
rest and writes `snowflake_credential.json`, which git ignores.
`scripts/vm/push_snowflake_credential.sh` copies the part the benchmark's own
set-up scripts expect to the VM. `scripts/check_destination.py --destination snowflake`
checks that one rollout cannot reach another's database, with the other checks
every destination has to pass (it makes and drops two temporary rollout spaces).

**A Tinker API key**, as `TINKER_API_KEY` in `.env` (see `.env.example`).

The ground truth for the tasks you run is fetched with
`uv run python scripts/download_ground_truth.py <task> ...`.

## Capacity

A rollout mostly waits on Airbyte, and Airbyte's syncs need CPU. One rollout
at a time fits on 4 CPUs. Four at once need about 16: on 4 CPUs they took
three to four times longer and one correct solution was cut off by a time
limit. These figures are for `human_resources`, which has three tables. A
task with more tables runs more syncs: one rollout of `address` (nine tables)
took 14 minutes on 4 CPUs.

## Supported tasks and warehouses

- **Warehouse:** Snowflake. The environment does not name it. The scripts
  that run rollouts or prepare for them (`train.py`, `evaluate.py`,
  `model_rollout.py`, `scripted_rollout.py`, `airbyte_allowlist.py`,
  `download_ground_truth.py`) take `--destination` (default `snowflake`), and
  the task files, the input folder on the VM, the API connector's version and
  the ground truth all follow that name by the benchmark's own naming. Another warehouse adds one
  file implementing `elt_env/destination.py`, one line in `make_destination`
  there, the benchmark's content check for it pinned in `elt_env/official.py`,
  its own account set-up scripts, and a small kit for the checks every
  destination has to pass (the top of `elt_env/destination.py` lists these).
  `scripts/check_destination.py --destination <name>` runs those checks on
  the real account: that one rollout cannot read, copy or change another's
  tables, that a rollout is handed nothing of the grading login, that an
  empty space is not graded as loaded, and that nothing is left behind.
  Snowflake passes all 43. The benchmark has every task for Redshift and Databricks too;
  the tests run the environment under both names with a stand-in destination
  and check each place the name is used (`tests/test_destination.py`). No
  real Redshift or Databricks destination has been written, so no rollout has
  run on either. A few helpers for checks done by hand are Snowflake's only:
  `scripts/vm/grade_official.sh` (the official grader on one database),
  `scripts/task_overview.py` (reads the Snowflake copy of the task files),
  `scripts/time_breakdown.py` (recognises warehouse queries by Snowflake's
  tools) and the probes under `scripts/probes/`.
- **Tasks:** the Airbyte check has been verified on real records for all five
  kinds of source the benchmark uses (Postgres, MongoDB, files on S3, flat
  files, and the benchmark's REST API connector, which is published into each
  rollout's own Airbyte workspace). Nine of the 100 tasks have been run end to
  end on the real stack: `human_resources`, `address`, `amplitude`, `trains`,
  `instagram_business`, `youtube_analytics` and, drawn at random for a final
  check, `cs_semester`, `linkedin` and `genes`. All 100 run end to
  end on the simulated stack, which checks what is read from each task's
  files, not its real sources. Each task needs its sources loaded on the VM
  (`scripts/vm/start_sources.sh <task>`), its ground truth downloaded, and its
  flat-file hosts on Airbyte's list of allowed names.

## Known limits

- A rollout can only have Airbyte sources that the task declares; its gateway
  removes any other and says why. That rule fixes the connector and the
  settings that say where it reads from. A connector setting that redirects it
  in some way the rule does not list would get through.
- Airbyte's own network is limited by name only: from inside its cluster a
  numeric address can be reached. A rollout cannot give Airbyte such a source,
  so this matters only if the rule above has a mistake.
- A rollout that changes a source table is detected, not prevented: it is not
  graded, and later groups of the run refuse to start until the source is
  reloaded with `scripts/vm/start_sources.sh <task>`.
- Data models earn nothing when Airbyte's records show a load from a source
  that is none of the task's own. This is a backstop behind the gateway's
  rule and has never fired. It cannot see a source that was deleted afterwards.
- A rollout that deletes its own Airbyte pipeline before it ends loses the
  credit for loading: Airbyte no longer says where a deleted source read from.
- A rollout can read why its own sync failed, and the log, but cannot test a
  connection before syncing: Airbyte offers that only on its internal API,
  which stays closed apart from four addresses that read one job.
- Each rollout's `documentation` folder has one page the benchmark does not
  have (`job_logs.md`). A model evaluated elsewhere will not find it there.
- A reply without a tool call ends a rollout. A weak model that answers with a
  plan and no command scores zero for that reason alone.
