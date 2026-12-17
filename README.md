# rlvr-for-elt-bench

A reinforcement-learning environment for
[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on the
[Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).
A language model is given a data-engineering task and a shell, builds the
whole pipeline on a real Airbyte and a real warehouse, and is rewarded for
what the warehouse holds at the end.

This page describes the environment first, then
[the three things to run](#the-three-things-to-run), then
[how to set up the real stack](#the-real-stack). The full design, with the
reasons, the ways of cheating that were closed and what has been run, is in
[docs/design.md](docs/design.md).

## The environment

One rollout is one attempt at one ELT-Bench task:

1. **Set-up.** The rollout gets its own container, its own warehouse database
   with a login that reaches only that database, and its own Airbyte
   workspace. The container holds the task's folder: the description, the
   connection details and the documentation.
2. **The model works.** It is shown the benchmark's own instruction and has
   one tool, a shell. It reads the task, configures Airbyte through Terraform,
   runs the syncs that load the source tables, then writes and runs dbt models
   for the tables the task asks for. It sees the output of every command, so
   it can find and fix its own mistakes.
3. **The end.** The rollout ends when the model stops calling the tool, or at
   a limit (in training 50 turns or 30 minutes, unless set otherwise).
4. **Grading.** The container is paused, and the environment reads the
   warehouse and Airbyte's records and computes the reward.
5. **Cleanup.** Everything made for the rollout is removed, whether or not it
   was graded.

### Features

- **The benchmark's own tasks and grading.** All 100 tasks are read from
  ELT-Bench at a pinned commit, and its own functions decide what is right.
- **Reward from execution.** The reward depends on what is in the warehouse
  and in Airbyte's records, not on what the model says it did.
- **Loading has to go through Airbyte.** Writing the tables straight into the
  warehouse earns nothing.
- **Rollouts are kept apart.** A group runs side by side on one VM. A rollout
  cannot open another's database or workspace, can only read the shared
  sources, and never holds the login used for grading.
- **Running out is graded too.** A rollout that runs out of turns, tokens or
  time is graded on what it left, like any other.
- **Feedback for debugging.** The model can read the record and log of its own
  Airbyte syncs, so it can see why one failed.
- **The warehouse is a plug-in.** Snowflake is supported. Another warehouse is
  one file with nine methods plus its set-up, and `scripts/check_destination.py`
  tests it on a real account before any training
  ([details](#supported-tasks-and-warehouses)).
- **Training on the cookbook's loop.** Groups of rollouts of the same task,
  rewards centred within the group, one optimizer step on Tinker per batch.
- **Testable without accounts.** The same environment runs on stand-ins for
  the VM, the warehouse and Airbyte, with no key and no network.

### The reward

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
A rollout that reaches its time limit is graded the same way. Only a failure
on our side (the warehouse, Airbyte, the VM or Tinker not answering) leaves a
rollout without a grade; it is then left out of its group, and the end of the
run names it and the reason.

## The three things to run

### 1. Tests, with no credentials

```bash
# needs git and uv (https://docs.astral.sh/uv/getting-started/installation/)
scripts/setup_benchmark.sh      # fetches ELT-Bench at the pinned commit into third_party/ (no account needed)
uv sync                         # uses Python 3.11 (.python-version), which uv downloads if it is missing
uv run pytest
```

About 720 tests, four minutes. They need no account, no key and no network:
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
- **when things fail**: a rollout that runs out of time or leaves broken tables
  is graded on what it left; one that cannot be graded because something on our
  side failed is dropped and the rest of its group goes on; everything is
  removed in every case;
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
| `test_sources.py` | that a rollout can only read the sources all rollouts share, that the source containers reach only each other, that anything left behind in them is noticed, and that no rollout starts unless all that holds |
| `test_destination.py` | every place outside the destination file that depends on the warehouse: the lookup by name, the task files a rollout is given (the real start script, run against a made-up home folder), the API connector's version, the content check |
| `test_dataset.py`, `test_scripts.py` | the training batches; cutting a training run short; the evaluation summary; the timing breakdown |
| `test_official.py`, `test_sandbox.py`, `test_dry_run_parity.py` | the benchmark's own code as used here; running commands; replay of a hand-solved task against the official grader |

Seven tests replay records of real runs that are kept out of git; they are
skipped on a fresh clone.

### The environment from your own code, without credentials

The stand-ins used by the tests are part of the package, so a test of your
own can build a group of rollouts and take it to a reward with no account, no
key and no network. This runs as it is from the repository's folder
(`uv run python <file>`):

```python
import asyncio
import tempfile
from pathlib import Path

from elt_env.env import EltEnvGroupBuilder
from elt_env.standins import StandInAirbyte, StandInDestination, StandInHost, write_stand_in_ground_truth


async def main() -> float:
    truth = Path(tempfile.mkdtemp()) / "gt"
    write_stand_in_ground_truth(truth, "human_resources")
    destination = StandInDestination()      # a warehouse in which the pipeline is already built
    group = EltEnvGroupBuilder(task="human_resources", group_size=2, model_name="Qwen/Qwen4-35B-A3B:peft:262144",
                               host=StandInHost(), destination=destination, airbyte=StandInAirbyte(destination),
                               ground_truth_dir=truth)
    envs = await group.make_envs()                              # the cookbook's Env objects, one per rollout
    prompt, stop = await envs[0].initial_observation()          # what the model is shown, as tokens
    step = await envs[0].message_env.step({"role": "assistant", "content": "Finished."})
    await group.cleanup()
    return step.reward


print(asyncio.run(main()))      # 1.0; with destination.models_built = False it is 0.5, with tables_loaded = False as well 0.0
```

`EltEnvGroupBuilder` is a cookbook `EnvGroupBuilder`, so the cookbook's own
rollout runner takes it as it is; `run_group` in `tests/test_integration.py`
does that with a scripted policy.

### 2. One rollout of an official task with a real model

```bash
uv run --extra snowflake python scripts/model_rollout.py --host azureuser@<vm address>
```

This samples `Qwen/Qwen4-35B-A3B` on Tinker, lets it work on `human_resources`
in a container on the VM, grades what it left in Snowflake, prints both the
reward the environment paid and the grade, and removes everything again. It
needs the set-up under "The real stack" below, and spends a few cents of Tinker
credit.

To see the same path without a model, with a rollout that does nothing and
must score 0.0:

```bash
uv run --extra snowflake python scripts/scripted_rollout.py --host azureuser@<vm address> --policy nothing
```

### 3. Training steps on real rewards

```bash
uv run --extra snowflake python scripts/check_destination.py --destination snowflake      # once per warehouse, about a minute
```

This signs in as two rollouts and has one try to reach the other's data, and
then things a warehouse may give every login by itself, such as AI functions.
A model learns whatever a hole in the warehouse allows, so training does not
start before this has passed. It is asked for again only if the destination's
code, the checks or the account change. Then:

```bash
uv run --extra snowflake python scripts/train.py --host azureuser@<vm address> --steps 2 --group-size 4
```

Each step runs a group of rollouts of a task at the same time, grades each one,
centres the rewards within the group and takes one optimizer step on Tinker.
That is the scheme of GRPO, on the Tinker cookbook's training loop: a rollout
is compared with the other rollouts of the same task, there is no learned
value function, and the loss is GRPO's clipped policy-gradient loss.
`docs/design.md` (section 3) says exactly what is and is not GRPO here. A
group of four needs a 16-CPU VM (see "Capacity").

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
do not save every step, Tinker's free checkpoint storage is full after about
twelve saves),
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
| `docs/design.md` | The design, and what has been run. |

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
scripts/vm/install_base.sh                  # then log out of the VM and in again: docker needs a new login
scripts/vm/install_airbyte.sh
scripts/vm/download_benchmark.sh
scripts/vm/start_sources.sh <task>          # once per task, and again after every restart of the VM
scripts/vm/setup_airbyte_connector.sh       # after push_snowflake_credential.sh, which runs on the laptop (see below)
scripts/vm/build_agent_image.sh             # builds elt-swe and elt-swe:restricted
```

`start_sources.sh` also closes the source containers to everything but reading
the task's data, and no rollout starts otherwise.
After a restart of the VM it also waits until Airbyte answers again, which takes
a few minutes; a rollout started before that fails.
`scripts/vm/check_sources.sh <task>` checks that they are closed. (It needs
Docker Compose 2.24.4 or later, which `install_base.sh` installs.)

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

**A Snowflake account.** A trial account is enough. On the laptop, in this
order:

```bash
scripts/snowflake/bootstrap.sh              # makes a key for the grading login and prints SQL
# paste all of that SQL into a worksheet on Snowflake's web page, as the account's owner, and run all of it
uv run --extra snowflake python scripts/snowflake/setup_account.py --account <account identifier>
uv run --extra snowflake python scripts/check_destination.py --destination snowflake
scripts/vm/push_snowflake_credential.sh azureuser@<vm address>      # after download_benchmark.sh has run on the VM
```

The account identifier looks like `MYORG-MYACCOUNT`; in a worksheet,
`select current_organization_name() || '-' || current_account_name();` prints it.
`setup_account.py` makes the login and the compute warehouse the benchmark
expects and writes `snowflake_credential.json`, which git ignores.
`check_destination.py` checks the result (it makes and drops two temporary
rollout spaces), and the last command copies the part the benchmark's own
set-up scripts expect to the VM.

The second half of that SQL, `scripts/snowflake/lock_down.sql`, takes back
rights that Snowflake gives every login by itself (AI functions, compute
pools, a database everybody may write to). It affects the whole account, so
use one made for this. No rollout starts on an account that still has them;
the error lists what is open. `ELT_ACCEPT_OPEN_ACCOUNT=1` goes on regardless,
for an account whose owner will not change it.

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

To give an Azure VM 16 CPUs, from the laptop:

```bash
scripts/azure/vm.sh stop
scripts/azure/vm.sh resize Standard_D16s_v4      # $0.768 per hour while it runs, instead of $0.192
scripts/azure/vm.sh start
ssh azureuser@<vm address> 'elt-env/scripts/vm/start_sources.sh <task>'      # as after every restart; the address stays the same
```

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
  Snowflake passes them. The benchmark has every task for Redshift and Databricks too;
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
  `instagram_business`, `youtube_analytics`, `cs_semester`, `linkedin` and
  `genes`. All 100 run end to
  end on the simulated stack, which checks what is read from each task's
  files, not its real sources. Each task needs its sources loaded on the VM
  (`scripts/vm/start_sources.sh <task>`), its ground truth downloaded, and its
  flat-file hosts on Airbyte's list of allowed names.

## Known limits

- A rollout can only have Airbyte sources that the task declares; its gateway
  removes any other and says why. That rule fixes the connector and the
  settings that say where it reads from. A connector setting that redirects it
  in some way the rule does not list would get through.
- Data models earn nothing when Airbyte's records show a load from a source
  that is none of the task's own. This is a backstop behind the gateway's
  rule and has never fired. It cannot see a source that was deleted afterwards.
- A rollout that deletes its own Airbyte pipeline before it ends loses the
  credit for loading: Airbyte no longer says where a deleted source read from.
- A rollout can read why its own sync failed, and the log, but cannot test a
  connection before syncing: Airbyte offers that only on its internal API,
  which stays closed apart from four addresses that read one job.
- A rollout's container has a limit on memory and processes but none on disk
  space, because Docker has none for a mounted folder. A rollout that fills the
  VM's disk keeps the others from being graded.
- Each rollout's `documentation` folder has one page the benchmark does not
  have (`job_logs.md`). It is there because the gateway hides why a sync
  failed, and the model needs that feedback to debug. A model evaluated
  elsewhere will not find it there.
