"""What a rollout may do with the sources, and what the VM's scripts ask for to keep it so.

A rollout may talk to the task's Postgres, MongoDB and S3 stand-in, and its own network guard does not
cover those containers. scripts/vm/source_login.sh gives it a Postgres login that only reads,
source_network.sh keeps the containers from connecting anywhere but to each other, sources.override.yml
takes this VM's Docker away from the S3 stand-in, and no rollout starts unless the first two hold.

Here the scripts run for real against programs that write down what they are asked (`docker`, `sudo`).
That the rights, mounts and rules then hold is checked on the VM by scripts/vm/check_sources.sh.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from elt_env import official

VM_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "vm"
TASK, RUN = "human_resources", "human_resources-ab12cd34"
LOGIN = "rollout_human_resources_ab12cd34"

# A `docker` that keeps every command line, and everything sent to Postgres, in a log.
DOCKER = r"""#!/bin/sh
echo "docker $*" >> "$LOG"
case "$*" in
  *psql*)
    for last; do :; done
    sql="$(cat)"; printf '%s\n' "-- database $last" "$sql" >> "$LOG.sql"
    case "$sql" in
      *"rolpassword is not null"*) echo "${ADMINS_WITH_PASSWORD:-0}" ;;
      *"count(*) from pg_roles"*) echo "${LOGIN_EXISTS:-1}" ;;
      *pg_shdepend*) echo "${OWNS_IN:-}" ;;
      *"rolname like"*) echo rollout_a; echo rollout_b ;;
    esac ;;
  "network inspect"*) echo 0123456789abcdef0123 ;;
  "inspect elt-mongodb"*) echo 172.19.0.5 ;;
  "inspect elt-postgres"*) echo 172.19.0.4 ;;
  "inspect elt-localstack"*) echo 172.19.0.6 ;;
  "inspect elt-api"*) echo 172.19.0.3 ;;
  "inspect airbyte"*) echo 172.19.0.2 ;;
esac
"""
# A `sudo` in place of the firewall. Rules that were never added are "not there".
SUDO = r"""#!/bin/sh
echo "sudo $*" >> "$LOG"
case "$*" in
  *iptables-restore*) cat >> "$LOG.rules" ;;
  *" -C "*|*" -D "*) [ "${RULES_IN_PLACE:-no}" = yes ] && case "$*" in *" -C "*) exit 0 ;; esac; exit 1 ;;
esac
"""


@pytest.fixture
def vm(tmp_path):
    """Runs one of the VM's scripts in a made-up home folder; `vm.sql`, `vm.rules`, `vm.log` say what it asked for."""
    programs = tmp_path / "elt-venv" / "bin"
    programs.mkdir(parents=True)
    (programs / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (programs / "docker").write_text(DOCKER)
    (programs / "sudo").write_text(SUDO)
    for program in programs.iterdir():
        program.chmod(0o755)

    class VM:
        home = tmp_path

        def run(self, script, *arguments, stdin="", **environment):
            return subprocess.run(["bash", str(VM_SCRIPTS / script), *arguments], input=stdin, capture_output=True, text=True,
                                  timeout=60, env={**os.environ, "HOME": str(tmp_path), "LOG": str(tmp_path / "log"),
                                                   "PATH": f"{programs}:{os.environ['PATH']}", **environment})

        def _read(self, name):
            return (tmp_path / name).read_text() if (tmp_path / name).exists() else ""

        log = property(lambda self: self._read("log"))
        sql = property(lambda self: self._read("log.sql"))
        rules = property(lambda self: self._read("log.rules"))

    return VM()


# ---------------------------------------------------------------------------
# A rollout's login to Postgres (scripts/vm/source_login.sh)
# ---------------------------------------------------------------------------

def test_a_rollouts_login_is_its_own_and_has_no_right_but_the_tasks_readers(vm):
    done = vm.run("source_login.sh", "create", RUN, TASK)
    assert done.returncode == 0, done.stderr
    login, password = done.stdout.split()
    assert login == LOGIN and re.fullmatch(r"[0-9a-f]{48}", password)
    for right in ("nosuperuser", "nocreatedb", "nocreaterole", "noreplication", "nobypassrls", "connection limit 20"):
        assert right in vm.sql
    assert re.findall(r"grant .*;", vm.sql) == [f'grant "readers_of_{TASK}" to "{LOGIN}";']


def test_two_rollouts_never_get_the_same_password_and_it_is_never_on_a_command_line(vm):
    """Command lines show up in process lists, so the password goes to Postgres on standard input."""
    passwords = {vm.run("source_login.sh", "create", f"{TASK}-{i}", TASK).stdout.split()[1] for i in range(3)}
    assert len(passwords) == 3
    assert all(password in vm.sql and password not in vm.log for password in passwords)


def test_readers_may_connect_to_their_database_and_read_its_tables_and_nobody_else_may_connect(vm):
    assert vm.run("source_login.sh", "prepare", TASK).returncode == 0
    assert "revoke all on database %I from public" in vm.sql and "from pg_database where datallowconn" in vm.sql
    granted = re.findall(r"grant .*;", vm.sql)
    assert granted == [f'grant connect on database "{TASK}" to "readers_of_{TASK}";',
                       f'grant usage on schema public to "readers_of_{TASK}";',
                       f'grant select on all tables in schema public to "readers_of_{TASK}";']


def test_a_login_is_locked_signed_out_and_stripped_before_it_is_dropped(vm):
    assert vm.run("source_login.sh", "drop", RUN, OWNS_IN=TASK).returncode == 0
    steps = ["nologin", "pg_terminate_backend", f"-- database {TASK}", "drop owned by", "drop role"]
    places = [vm.sql.index(step) for step in steps]
    assert places == sorted(places)


def test_dropping_a_login_that_is_not_there_is_no_error(vm):
    done = vm.run("source_login.sh", "drop", RUN, LOGIN_EXISTS="0")
    assert done.returncode == 0 and "drop role" not in vm.sql


@pytest.mark.parametrize("name", ["a'; drop table x; --", 'a"b', "a b", "", "x" * 60])
def test_a_name_that_would_need_escaping_or_is_too_long_is_refused(vm, name):
    done = vm.run("source_login.sh", "create", name, TASK)
    assert done.returncode != 0 and "create role" not in vm.sql


def test_every_tasks_login_fits_into_a_postgres_name():
    """Postgres cuts longer names off, and two rollouts could then end up with one login."""
    tasks = [path.name for path in (official.benchmark_dir() / "elt-bench" / "snowflake").iterdir() if path.is_dir()]
    assert len(tasks) == 100 and all(len(f"rollout_{task}_ab12cd34") <= 63 for task in tasks)


def test_the_admin_is_closed_by_taking_its_password_away(vm):
    assert vm.run("source_login.sh", "admin-close").returncode == 0
    assert "alter role postgres password null;" in vm.sql
    assert vm.run("source_login.sh", "check-closed").returncode == 0
    still_open = vm.run("source_login.sh", "check-closed", ADMINS_WITH_PASSWORD="1")
    assert still_open.returncode != 0 and "start_sources.sh" in still_open.stderr


# ---------------------------------------------------------------------------
# The source containers' network (scripts/vm/source_network.sh)
# ---------------------------------------------------------------------------

def test_only_airbyte_may_open_a_connection_out_of_the_sources_network(vm):
    assert vm.run("source_network.sh", "close").returncode == 0
    out = [line for line in vm.rules.splitlines() if line.startswith("-A ELT-SOURCES-OUT")]
    assert out == ["-A ELT-SOURCES-OUT -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN",
                   "-A ELT-SOURCES-OUT -o br-0123456789ab -j RETURN",
                   "-A ELT-SOURCES-OUT -s 172.19.0.2 -j RETURN",
                   "-A ELT-SOURCES-OUT -j REJECT --reject-with icmp-admin-prohibited"]
    assert "iptables -w 10 -I DOCKER-USER 1 -i br-0123456789ab -j ELT-SOURCES-OUT" in vm.log


def test_no_source_may_open_a_connection_to_the_vm_except_mongodb_to_itself(vm):
    vm.run("source_network.sh", "close")
    to_vm = [line for line in vm.rules.splitlines() if line.startswith("-A ELT-SOURCES-VM -s")]
    assert [line for line in to_vm if "RETURN" in line] == ["-A ELT-SOURCES-VM -s 172.19.0.5 -p tcp --dport 27017 -j RETURN"]
    refused = {re.search(r"-s (\S+)", line).group(1) for line in to_vm if "REJECT" in line}
    assert refused == {"172.19.0.3", "172.19.0.4", "172.19.0.5", "172.19.0.6"}
    assert "iptables -w 10 -I INPUT 1 -i br-0123456789ab -j ELT-SOURCES-VM" in vm.log


def test_closing_twice_adds_no_second_rule_and_the_check_sees_whether_it_is_closed(vm):
    assert vm.run("source_network.sh", "close", RULES_IN_PLACE="yes").returncode == 0 and " -I " not in vm.log
    assert vm.run("source_network.sh", "check", RULES_IN_PLACE="yes").returncode == 0
    missing = vm.run("source_network.sh", "check")
    assert missing.returncode != 0 and "not closed" in missing.stderr


# ---------------------------------------------------------------------------
# Starting the sources, and starting and removing a rollout
# ---------------------------------------------------------------------------

def test_the_s3_stand_in_offers_s3_only_and_gets_no_docker():
    """Read together with the benchmark's own file; `!override` replaces its lists."""
    text = (VM_SCRIPTS / "sources.override.yml").read_text()
    assert text.count(": !override\n") == 2
    localstack = yaml.safe_load(text.replace("!override", ""))["services"]["localstack"]
    assert localstack["environment"] == ["SERVICES=s3"]
    assert localstack["volumes"] == ["localstack_data:/var/lib/localstack"]
    theirs = yaml.safe_load((official.benchmark_dir() / "elt-docker" / "docker-compose.yml").read_text())["services"]
    socket = [name for name, service in theirs.items() if any("docker.sock" in str(v) for v in service.get("volumes", []))]
    assert socket == ["localstack"]             # the only one that has it, so the only one that needs this
    assert 'docker compose -f docker-compose.yml -f "$HERE/sources.override.yml" up -d' in (VM_SCRIPTS / "start_sources.sh").read_text()


def test_no_task_uses_anything_of_the_stand_in_but_s3():
    loaders = [path.read_text() for path in (official.benchmark_dir() / "setup" / "sources").glob("*/*.sh")]
    calls = [call for text in loaders for call in re.findall(r"^\s*aws .*", text, re.M)]
    assert len(calls) > 100 and all(re.match(r"\s*aws --endpoint-url=\S+ s3 ", call) for call in calls)


def test_the_sources_are_closed_again_however_starting_them_ends(vm):
    """Nothing is installed in this home folder, so the script fails at its first step."""
    done = vm.run("start_sources.sh", TASK)
    assert done.returncode != 0
    assert "alter role postgres password null;" in vm.sql and "REJECT" in vm.rules


def test_the_sources_are_not_touched_while_a_rollout_exists(vm):
    docker = vm.home / "elt-venv" / "bin" / "docker"
    docker.write_text(DOCKER.replace('case "$*" in', 'case "$*" in\n  ps*) echo agent-human_resources-ab12cd34; exit 0 ;;', 1))
    done = vm.run("start_sources.sh", TASK)
    assert done.returncode != 0 and "rollouts are running: agent-human_resources-ab12cd34" in done.stderr
    assert not vm.sql and not vm.rules


@pytest.fixture
def ready(vm):
    """... with the benchmark's input folder for the task, whose config.yaml holds the admin's login."""
    bench = vm.home / "ELT-Bench"
    (bench / "setup").mkdir(parents=True)
    shutil.copy(official.benchmark_dir() / "setup" / "write_config.py", bench / "setup" / "write_config.py")
    inputs = bench / "inputs" / TASK
    inputs.mkdir(parents=True)
    shutil.copy(official.benchmark_dir() / "elt-bench" / "snowflake" / TASK / "config.yaml", inputs / "config.yaml")
    return vm


REQUEST = json.dumps({"destination": "snowflake", "config": {}, "allowed_sources": []})


def test_a_rollout_is_given_its_own_login_and_never_sees_the_admins(ready):
    theirs = yaml.safe_load((ready.home / "ELT-Bench" / "inputs" / TASK / "config.yaml").read_text())["postgres"]["config"]
    assert theirs["user"] == "postgres"         # what the benchmark hands out
    ready.run("start_agent_container.sh", RUN, TASK, stdin=REQUEST, ELT_OPEN_NETWORK="1")      # the guard needs Linux
    given = yaml.safe_load((ready.home / "rollouts" / RUN / "workspace" / "config.yaml").read_text())["postgres"]["config"]
    assert given["user"] == LOGIN and given["password"] != theirs["password"] and given["password"] in ready.sql
    assert {k: v for k, v in given.items() if k not in ("user", "password")} == \
           {k: v for k, v in theirs.items() if k not in ("user", "password")}


@pytest.mark.parametrize("state, said", [({"RULES_IN_PLACE": "no"}, "not closed"),
                                         ({"RULES_IN_PLACE": "yes", "ADMINS_WITH_PASSWORD": "1"}, "admin can sign in")])
def test_no_rollout_starts_while_the_sources_are_open(ready, state, said):
    done = ready.run("start_agent_container.sh", RUN, TASK, stdin=REQUEST, **state)
    assert done.returncode != 0 and said in done.stderr
    assert "run -d" not in ready.log and not (ready.home / "rollouts" / RUN).exists()


def test_a_rollouts_login_is_removed_with_it_and_a_postgres_that_fails_is_reported(ready):
    folder = ready.home / "rollouts" / RUN
    folder.mkdir(parents=True)
    assert ready.run("remove_rollout.sh", RUN).returncode == 0
    assert f'drop role "{LOGIN}";' in ready.sql and not folder.exists()

    folder.mkdir(parents=True)
    docker = ready.home / "elt-venv" / "bin" / "docker"
    docker.write_text("#!/bin/sh\ncase \"$*\" in *psql*) echo 'No such container' >&2; exit 1 ;; esac\n")
    failed = ready.run("remove_rollout.sh", RUN)
    assert failed.returncode != 0 and not folder.exists()       # the rest is removed all the same


def test_the_fingerprint_reads_postgres_through_the_container_not_over_the_network():
    """The admin cannot sign in over the network, so a fingerprint taken that way would stop every rollout."""
    text = (VM_SCRIPTS / "source_fingerprint.py").read_text()
    assert '["docker", "exec", "elt-postgres", "psql"' in text and "PGPASSWORD" not in text and "5433" not in text
