"""What a rollout may do with the sources, and what the VM's scripts ask for to keep it so.

A rollout may talk to the task's Postgres, MongoDB and S3 stand-in. All rollouts share these, they are
not wiped in between, and a rollout's own network guard does not cover those containers. So a rollout can
only read them: source_login.sh and mongo_login.sh give it logins that only read, and read_only_proxy.py
passes only reading requests on to S3. source_network.sh keeps the containers from connecting anywhere but
to each other, and sources.override.yml takes this VM's Docker away from the S3 stand-in. Behind all that,
source_fingerprint.py compares everything shared with what was loaded. No rollout starts unless it holds.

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
  *mongosh*)
    printf '%s\n' "$*" "LOGIN=${LOGIN:-} PASSWORD=${PASSWORD:-} DATABASE=${DATABASE:-}" >> "$LOG.js"
    case "$*" in *'print("open")'*) echo "${MONGODB_IS:-closed}" ;; esac ;;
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
        js = property(lambda self: self._read("log.js"))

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
    assert text.count(": !override\n") == 4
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


@pytest.mark.parametrize("refusals, ends_well", [(0, True), (3, True), (1000, False)])
def test_starting_the_sources_ends_only_when_airbyte_answers(tmp_path, refusals, ends_well):
    """After a restart of the VM, Airbyte refuses for a few minutes. A rollout started then fails."""
    script = (VM_SCRIPTS / "start_sources.sh").read_text()
    assert re.findall(r'^step .*', script, re.M)[-1] == 'step "wait for Airbyte" wait_for_airbyte'
    function = re.search(r"^wait_for_airbyte\(\) \{.*?^\}", script, re.M | re.S).group(0)
    asked = tmp_path / "asked"
    stand_ins = f"""curl() {{ echo "$*" >> {asked}; [ "$(wc -l < {asked})" -gt {refusals} ]; }}; sleep() {{ :; }}"""
    done = subprocess.run(["bash", "-c", f"set -euo pipefail; {stand_ins}\n{function}\nwait_for_airbyte"],
                          capture_output=True, text=True)
    assert (done.returncode == 0) == ends_well
    assert ("Airbyte answers" in done.stdout) == ends_well and ("did not answer" in done.stderr) == (not ends_well)
    assert len(asked.read_text().splitlines()) == (refusals + 1 if ends_well else 120)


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
                                         ({"RULES_IN_PLACE": "yes", "ADMINS_WITH_PASSWORD": "1"}, "admin can sign in"),
                                         ({"RULES_IN_PLACE": "yes", "MONGODB_IS": "open"}, "does not ask for a login")])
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


# ---------------------------------------------------------------------------
# MongoDB: a login that only reads (scripts/vm/mongo_login.sh, sources.override.yml)
# ---------------------------------------------------------------------------

def test_mongodb_asks_for_a_login_here_though_the_benchmarks_does_not():
    text = (VM_SCRIPTS / "sources.override.yml").read_text()
    command = yaml.safe_load(text.replace("!override", ""))["services"]["mongodb"]["command"][-1]
    theirs = yaml.safe_load((official.benchmark_dir() / "elt-docker" / "docker-compose.yml").read_text())["services"]["mongodb"]
    assert "--auth" not in theirs["command"]
    assert "--auth --keyFile" in command and all(option in command for option in theirs["command"])


def test_setting_mongodb_up_uses_only_the_connection_it_opened(vm):
    """The script runs `mongosh --nodb`, where the shell's own `db` and `rs` have nothing to talk to. An `rs.initiate`
    failed there, and only on a machine whose MongoDB was new; one that had been set up before never got to it."""
    assert vm.run("mongo_login.sh", "set-up").returncode == 0
    assert "--nodb" in vm.js and "admin.adminCommand({replSetInitiate:" in vm.js
    scripts = (VM_SCRIPTS / "mongo_login.sh").read_text()
    assert not re.search(r"(?<![\w.])(rs|db)\.\w", "\n".join(line for line in scripts.splitlines() if not line.lstrip().startswith("#")))


def test_a_rollouts_mongodb_login_reads_its_tasks_database_and_has_no_other_role(vm):
    done = vm.run("mongo_login.sh", "create", RUN, TASK)
    assert done.returncode == 0, done.stderr
    login, password = done.stdout.split()
    assert login == LOGIN and re.fullmatch(r"[0-9a-f]{48}", password)
    assert re.findall(r"roles: (\[.*?\])", vm.js) == ['[{role: "read", db: process.env.DATABASE}]']
    assert f"LOGIN={LOGIN} PASSWORD={password} DATABASE={TASK}" in vm.js
    assert password not in vm.log               # handed over in the environment, never on a command line


def test_removing_a_rollout_removes_both_logins_and_tries_the_second_when_the_first_fails(ready):
    assert ready.run("remove_rollout.sh", RUN).returncode == 0
    assert f'drop role "{LOGIN}";' in ready.sql and "dropUser" in ready.js and f"LOGIN={LOGIN}" in ready.js
    docker = ready.home / "elt-venv" / "bin" / "docker"
    (ready.home / "log.js").unlink()
    docker.write_text(DOCKER.replace("  *psql*)", "  *psql*) exit 1 ;;\n  *never*)", 1))
    failed = ready.run("remove_rollout.sh", RUN)
    assert failed.returncode != 0 and "dropUser" in ready.js


def test_a_rollout_gets_its_login_inside_the_mongodb_address(ready):
    inputs = ready.home / "ELT-Bench" / "inputs" / "address"
    inputs.mkdir(parents=True)
    shutil.copy(official.benchmark_dir() / "elt-bench" / "snowflake" / "address" / "config.yaml", inputs / "config.yaml")
    ready.run("start_agent_container.sh", "address-ab12cd34", "address", stdin=REQUEST, ELT_OPEN_NETWORK="1")
    given = yaml.safe_load((ready.home / "rollouts" / "address-ab12cd34" / "workspace" / "config.yaml").read_text())
    address = given["mongodb"]["config"]["connection_string"]
    assert re.fullmatch(r"mongodb://rollout_address_ab12cd34:[0-9a-f]{48}@elt-mongodb:27017/\?directConnection=true", address)
    assert given["postgres"]["config"]["user"] == "rollout_address_ab12cd34"


# ---------------------------------------------------------------------------
# S3: a rollout's proxy passes only reading requests on (scripts/vm/read_only_proxy.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def through_the_proxy(monkeypatch):
    """The benchmark's real proxy in front of two small servers: the first one is the S3 source, the second is not.
    Gives a function that sends a request and returns (status, did it arrive)."""
    import http.client
    import importlib.util
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    monkeypatch.syspath_prepend(str(official.benchmark_dir()))
    from agents.common import network_proxy
    spec = importlib.util.spec_from_file_location("read_only_proxy", VM_SCRIPTS / "read_only_proxy.py")
    read_only_proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(read_only_proxy)
    arrived = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            arrived.append((self.server.server_port, self.command))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = do_PATCH = do_OPTIONS = _answer

    s3, other = (HTTPServer(("127.0.0.1", 0), Server) for _ in range(2))
    for server in (s3, other):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    names = {"elt-localstack": s3.server_port, "other": other.server_port}
    proxy = network_proxy.RestrictedProxy([(name, port) for name, port in names.items()], bind_host="127.0.0.1",
                                          host_address_map={name: "127.0.0.1" for name in names})
    address = proxy.start()
    config = {"aws_s3": {"AWS_ENDPOINT_URL": f"http://elt-localstack:{s3.server_port}"}}
    read_only_proxy.let_only_read(proxy, read_only_proxy.s3_endpoint(config))

    def send(method, name, path="/bucket/key"):
        before = len(arrived)
        connection = http.client.HTTPConnection("127.0.0.1", int(address.rsplit(":", 1)[1]), timeout=10)
        target = f"{name}:{names[name]}" if method == "CONNECT" else f"http://{name}:{names[name]}{path}"
        connection.request(method, target, body=b"x" if method in ("PUT", "POST", "PATCH") else None,
                           headers={"Host": f"{name}:{names[name]}"})
        status = connection.getresponse().status
        connection.close()
        return status, len(arrived) > before

    send.events = proxy.events
    yield send
    proxy.close()
    for server in (s3, other):
        server.shutdown()


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_a_rollout_can_read_from_s3(through_the_proxy, method):
    assert through_the_proxy(method, "elt-localstack") == (200, True)


@pytest.mark.parametrize("method", ["PUT", "POST", "DELETE", "PATCH", "OPTIONS", "CONNECT"])
def test_nothing_that_could_write_reaches_s3(through_the_proxy, method):
    """CONNECT too: the proxy cannot see what goes through a tunnel."""
    assert through_the_proxy(method, "elt-localstack") == (403, False)
    assert through_the_proxy.events[-1]["result"] == "read_only"


def test_other_allowed_addresses_are_answered_as_before(through_the_proxy):
    assert through_the_proxy("POST", "other") == (200, True)        # a rollout's Airbyte gateway is one of these


def test_the_guard_makes_s3_read_only_before_any_container_is_let_in():
    text = (VM_SCRIPTS / "rollout_guard.py").read_text()
    assert text.index("guard.start()") < text.index("let_only_read(guard.proxy, s3_endpoint(config))") < text.index("guard.install(container)")


# ---------------------------------------------------------------------------
# Everything shared is as it was loaded (scripts/vm/source_fingerprint.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def fingerprint(tmp_path, monkeypatch, capsys):
    """The script with made-up sources: `sources` is what they hold. Returns a function that runs it: (exit code, output)."""
    import importlib.util
    import types
    botocore = types.ModuleType("botocore")
    botocore.session = types.ModuleType("botocore.session")
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.session", botocore.session)
    spec = importlib.util.spec_from_file_location("source_fingerprint", VM_SCRIPTS / "source_fingerprint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sources = {"postgres": ["area_code=2:aa"], "s3": ["address-bucket", "address-bucket/CBSA.jsonl=e:5"], "mongodb": ["address.congress=h1"]}
    monkeypatch.setattr(module, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(module, "task_config", lambda task: official.task_config(task, "snowflake"))
    monkeypatch.setattr(module, "postgres_tables", lambda config: list(sources["postgres"]))
    monkeypatch.setattr(module, "s3_objects", lambda: list(sources["s3"]))
    monkeypatch.setattr(module, "mongodb_collections", lambda: list(sources["mongodb"]))

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["source_fingerprint.py", "address", *arguments])
        try:
            module.main()
            code = 0
        except SystemExit as stop:
            code = stop.code
        said = capsys.readouterr()
        return code, (said.out + said.err).strip()

    run.sources = sources
    return run


def test_postgres_is_hashed_row_by_row_and_what_lies_outside_its_tables_is_counted(monkeypatch):
    """Postgres cannot hold more than 1 GB in one value, so the rows' hashes must not be put into one string."""
    import importlib.util
    import types
    for name in ("botocore", "botocore.session"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["botocore"].session = sys.modules["botocore.session"]
    spec = importlib.util.spec_from_file_location("source_fingerprint", VM_SCRIPTS / "source_fingerprint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asked = []
    monkeypatch.setattr(module, "run", lambda command: (asked.append(command), "25:-1:7")[1])
    lines = module.postgres_tables(official.task_config(TASK, "snowflake"))
    assert lines[-1].startswith("large objects=") and len(lines) == len(asked) == 2      # one table, and what lies outside
    assert all(command[:3] == ["docker", "exec", "elt-postgres"] for command in asked)
    assert not any("string_agg" in command[-1] for command in asked)


def test_unchanged_sources_have_a_fingerprint_and_it_stays_the_same(fingerprint):
    assert fingerprint("--as-loaded")[0] == 0
    first, second = fingerprint(), fingerprint()
    assert first == second and first[0] == 0


@pytest.mark.parametrize("where, what, named", [
    ("postgres", ["area_code=2:bb"], "area_code"),                                                          # a changed table
    ("postgres", ["area_code=2:aa", "large objects=1"], "large objects"),                                   # something outside the tables
    ("s3", ["address-bucket", "address-bucket/CBSA.jsonl=e:5", "address-bucket/notes.txt=f:9"], "notes.txt"),   # a file beside the task's
    ("s3", ["address-bucket", "address-bucket/CBSA.jsonl=e:5", "somewhere-new"], "somewhere-new"),          # an empty new bucket
    ("s3", ["address-bucket", "address-bucket/CBSA.jsonl=changed:5"], "CBSA.jsonl"),
    ("mongodb", ["address.congress=h1", "address.notes=h2"], "address.notes"),                              # a collection beside it
    ("mongodb", ["address.congress=h1", "elsewhere.notes=h2"], "elsewhere.notes"),                          # another database
])
def test_anything_changed_or_left_behind_is_noticed_and_named(fingerprint, where, what, named):
    fingerprint("--as-loaded")
    fingerprint.sources[where] = what
    code, said = fingerprint()
    assert code == 3 and "not as they were loaded" in said and named in said


def test_sources_that_were_never_recorded_or_have_lost_the_tasks_files_are_refused(fingerprint):
    code, said = fingerprint()
    assert code == 3 and "no record" in said
    fingerprint.sources["s3"] = []                                  # after a restart of the VM
    code, said = fingerprint("--as-loaded")
    assert code == 3 and "address-bucket/CBSA.jsonl" in said        # not recorded as if that were how it should be


def test_the_sources_are_recorded_after_everything_is_loaded():
    steps = re.findall(r'^step "([^"]+)"', (VM_SCRIPTS / "start_sources.sh").read_text(), re.M)
    assert steps.index("record what the sources hold") > max(steps.index(s) for s in steps if s.startswith(("load", "let rollouts")))
