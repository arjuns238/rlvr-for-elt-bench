"""Run the checks every destination has to pass, on the real account.

    uv run --extra snowflake python scripts/check_destination.py --destination snowflake

Makes two rollout spaces the way the environment does and checks, among other
things, that one rollout cannot read, copy, create, change or drop anything in
the other's space, that a rollout is handed nothing of the grading login, that
an empty space is not graded as loaded, and that both spaces and their logins
are gone afterwards. elt_env/conformance.py has the list and the reasons.

Run it once per warehouse, before the first training run: scripts/train.py does
not start until it has passed, and asks for it again only if the destination's
code, the checks or the account change. It exits with an error if any check fails.

On Snowflake it creates and drops two databases, users and roles, and runs a
handful of small statements on the account's warehouse (a few cents at most).
It needs the warehouse's credential file and no VM.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from elt_env.conformance import FAIL, check_offline, check_on_account, kit_of, record_pass, summary
from elt_env.destination import DESTINATIONS, make_destination

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destination", default="snowflake", choices=DESTINATIONS)
    parser.add_argument("--task", default="human_resources", help="the task whose files and schema the two spaces are made for")
    parser.add_argument("--offline", action="store_true", help="only the checks that sign in nowhere")
    args = parser.parse_args()

    destination = make_destination(args.destination, REPO_ROOT)
    kit = kit_of(destination)
    print(f"Without signing in ({args.destination}):")
    results = check_offline(destination, kit, args.task)
    for result in results:
        print(result.line())
    if not args.offline:
        print("\nOn the account, with two rollout spaces made the way the environment makes them:")
        results += check_on_account(destination, kit, args.task, say=print)
    print("\n" + summary(results))
    if any(result.status == FAIL for result in results):
        sys.exit(1)
    if not args.offline:
        record_pass(destination, REPO_ROOT, results)
        print(f"Remembered for {args.destination}: scripts/train.py can be run. It asks for this again only if the "
              "destination's code, the checks or the account change.")


if __name__ == "__main__":
    main()
