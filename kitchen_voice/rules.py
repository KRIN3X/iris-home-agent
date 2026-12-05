#!/usr/bin/env python3
"""The command line Hermes uses to change how the house assistant behaves.

The same standing rules Alex can set by voice ("from now on…"), stored
in memory.db and handed to the assistant at every wake, in every room or in
one. Only Alex talks to Hermes on WhatsApp, so whatever arrives here is
his; anybody else in the house can only hear the rules, not change them.

    rules.py list
    rules.py add "Keep answers to one or two sentences."
    rules.py add --at kitchen "Speak Italian first unless someone speaks English."
    rules.py drop 3              # by number, or by a few words of it
"""

from __future__ import annotations

import argparse
import sys

import memory
import roles
import stations


def _where(station: str) -> str:
    return stations.station(station).name if station and stations.station(station) else "everywhere"


def show(_args: argparse.Namespace) -> int:
    rules = memory.list_rules()
    if not rules:
        print("No standing rules. The assistant behaves as its prompt says.")
        return 0
    for r in rules:
        print(f"  #{r['id']} ({_where(r['station'])}, since {r['at'][:10]}, by {r['set_by'] or '?'}): {r['rule']}")
    print("\nThey reach the assistant at the start of its next conversation.")
    return 0


def add(args: argparse.Namespace) -> int:
    at = (args.at or "").strip().lower()
    if at and stations.station(at) is None:
        print(
            f"There is no assistant device at '{at}'. Stations: "
            + ", ".join(f"{s.id} ({s.name})" for s in stations.all_stations().values())
        )
        return 2
    out = memory.add_rule(" ".join(args.rule), args.by, at)
    if "error" in out:
        print(out["error"])
        return 2
    verb = "Already set" if out.get("already_set") else "Set"
    print(f"{verb}: rule #{out['id']} ({_where(at)}): {out['rule']}")
    print("It applies from the assistant's next conversation.")
    return 0


def drop(args: argparse.Namespace) -> int:
    out = memory.drop_rule(" ".join(args.which))
    if out.get("ambiguous"):
        print("More than one rule matches; give its number:")
        for r in out["rules"]:
            print(f"  #{r['id']}: {r['rule']}")
        return 2
    if not out.get("ok"):
        print(out.get("note", "No rule like that."))
        return 1
    print(f"Dropped: {out['dropped']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="the standing rules")
    listing.set_defaults(func=show)

    setting = sub.add_parser("add", help="a standing rule on how the assistant behaves")
    setting.add_argument("rule", nargs="+", help="the instruction, addressed to the assistant")
    setting.add_argument("--at", default="", help="only at this station (kitchen, bedroom); default everywhere")
    setting.add_argument("--by", default=f"{roles.OWNER} (WhatsApp)", help=argparse.SUPPRESS)
    setting.set_defaults(func=add)

    dropping = sub.add_parser("drop", help="remove a rule, by number or a few words of it")
    dropping.add_argument("which", nargs="+")
    dropping.set_defaults(func=drop)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
