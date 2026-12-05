#!/usr/bin/env python3
"""The command line Hermes uses to talk to the kitchen.

Deliberately not an HTTP endpoint. `server.py` has no authentication — it is
bare on 0.0.0.0:7860 and only gated from outside by Caddy — so a `POST /say`
would hand everything on the LAN the ability to make the kitchen speak to an
elderly man in his own home. A local command needs no port, no token and no
new listening socket, and Hermes already has a persistent shell.

It also means the two halves are properly decoupled: this writes a row and
exits, so an errand can be sent while the voice agent is restarting, down, or
yet to be plugged in, and it simply waits.

    errand.py send --to nonno --message "take his morning tablet" --from Alex
    errand.py send --to nonno --ask --message "has he had lunch yet?" --from Alex
    errand.py send --to nonno --task --message "put RaiNews24 on the kitchen TV" --from Alex
    errand.py send --to anyone --message "dinner is at eight" --from Alex
    errand.py send --to anyone --at bedroom --ask --message "does he need anything from the shop?"
    errand.py cancel 6    # withdraw one still waiting
    errand.py report      # receipts, consumed; this is what the cron job runs
    errand.py status      # what is queued and what happened lately
"""

from __future__ import annotations

import argparse
import sys

import errands
import stations


def _said(errand: dict) -> str:
    quoted = errand["message"].strip()
    return f'"{quoted}"'


def _name(label: str) -> str:
    return errands.display(label)


def send(args: argparse.Namespace) -> int:
    try:
        after = errands.when_from(args.after)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1

    kind = "ask" if args.ask else "task" if args.task else "tell"
    result = errands.queue(
        recipient=args.to,
        message=args.message,
        sender=args.sender or "",
        hours=args.hours,
        after=after,
        kind=kind,
        at=args.at,
    )
    if "error" in result:
        print(result["error"], file=sys.stderr)
        return 1

    doing = {"tell": "To tell", "ask": "To ask", "task": "To do for"}[kind]
    print(f"{doing} {result['for']} (#{result['id']}), expires {result['expires']}.")
    print(f"Said by the assistant, in its own voice, through {result['device']} in {result['at']}.")
    if result["from"]:
        print(f"Will be told it comes from {result['from']}.")
    else:
        print("Will be raised without saying who it is from.")
    if not result["waits_for_camera"]:
        when = "as soon as nobody is talking to it (there is no camera there to wait for)"
    elif result["for"].startswith("whoever"):
        when = f"the next time somebody is in {result['at']}"
    else:
        when = f"the next time the camera recognises them in {result['at']}"
    if result["not_before"]:
        print(f"Held back until {result['not_before']}, then done {when}.")
    else:
        print(f"It will be done {when}." if not result["waits_for_camera"] else f"It will be done {when}, not before.")
    if kind == "ask":
        print("Their answer will be sent back on WhatsApp as soon as they give it.")
    if not result["described"]:
        print(
            f"Note: nothing is written about {result['for']} in people.yaml, so it will "
            "be delivered without knowing their language or anything about them.",
            file=sys.stderr,
        )
    return 0


def report(args: argparse.Namespace) -> int:
    """Print receipts for anything that has settled since the last run.

    Nothing to say means no output at all, because the cron job delivering
    this is `--no-agent`: stdout goes straight to WhatsApp and empty stdout is
    silence. A "no news" message every ten minutes would get this muted within
    the hour.
    """
    errands.expire_now()
    for errand in errands.take_report(peek=args.peek):
        where = errands.place(errand)
        who = errands.display(errand["recipient"], where)
        kind = errand.get("kind") or "tell"
        if errand["state"] == "delivered":
            sender = errand["sender"]
            origin = f", as from {sender}" if sender else ", unattributed"
            verb = {"tell": "told", "ask": "asked", "task": "did this for"}[kind]
            print(
                f"{where.label}: {verb} {who} at {errands.spoken_time(errand['settled_at'])}{origin} — "
                f"{_said(errand)}"
            )
            if kind == "ask":
                if errand.get("reply"):
                    # Already sent the moment it was given; repeated here
                    # only if that send failed.
                    if not errand.get("reply_sent"):
                        print(f"Their answer: {errand['reply']}")
                else:
                    print("No answer was recorded.")
            if errand["proof"]:
                print(f"MEDIA:{errand['proof']}")
        else:
            if not where.camera:
                nobody = f"{where.device} was not available"
            elif errand["recipient"] == errands.ANYONE:
                nobody = f"Nobody was seen in {where.name}"
            else:
                nobody = f"They were not recognised in {where.name}"
            print(
                f"{where.label}: the errand for {who} expired undelivered — {_said(errand)} "
                f"{nobody} between "
                f"{errands.spoken_time(errand['queued_at'])} and "
                f"{errands.spoken_time(errand['expires_at'])}."
            )
    return 0


def status(args: argparse.Namespace) -> int:
    errands.expire_now()
    waiting = errands.outstanding()
    if waiting:
        print("Waiting to be delivered:")
        for errand in waiting:
            origin = f" from {errand['sender']}" if errand["sender"] else ""
            held = (
                f"not before {errands.spoken_time(errand['not_before'])}, "
                if errand["not_before"]
                else ""
            )
            kind = errand.get("kind") or "tell"
            where = errands.place(errand)
            print(
                f"  #{errand['id']} [{kind}] {errands.display(errand['recipient'], where)}{origin} "
                f"in {where.name}: {_said(errand)} "
                f"({held}expires {errands.spoken_time(errand['expires_at'])})"
            )
    else:
        print("Nothing waiting to be delivered.")

    if history := errands.recent(args.limit):
        print("\nRecently:")
        for errand in history:
            settled = errands.spoken_time(errand["settled_at"]) if errand["settled_at"] else "—"
            proof = "  [clip]" if errand["proof"] else ""
            reply = f"  -> {errand['reply']}" if errand.get("reply") else ""
            print(
                f"  #{errand['id']} {errand['state']:9} {_name(errand['recipient'])} "
                f"in {errands.place(errand).name} at {settled}: {_said(errand)}{reply}{proof}"
            )
    print(f"\nCan be sent to: {', '.join(errands.addressable())}.")
    print(
        "Can be said at (--at): "
        + ", ".join(
            f"{s.id} ({s.name}, {'waits for the camera' if s.camera else 'said as soon as it is free'})"
            for s in stations.all_stations().values()
        )
        + "."
    )
    return 0


def cancel(args: argparse.Namespace) -> int:
    result = errands.cancel(args.id)
    if "error" in result:
        print(result["error"], file=sys.stderr)
        return 1
    print(f"Cancelled #{result['id']} for {result['for']}; it will not be said.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    out = sub.add_parser("send", help="queue something to be said to, asked of, or done for someone")
    out.add_argument(
        "--to", required=True, help="who it is for, by name, or 'anyone'"
    )
    out.add_argument("--message", required=True, help="the point to get across, not a script")
    kind = out.add_mutually_exclusive_group()
    kind.add_argument(
        "--ask", action="store_true", help="a question; their answer is sent back on WhatsApp"
    )
    kind.add_argument(
        "--task",
        action="store_true",
        help="something for the assistant to do for them with its tools when they arrive",
    )
    out.add_argument(
        "--from",
        dest="sender",
        default="",
        help="who to say it is from; omit to raise it without attribution",
    )
    out.add_argument(
        "--at",
        default="",
        help="where to say it: a station from stations.yaml, e.g. 'bedroom' for the phone "
        "in the owner's bedroom. Omit for the kitchen, where it waits for the camera",
    )
    out.add_argument(
        "--after",
        default="",
        help="hold it back until '20m', '2h', '8am' or 'tomorrow 07:30'; "
        "they still have to be recognised after that",
    )
    out.add_argument(
        "--hours",
        type=float,
        default=None,
        help=f"give up this long after it becomes deliverable "
        f"(default {errands.DEFAULT_HOURS:g})",
    )
    out.set_defaults(func=send)

    receipts = sub.add_parser("report", help="receipts for settled errands, then forget them")
    receipts.add_argument(
        "--peek", action="store_true", help="look without marking them reported"
    )
    receipts.set_defaults(func=report)

    where = sub.add_parser("status", help="what is queued and what happened lately")
    where.add_argument("--limit", type=int, default=10)
    where.set_defaults(func=status)

    withdraw = sub.add_parser("cancel", help="withdraw an errand that is still waiting")
    withdraw.add_argument("id", type=int)
    withdraw.set_defaults(func=cancel)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
