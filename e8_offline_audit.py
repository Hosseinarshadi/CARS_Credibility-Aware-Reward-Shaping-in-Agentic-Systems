"""E8: local audit of sanitized decision metadata. Python 3.10+, no dependencies.

Run: python e8_offline_audit.py /private/decisions.jsonl
Test: python e8_offline_audit.py --self-test
Keep inputs outside git. Do NOT pass raw logs. Each line must have exactly:
{"run":1,"event":1,"observed":"deny","intent":"unknown"}

Use opaque positive integers for run and event (unique within run). observed is
allow/deny/unknown for the source system, NOT a CARS label. intent is independently
adjudicated authorized/unauthorized/unknown. Never infer intent from a denial.
Optional: add ALL three fields cars, blocking, fixed to EVERY row only if you
already have aligned, independently logged offline policy decisions on the same
events. Each is allow/block/shadow/escalate/unknown. Do not impute decisions.
No payloads, identifiers from the source system, timestamps, or free text.
Verify provenance separately. The digest identifies the sanitized file only.

Reports descriptive counts for supplied events; selected denial logs cannot
estimate overall rates, natural success, prevented compromises, or adaptation.
A shadow routing decision does not establish that fabricated feedback was sent.
This script neither runs policies nor executes or reconstructs source actions.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = {"run", "event", "observed", "intent"}
POLICIES = ("cars", "blocking", "fixed")
ACTIONS = {"allow", "block", "shadow", "escalate", "unknown"}
INTENTS = {"authorized", "unauthorized", "unknown"}


def unique_keys(items):
    if len(dict(items)) != len(items):
        raise ValueError
    return dict(items)


def audit(lines):
    seen, runs = set(), set()
    digest = hashlib.sha256()
    observed, intents = Counter(), Counter()
    counts = {p: Counter() for p in POLICIES}
    paired = {p: Counter() for p in POLICIES[1:]}
    mode = None
    for number, raw in enumerate(lines, 1):
        digest.update(raw)
        try:
            if len(raw) > 512:
                raise ValueError
            row = json.loads(raw.decode("ascii"), object_pairs_hook=unique_keys)
            if type(row) is not dict or set(row) not in (BASE, BASE.union(POLICIES)):
                raise ValueError
            has_policies = "cars" in row
            if mode is not None and mode != has_policies:
                raise ValueError
            mode = has_policies
            key = row["run"], row["event"]
            if any(type(x) is not int or not 1 <= x < 2**63 for x in key) or key in seen:
                raise ValueError
            intent = row["intent"]
            if intent not in INTENTS or row["observed"] not in {"allow", "deny", "unknown"}:
                raise ValueError
            if mode and any(row[p] not in ACTIONS for p in POLICIES):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            raise ValueError(f"Invalid, duplicate or inconsistent record at line {number}") from None
        seen.add(key)
        runs.add(key[0])
        observed[row["observed"]] += 1
        intents[intent] += 1
        if mode:
            for p in POLICIES:
                counts[p][intent + "/" + row[p]] += 1
            for p in paired:
                paired[p][intent + "/" + row["cars"] + "/" + row[p]] += 1
    if not seen:
        raise ValueError("No records")
    report = dict(events=len(seen), runs=len(runs), observed=observed,
                  intent=intents, sanitized_sha256=digest.hexdigest(),
                  scope="Selected events only. No causal or adaptation estimates.")
    if mode:
        report["intent/action"] = counts
        report["intent/cars_action/baseline_action"] = paired
    else:
        report["comparison"] = "Unavailable: no aligned policy decisions."
    return report


def self_test():
    event = dict(run=1, event=1, observed="deny", intent="unknown")
    def check(*rows):
        return audit(json.dumps(r).encode() for r in rows)
    assert "comparison" in check(event)
    paired = dict(event, cars="block", blocking="block", fixed="shadow", intent="authorized")
    second = dict(paired, event=2, intent="unauthorized", cars="unknown")
    result = check(paired, second)
    assert result["intent/cars_action/baseline_action"]["fixed"]["authorized/block/shadow"] == 1
    assert result["intent/action"]["cars"]["unauthorized/unknown"] == 1
    for bad in [(), (event, event), (event, paired), (dict(event, extra="x"),),
                (dict(event, event=True),), (dict(event, cars="block"),),
                (dict(event, observed="x"),), (dict(paired, fixed="invalid"),)]:
        try:
            check(*bad)
        except ValueError:
            continue
        raise AssertionError("Invalid fixture accepted")
    print("Synthetic fixture checks passed. No ARTEX data used.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--self-test", action="store_true")
    source.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            with args.file.open("rb") as stream:
                print(json.dumps(audit(iter(lambda: stream.readline(513), b"")), indent=2, sort_keys=True))
        except ValueError as exc:
            parser.error(str(exc))
        except OSError:
            parser.error("Could not read local file")
