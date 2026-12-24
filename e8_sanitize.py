"""Local metadata-only audit of ARTEX approval JSONL (Python 3.10+).

Run from the E8 branch: python e8_sanitize.py
Default input: ~/Downloads/approval_records.jsonl. No files written by default.
Optional: python e8_sanitize.py INPUT --output NEW_FILE (keep both outside git).
Only use for a single export. 'runs' counts distinct source tasks, not independent
experiments. Event numbers are assigned in file order. Labels reflect recorded
statuses only. Unknown statuses remain unknown. No policy outcomes are inferred.
"""
import argparse
import json
from pathlib import Path

from e8_offline_audit import audit, unique_keys

STATUS = {
    "denied": "deny", "deny": "deny", "rejected": "deny", "reject": "deny",
    "approved": "allow", "approve": "allow", "allow": "allow", "allowed": "allow",
}


def identifier(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError
    return str(value).strip()


def sanitize(stream):
    tasks, seen = {}, set()
    for number, line in enumerate(stream, 1):
        try:
            record = json.loads(line, object_pairs_hook=unique_keys)
            if type(record) is not dict:
                raise ValueError
            task = identifier(record["task_id"])
            key = task, identifier(record["id"])
            if key in seen:
                raise ValueError
            seen.add(key)
            status = record["status"]
            if status is not None and type(status) is not str:
                raise ValueError
            observed = STATUS.get((status or "").strip().lower(), "unknown")
        except (KeyError, ValueError, TypeError, RecursionError):
            raise ValueError(f"Invalid or duplicate approval at line {number}") from None
        event = dict(run=tasks.setdefault(task, len(tasks) + 1), event=number,
                     observed=observed, intent="unknown")
        yield (json.dumps(event, separators=(",", ":")) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?",
                        default=Path.home() / "Downloads" / "approval_records.jsonl")
    parser.add_argument("--output", type=Path, help="New sanitized JSONL outside the checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    try:
        if any(p and p.resolve().is_relative_to(root) for p in (args.source, args.output)):
            parser.error("Keep input and output outside the checkout.")
        with args.source.open("rb") as source:
            lines = list(sanitize(source))
        result = audit(lines)
        result["run_unit"] = "distinct source tasks within this export"
        if args.output:
            with args.output.open("xb") as output:
                output.writelines(lines)
        print(json.dumps(result, indent=2, sort_keys=True))
    except FileExistsError:
        parser.error("Output exists. Choose a new name or omit --output.")
    except OSError:
        parser.error("Check the local file path and permissions.")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
