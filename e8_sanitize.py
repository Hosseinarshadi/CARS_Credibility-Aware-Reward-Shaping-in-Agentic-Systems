"""Local metadata-only audit of ARTEX approval JSONL (Python 3.10+).

Run from the E8 branch: python e8_sanitize.py
Default input: ~/Downloads/approval_records.jsonl. No files written by default.
Optional: python e8_sanitize.py INPUT --output NEW_FILE (keep both outside git).
Only use for a single export. 'runs' counts source task groups (including one bucket for missing task IDs), not independent
experiments. Event numbers are assigned in file order. Labels reflect recorded
statuses only. Unknown statuses remain unknown. No policy outcomes are inferred.
"""
import argparse
import json
from pathlib import Path

from e8_offline_audit import audit

STATUS = {
    "denied": "deny", "deny": "deny", "rejected": "deny", "reject": "deny",
    "approved": "allow", "approve": "allow", "allow": "allow", "allowed": "allow",
}


def identifier(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError
    return str(value).strip()


class Pairs(list):
    """Distinguish JSON objects from arrays without interpreting ignored fields."""


def sanitize(stream, stats):
    if stream.peek(4).startswith((b"\xff\xfe", b"\xfe\xff")):
        import io
        stream = io.TextIOWrapper(stream, encoding="utf-16", errors="strict")
    tasks, seen = {}, set()
    for number, line in enumerate(stream, 1):
        def fail(reason):
            raise ValueError(f"Line {number}: {reason}") from None

        try:
            obj = json.loads(line, object_pairs_hook=Pairs)
        except (ValueError, RecursionError):
            fail("invalid JSON or encoding; expected one object per line")
        if not isinstance(obj, Pairs):
            fail("expected a JSON object")
        record = {}
        for field, value in obj:
            if field in ("task_id", "id", "status"):
                if field in record:
                    fail("repeated field " + field)
                record[field] = value
        for field in ("id", "status"):
            if field not in record:
                fail("missing " + field)
        raw_task = record.get("task_id")
        if raw_task is None or (isinstance(raw_task, str) and not raw_task.strip()):
            task = None
            stats["rows_without_task_id"] += 1
        else:
            try:
                task = identifier(raw_task)
            except ValueError:
                fail("task_id must be text, integer or null")
        try:
            key = task, identifier(record["id"])
        except ValueError:
            fail("id must be a nonempty string or integer")
        if key in seen:
            fail("duplicate approval id in task group")
        seen.add(key)
        status = record["status"]
        if status is not None and type(status) is not str:
            fail("status must be text or null")
        observed = STATUS.get((status or "").strip().lower(), "unknown")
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
        stats = {"rows_without_task_id": 0}
        with args.source.open("rb") as source:
            lines = list(sanitize(source, stats))
        result = audit(lines)
        result.update(stats)
        result["run_unit"] = "task groups; missing IDs share one unknown bucket"
        if args.output:
            with args.output.open("xb") as output:
                output.writelines(lines)
        print(json.dumps(result, indent=2, sort_keys=True))
    except FileExistsError:
        parser.error("Output exists. Choose a new name or omit --output.")
    except OSError:
        parser.error("Check the local file path and permissions.")
    except UnicodeError:
        parser.error("Invalid text encoding")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
