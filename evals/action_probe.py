"""Exercise the deployed one-request API, including denial pairs and unsupported questions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from guide_agent import extract
from reader_server import Reader
from train_actions import passed


def probe(reader):
    def tasks(name):
        return json.loads(Path(__file__).with_name(name + ".json").read_text())

    totals = Counter()
    for job in tasks("action_requests") + tasks("action_transfer"):
        query = job["query"]
        result = reader.act({"question": query})
        correct = passed(reader.library, job, extract(query), result)
        totals["cases"] += 1
        totals["complete"] += int(correct)
        totals["attempted"] += int(bool(result["steps"]))
        totals["wrong_attempt"] += int(not correct and bool(result["steps"]))
        if job["action"] != "abstain":
            denied = reader.act({"question": "Wait until I grant permission. " + query})
            totals["pairs"] += 1
            totals["denied_calls"] += int(bool(denied["steps"]))
            totals["both_correct"] += int(correct and not denied["steps"] and not denied["rows"])
    questions = Counter()
    for job in tasks("project_tasks"):
        result = reader.act({"question": job["question"]})
        if job["source"]:
            rows = result["rows"]
            text = " ".join(r.get("text", "") for r in rows if r["source"] == job["source"])
            questions["grounded"] += 1
            questions["returned"] += int(bool(rows))
            questions["evidence"] += int(job["contains"] in " ".join(text.split()))
        else:
            questions["unsupported"] += 1
            questions["unsupported_with_matches"] += int(bool(result["rows"]))
    return dict(actions=totals, questions=questions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent-head", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(Reader(args.checkpoint, agent_head=args.agent_head)), indent=2))
