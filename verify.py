"""Verify the FedCore migration snapshot with Python 3.10+ and no network access."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(root):
    def read(rel):
        return json.loads((root / rel).read_bytes())

    records = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    hashes = {path: h for h, path in (row.split("  ", 1) for row in records)}
    require(len(hashes) == len(records), "Duplicate checksum path")
    files = {f.relative_to(root).as_posix() for f in root.rglob("*")
             if f.is_file() and ".git" not in f.relative_to(root).parts
             and "__pycache__" not in f.relative_to(root).parts and f != root / "SHA256SUMS"}
    require(files == hashes.keys(), "File inventory does not match SHA256SUMS")
    for path in sorted(files):
        f = root / path
        require(not f.is_symlink() and f.resolve().is_relative_to(root.resolve()), path)
        require(hashlib.sha256(f.read_bytes()).hexdigest() == hashes[path], path)

    snap, audit = read("snapshot.json"), read("discussion-audit.json")
    prs = {p["number"]: p for p in snap["pullRequests"]}
    branches = snap["branchHeads"]
    require(len(prs) == len(snap["pullRequests"]) == 79, "Open PR inventory")
    require(len(branches) == 83 and branches["main"] == snap["originalMain"], "Branch inventory")
    require(set(snap["chain"]) == {86, *range(178, 216)}, "Scope of merge")
    events, chain_events = Counter(), Counter()
    seen_items, merged, runs_at_heads = set(), set(), set()
    for n, p in prs.items():
        rec = read(f"discussions/{n}.json")
        hist = read(f"history/{n}.json")
        pr = rec["pullRequest"]
        require(pr["number"] == hist["number"] == n, f"Number {n}")
        require(rec["repository"] == snap["source"] and pr["url"] == p["url"], f"Origin {n}")
        for k in ("head", "base"):
            require(pr[k+"RefName"] == p[k]["ref"] and pr[k+"RefOid"] == p[k]["sha"], f"Refs {n}")
        require(branches[pr["headRefName"]] == hist["headSha"] == pr["headRefOid"], f"Head {n}")
        require(branches[pr["baseRefName"]] == hist["currentBaseSha"], f"Current base {n}")
        require(pr["baseRefOid"] == hist["apiBaseSha"], f"PR base {n}")
        require({c["sha"] for c in hist["commits"]} == set(hist["currentGitRange"]), f"Commits {n}")
        for run in hist["workflows"]:
            require(run["head_sha"] == hist["headSha"], f"CI commit {n}")
            runs_at_heads.add(run["id"])
        inline = [r for t in rec["reviewThreads"] for r in t["comments"]]
        counts = {k: len(rec[k]) for k in ("comments", "reviews", "reviewThreads", "timeline")}
        counts["reviewComments"] = len(inline)
        require(counts == rec["counts"], f"Discussion totals {n}")
        events.update(counts)
        for t in rec["reviewThreads"]:
            thread_ids = {c["id"] for c in t["comments"]}
            for c in t["comments"]:
                require(not c["replyTo"] or c["replyTo"]["id"] in thread_ids, f"Reply {n}")
        md = (root / f"conversations/{n}.md").read_bytes().decode("utf-8")
        for r in [pr, *rec["comments"], *rec["reviews"], *inline]:
            require(r["id"] not in seen_items and r.get("state") != "PENDING", f"Record {n}")
            seen_items.add(r["id"])
            require(r["body"].rstrip("\r\n") in md, f"Missing text {n}")
        if n in snap["chain"]:
            chain_events.update(counts)
            require(not merged.intersection(hist["currentGitRange"]), f"Overlapping commits {n}")
            merged.update(hist["currentGitRange"])
    require(events == audit["counts"] and chain_events == audit["chainCounts"], "Discussion audit")
    previous = snap["originalMain"]
    for n in snap["chain"]:
        hist = read(f"history/{n}.json")
        require(hist["mergeBase"] == hist["currentBaseSha"] == previous, f"Broken dependency {n}")
        previous = hist["headSha"]
    require(previous == snap["head"] and len(merged) == snap["commits"] == 343, "Merge tip or range")
    runs = read("ci-runs.json")
    ids = {run["id"] for run in runs}
    require(len(ids) == len(runs) == 97 and runs_at_heads <= ids, "CI coverage")
    for run in runs:
        require(run["jobs"] and all(j["run_id"] == run["id"] and j["head_sha"] == run["head_sha"]
                                    for j in run["jobs"]), "Wrong CI job")
    results = read("results-check.json")
    with (root / "results.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    require(len(rows) == results["files"] == 1895, "Result count")
    for row in rows:
        require(results["refs"][row["source_pr"]]["commit"] == row["commit"] ==
                prs[int(row["source_pr"])]["head"]["sha"], "Artifact source")
    print(f"OK: {len(files)} checksums, {len(prs)} PRs, {len(merged)} integrated commits,"
          f" {len(runs)} CI runs, {len(rows)} indexed results.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
