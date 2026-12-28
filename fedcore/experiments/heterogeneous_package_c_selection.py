"""Package C. Select only on Vsearch, then score the frozen slots without substitution."""
from fractions import Fraction
from math import isclose, isfinite
from statistics import median


LIMITS = {"strict": (.010, 10), "primary": (.020, 20), "broad": (.050, 80)}
_FIXED = ("D01", "D02", "D12", "E24", "E16")
_MODELS = ("31001", "31002", "31003")
_SEEDS = (503, 601)
_ROWS = 4000


def _metrics(quality):
    ce, accuracy = quality["cross_entropy"], quality["accuracy"]
    if (quality["rows"] != _ROWS or not isfinite(ce) or ce < 0 or not 0 <= accuracy <= 1
            or isinstance(ce, bool) or isinstance(accuracy, bool)):
        raise ValueError("Invalid quality measurement")
    correct = round(accuracy * _ROWS)
    if not isclose(correct, accuracy * _ROWS, abs_tol=1e-8, rel_tol=0):
        raise ValueError("Accuracy does not represent an integer count")
    return ce, _ROWS - correct


def _quality(row):
    if not row or row.get("failure"):
        return None
    if type(row["bytes"]) is not int or row["bytes"] <= 0:
        raise ValueError("Invalid package size")
    return row["quality"]


def _check(quality, s0, dr, level):
    if quality is None or s0 is None or dr is None:
        return None
    d, k = LIMITS[level]
    ce, errors = _metrics(quality)
    margins = {}
    for name, control in (("S0", s0), ("DR", dr)):
        base_ce, base_errors = _metrics(control)
        margins[name] = dict(ce=base_ce + d - ce, errors=base_errors + k - errors)
    ok = all(m["ce"] >= 0 and m["errors"] >= 0 for m in margins.values())
    return dict(accepted=ok, ce=ce, errors=errors, margins=margins)


def allowed(row, s0, dr, level="primary"):
    result = _check(_quality(row), _quality(s0), _quality(dr), level)
    return bool(result and result["accepted"])


def _rank(row):
    return row["bytes"], row["quality"]["cross_entropy"], row["canonical_attempt_key"]


def winner(rows, s0, dr, level="primary"):
    return min((r for r in rows if allowed(r, s0, dr, level)), key=_rank, default=None)


def _validate_history(rows):
    if len(rows) > 24 or any(type(r["attempt"]) is not int or r["attempt"] != i for i, r in enumerate(rows, 1)):
        raise ValueError("Expected consecutive paid attempts, at most 24")


def progress(rows, s0, dr):
    """Include paid failures. Emit a snapshot only once its budget has been reached."""
    _validate_history(rows)
    snapshots = []
    for n in range(8, len(rows) + 1, 4):
        prefix = rows[:n]
        levels = {}
        for level in LIMITS:
            valid = [r for r in prefix if allowed(r, s0, dr, level)]
            best = min(valid, key=_rank, default=None)
            levels[level] = dict(first_attempt=valid[0]["attempt"] if valid else None,
                                 best_attempt=best and best["attempt"], best_bytes=best and best["bytes"],
                                 accepted=len(valid))
        snapshots.append(dict(attempts=n, levels=levels, failed=sum(bool(r.get("failure")) for r in prefix)))
    return snapshots


def select(fixed, arms):
    """Keep the seven fixed files regardless of eligibility. Only compressed recipes compete."""
    controls = fixed.get("S0"), fixed.get("DR")
    picks = {}
    for label, rows in arms.items():
        _validate_history(rows)
        picks[label] = {}
        for level in LIMITS:
            best = winner(rows, *controls, level) if len(rows) == 24 else None
            picks[label][level] = best and best["attempt"]
    fixed_best = {}
    for level in LIMITS:
        valid = (name for name in _FIXED if allowed(fixed.get(name), *controls, level))
        fixed_best[level] = min(valid, key=lambda name: _rank(fixed[name]), default=None)
    return dict(fixed_best=fixed_best, arms=picks)


def _panel(model, scores):
    fixed, arms, selection = model["fixed"], model["arms"], model["selection"]
    if selection != select(fixed, arms):
        raise ValueError("Frozen slots differ from Vsearch selection")

    def score(row):
        return scores.get(row["manifest_sha"]) if _quality(row) else None

    controls = (fixed.get("S0"), fixed.get("DR"))
    search_controls = tuple(map(_quality, controls))
    report_controls = tuple(map(score, controls))

    def slot(name, row, level, absent="missing"):
        search = _check(_quality(row), *search_controls, level)
        report = _check(score(row), *report_controls, level)
        if not row:
            status = absent
        elif search is None:
            status = "missing"
        elif not search["accepted"]:
            status = "search_rejected"
        elif report is None:
            status = "missing"
        else:
            status = "confirmed" if report["accepted"] else "report_rejected"
        return dict(name=name, attempt=row and row.get("attempt"), manifest_sha=row and row.get("manifest_sha"),
                    bytes=row and row.get("bytes"), status=status, search=search, report=report)

    panel = {}
    for level in LIMITS:
        slots = {name: slot(name, fixed.get(name), level) for name in _FIXED}
        best = selection["fixed_best"][level]
        complete = all(slots[name]["search"] for name in _FIXED)
        slots["fixed_best"] = slots[best] if best else slot(None, None, level, "empty" if complete else "missing")
        for seed in _SEEDS:
            for mode in ("D", "E0"):
                label = f"{seed}-{mode}"
                rows = arms.get(label, [])
                attempt = selection["arms"].get(label, {}).get(level)
                absent = "incomplete" if len(rows) != 24 else "empty"
                if len(rows) == 24 and (not all(search_controls) or any(r.get("failure") for r in rows)):
                    absent = "missing"
                slots[label] = slot(label, rows[attempt - 1] if attempt else None, level, absent)
        panel[level] = slots
    return panel


def _pair(model, seed, a, b):
    pair = dict(model=model, seed=seed, candidate=a["name"], reference=b["name"],
                candidate_status=a["status"], reference_status=b["status"],
                candidate_bytes=a["bytes"], reference_bytes=b["bytes"], saving_pct=None,
                saved_bytes=None, delta_ce=None, delta_errors=None, delta_top1_pp=None, tied=None)
    if a["status"] == b["status"] == "confirmed":
        saved = b["bytes"] - a["bytes"]
        x, y = a["report"], b["report"]
        errors = x["errors"] - y["errors"]
        pair.update(saved_bytes=saved, saving_pct=100 * saved / b["bytes"], tied=a["manifest_sha"] == b["manifest_sha"],
                    delta_ce=x["ce"] - y["ce"], delta_errors=errors, delta_top1_pp=-100 * errors / _ROWS)
        if seed is None:  # The CE and error comparison applies only to E24 vs D12.
            pair["compact"] = 100 * saved >= 5 * b["bytes"] and x["ce"] <= y["ce"] + .002 and errors <= 8
    return pair


def _summary(pairs):
    """Apply the 5% threshold to exact per-model means, never to a pooled byte ratio."""
    means = {}
    for model in _MODELS:
        group = [p for p in pairs if p["model"] == model]
        if all(p["saved_bytes"] is not None for p in group):
            means[model] = sum(Fraction(100 * p["saved_bytes"], p["reference_bytes"]) for p in group) / len(group)
    values = list(map(float, means.values()))
    complete = len(means) == len(_MODELS)
    passed = complete and min(means.values()) >= 5 and all(p["saved_bytes"] >= 0 for p in pairs)
    if pairs[0]["seed"] is None:
        passed = complete and all(p["compact"] for p in pairs)
    observed = {"empty", "search_rejected", "report_rejected"}
    return dict(pairs=pairs, complete=complete, passed=passed,
                mean_pct={m: float(means[m]) if m in means else None for m in _MODELS},
                median_pct=median(values) if complete else None, range_pct=[min(values), max(values)] if complete else None,
                candidate_only=sum(p["candidate_status"] == "confirmed" and p["reference_status"] in observed
                                   for p in pairs),
                reference_only=sum(p["reference_status"] == "confirmed" and p["candidate_status"] in observed
                                   for p in pairs))


def _coverage(slots):
    total = len(slots)
    search = sum(bool(slot["search"] and slot["search"]["accepted"]) for slot in slots)
    confirmed = sum(slot["status"] == "confirmed" for slot in slots)
    return dict(total=total, search_pass=search, search_rate=search / total, confirmed=confirmed,
                confirmed_rate=confirmed / total, confirmation_rate=confirmed / search if search else None,
                missing=sum(slot["status"] in ("missing", "incomplete") for slot in slots))


def conclusions(models, scores):
    """Report every planned comparison. Unconfirmed pairs have no savings or deltas."""
    panels, transfers = {}, {}
    pairs = {name: [] for name in ("D12", "D", "E24", "fixed_best")}
    strategies = {name: [] for name in (*_FIXED, "fixed_best", "D", "E0")}
    for model in _MODELS:
        data = models.get(model, dict(fixed={}, arms={}, selection=select({}, {})))
        panels[model] = _panel(data, scores)
        slots = panels[model]["primary"]
        s0 = data["fixed"].get("S0")
        a = slots["E24"]
        fraction = a["bytes"] / s0["bytes"] if _quality(s0) and a["bytes"] else None
        transfers[model] = dict(a, fraction_s0=fraction,
                                passed=a["status"] == "confirmed" and a["bytes"] < s0["bytes"])
        pairs["D12"].append(_pair(model, None, a, slots["D12"]))
        for role, slot in slots.items():
            strategies[role.split("-")[-1]].append(slot)
        for seed in _SEEDS:
            candidate = slots[f"{seed}-E0"]
            for name in ("D", "E24", "fixed_best"):
                ref = slots[f"{seed}-D"] if name == "D" else slots[name]
                pairs[name].append(_pair(model, seed, candidate, ref))

    comparisons = {name: _summary(rows) for name, rows in pairs.items()}
    transfer = all(t["passed"] for t in transfers.values())
    pair = transfer and comparisons["D12"]["passed"]
    minimum = comparisons["D"]["passed"]
    reuse = minimum and comparisons["fixed_best"]["passed"]
    recommendation = "search" if reuse else None
    if transfer and comparisons["fixed_best"]["complete"] and not comparisons["fixed_best"]["passed"]:
        recommendation = "fixed"
    return dict(decisions={"Q-C-TRANSFER": transfer, "Q-C-PAIR": pair, "Q-C-MIN": minimum, "Q-C-REUSE": reuse},
                panels=panels, transfers=transfers, comparisons=comparisons, recommendation=recommendation,
                coverage={name: _coverage(slots) for name, slots in strategies.items()})
