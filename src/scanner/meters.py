"""Build every meter group's allowed weight patterns (1 = short, 2 = long) from config.py."""
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

# Scripts run as `python src/scanner/meters.py`, so src/ is not on the path by default.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    ALL_BOUNDARIES, METER_CATALOGUE, METER_GROUPS, RUKN_WEIGHTS, TARGET_METERS,
)

# Patterns from CLAUDE.md; each must be among its target group's variants.
EXPECTED_TARGET_PATTERNS = {
    "M1": "2122 2122 2122 212",
    "M2": "1222 1222 1222 1222",
    "M3": "2122 1212 22",
    "M4": "1212 1122 1212 22",
    "M5": "122 122 122 12",
}

Feet = tuple[str, ...]


@dataclass(frozen=True)
class Meter:
    """One catalogue form: its id, names, afail and weight feet."""
    id: str
    bahr: str
    form: str
    afail: str
    feet: Feet


@dataclass(frozen=True)
class MeterGroup:
    """Forms that may be mixed in one ghazal, with every pattern they allow."""
    id: str
    members: tuple[Meter, ...]
    variants: frozenset[str]


def rukn_weight(rukn: str) -> str:
    """Weight string of one rukn spelling, e.g. "فاعلاتن" → "2122"."""
    if rukn not in RUKN_WEIGHTS:
        raise ValueError(f"unknown rukn {rukn!r}")
    return RUKN_WEIGHTS[rukn]


def afail_to_feet(afail: str) -> Feet:
    """Convert afail such as "فاعلاتن فاعلن" to weight feet ("2122", "212")."""
    return tuple(rukn_weight(rukn) for rukn in afail.split())


def load_meters() -> list[Meter]:
    """All catalogue forms; ids are bahr plus a running number (ramal_02)."""
    meters = []
    per_bahr: dict[str, int] = defaultdict(int)
    for bahr, form, afail in METER_CATALOGUE:
        per_bahr[bahr] += 1
        meter_id = f"{bahr.lower()}_{per_bahr[bahr]:02d}"
        meters.append(Meter(meter_id, bahr, form, afail, afail_to_feet(afail)))
    return meters


def positions(spec: list[int] | str, n_feet: int) -> list[int]:
    """0-based foot or boundary positions from a 1-based list or "all"."""
    if spec == ALL_BOUNDARIES:
        return list(range(n_feet))
    return [p - 1 for p in spec if p - 1 < n_feet]


def apply_swap(feet: Feet, rule: dict) -> set[Feet]:
    """All feet sequences a swap rule allows, counting the unchanged one."""
    partner = {}
    for a, b in rule["swap"]:
        partner[rukn_weight(a)] = rukn_weight(b)
        partner[rukn_weight(b)] = rukn_weight(a)
    eligible = [i for i in positions(rule["feet"], len(feet)) if feet[i] in partner]
    most = min(rule.get("max", len(eligible)), len(eligible))
    if rule.get("not_all"):
        most = min(most, len(eligible) - 1)
    results = set()
    for k in range(most + 1):
        for chosen in combinations(eligible, k):
            results.add(tuple(partner[f] if i in chosen else f for i, f in enumerate(feet)))
    return results


def apply_taskeen(feet: Feet, rule: dict) -> set[Feet]:
    """All feet sequences after taskeen at any subset of the listed boundaries."""
    boundaries = positions(rule["taskeen"], len(feet) - 1)
    results = set()
    for chosen in product([False, True], repeat=len(boundaries)):
        current = list(feet)
        for b, use in zip(boundaries, chosen):
            # Only where foot b ends short and foot b+1 starts short: 1|1 → 2.
            if use and current[b].endswith("1") and current[b + 1].startswith("1"):
                current[b] = current[b][:-1]
                current[b + 1] = "2" + current[b + 1][1:]
        results.add(tuple(current))
    return results


def expand(feet: Feet, rules: list[dict]) -> set[str]:
    """Every weight pattern a form allows under its group's rules (spaces removed)."""
    sequences = {feet}
    for rule in rules:
        apply = apply_swap if "swap" in rule else apply_taskeen
        sequences = {result for seq in sequences for result in apply(seq, rule)}
    return {"".join(seq) for seq in sequences}


def load_groups(meters: list[Meter]) -> list[MeterGroup]:
    """Configured groups plus one rule-free group for every form not in any group."""
    by_key = {(m.bahr, m.form): m for m in meters}
    if len(by_key) != len(meters):
        raise ValueError("two catalogue rows share the same (bahr, form)")
    groups, grouped = [], set()
    for spec in METER_GROUPS:
        members = tuple(by_key[key] for key in spec["members"])  # KeyError = typo in config
        variants = set().union(*(expand(m.feet, spec["rules"]) for m in members))
        groups.append(MeterGroup(spec["id"], members, frozenset(variants)))
        grouped.update(spec["members"])
    for m in meters:
        if (m.bahr, m.form) not in grouped:
            groups.append(MeterGroup(m.id, (m,), frozenset({"".join(m.feet)})))
    return groups


def target_groups(groups: list[MeterGroup]) -> dict[str, MeterGroup]:
    """Map the project's target ids (M1–M5) to the groups holding their forms."""
    by_member = {(m.bahr, m.form): g for g in groups for m in g.members}
    return {target: by_member[key] for target, key in TARGET_METERS.items()}


def main() -> None:
    """Build all groups, check the targets and report variant counts and overlaps."""
    meters = load_meters()
    groups = load_groups(meters)
    print(f"forms: {len(meters)}   groups: {len(groups)}   "
          f"patterns: {sum(len(g.variants) for g in groups)}")
    print("groups with rules (members -> allowed patterns):")
    for g in groups:
        if len(g.members) > 1 or len(g.variants) > 1:
            print(f"  {g.id:30s} {len(g.members)} -> {len(g.variants)}")

    print("targets:")
    for target, group in target_groups(groups).items():
        expected = EXPECTED_TARGET_PATTERNS[target].replace(" ", "")
        ok = expected in group.variants
        print(f"  {target} {group.id:22s} {len(group.variants):3d} patterns   "
              f"CLAUDE.md pattern {'included' if ok else 'MISSING'}")

    owners: dict[str, list[str]] = defaultdict(list)
    for g in groups:
        for pattern in g.variants:
            owners[pattern].append(g.id)
    shared = {p: ids for p, ids in owners.items() if len(ids) > 1}
    print(f"patterns allowed by more than one group: {len(shared)}")
    for pattern, ids in sorted(shared.items()):
        print(f"  {pattern:26s} {', '.join(ids)}")


if __name__ == "__main__":
    main()
