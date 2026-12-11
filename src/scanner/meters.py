"""Meter groups and their allowed weight patterns (1 = short, 2 = long), and the matcher."""
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

# Scripts run as `python src/scanner/meters.py`, so src/ is not on the path by default.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    ALL_BOUNDARIES, METER_CATALOGUE, METER_GROUPS, RUKN_WEIGHTS, TARGET_METERS,
)
from scanner.syllabify import LONG, SHORT, Syllable, scan_readings  # noqa: E402

PATTERN_END = "end"  # trie key marking that a full pattern ends at this node

# Patterns from CLAUDE.md; each must be among its target group's variants.
EXPECTED_TARGET_PATTERNS = {
    "M1": "2122 2122 2122 212",
    "M2": "1222 1222 1222 1222",
    "M3": "2122 1212 22",
    "M4": "1212 1122 1212 22",
    "M5": "1122 1122 1122 112",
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


class MeterMatcher:
    """Find which meter groups a scanned misra fits, and how close it is to a group."""

    def __init__(self, groups: list[MeterGroup]):
        """Index every allowed pattern in a trie of weight digits for fast exact matching."""
        self.groups = {g.id: g for g in groups}
        self.trie: dict = {}
        for g in groups:
            for pattern in g.variants:
                node = self.trie
                for digit in pattern:
                    node = node.setdefault(int(digit), {})
                node.setdefault(PATTERN_END, set()).add(g.id)

    def matches(self, syllables: Sequence[Syllable]) -> set[str]:
        """Ids of every group with an allowed pattern this misra can be read as."""
        found: set[str] = set()
        seen: set[tuple[int, int]] = set()

        def walk(i: int, node: dict) -> None:
            if (i, id(node)) in seen:
                return
            seen.add((i, id(node)))
            remaining = len(syllables) - i
            if remaining == 0:
                found.update(node.get(PATTERN_END, ()))
                return
            s = syllables[i]
            if remaining == 1 and SHORT in possible_weights(s):
                # Note 9: one extra final consonant after the last foot is always allowed.
                found.update(node.get(PATTERN_END, ()))
            if s.optional:
                walk(i + 1, node)
            for weight in possible_weights(s):
                if weight in node:
                    walk(i + 1, node[weight])

        walk(0, self.trie)
        return found

    def similarity(self, syllables: Sequence[Syllable], group_id: str) -> float:
        """1 − normalised edit distance to the group's closest pattern (1.0 = exact fit)."""
        best = 0.0
        for pattern in self.groups[group_id].variants:
            weights = [int(d) for d in pattern]
            best = max(best, 1 - edit_distance(syllables, weights) / len(weights))
        return max(best, 0.0)


def possible_weights(s: Syllable) -> tuple[int, ...]:
    """Weights a syllable may take in a meter: both if flexible, else its own."""
    return (SHORT, LONG) if s.flexible else (s.weight,)


def edit_distance(syllables: Sequence[Syllable], pattern: list[int]) -> int:
    """Fewest insertions, deletions and substitutions to fit the pattern.

    Flexible syllables match either weight and optional syllables may be dropped for
    free; one extra final short syllable is also free (note 9), so an exact fit is 0.
    """
    n, m = len(syllables), len(pattern)
    # dist[i][j]: cost of fitting the first i syllables to the first j pattern weights.
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        s = syllables[i - 1]
        drop_cost = 0 if s.optional else 1
        dist[i][0] = dist[i - 1][0] + drop_cost
        for j in range(1, m + 1):
            fits = pattern[j - 1] in possible_weights(s)
            dist[i][j] = min(dist[i - 1][j - 1] + (0 if fits else 1),
                             dist[i - 1][j] + drop_cost,
                             dist[i][j - 1] + 1)
    best = dist[n][m]
    if n and SHORT in possible_weights(syllables[-1]):
        best = min(best, dist[n - 1][m])
    return best


def misra_groups(matcher: MeterMatcher, en: str) -> set[str] | None:
    """Groups any reading of a transliterated misra fits; None if it can't be scanned."""
    readings = scan_readings(en)
    if readings is None:
        return None
    return set().union(*(matcher.matches(r) for r in readings))


def load_matcher() -> MeterMatcher:
    """Matcher over every group in the catalogue."""
    return MeterMatcher(load_groups(load_meters()))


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
