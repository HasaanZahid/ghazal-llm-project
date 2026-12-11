"""Meter catalogue and matcher tests on famous misras whose meter is known."""
import pytest

from scanner.meters import (
    EXPECTED_TARGET_PATTERNS, edit_distance, expand, load_groups, load_matcher, load_meters,
    target_groups,
)
from scanner.syllabify import Syllable, scan_misra


@pytest.fixture(scope="module")
def matcher():
    return load_matcher()


@pytest.mark.parametrize("misra, group", [
    ("dil-e-nādāñ tujhe huā kyā hai", "khafif_mahzuf"),                       # Ghalib, M3
    ("aaḳhir is dard kī davā kyā hai", "khafif_mahzuf"),                      # needs alif wasl
    ("hazāroñ ḳhvāhisheñ aisī ki har ḳhvāhish pe dam nikle", "hazaj_01"),     # Ghalib, M2
    ("bahut nikle mire armān lekin phir bhī kam nikle", "hazaj_01"),
    ("kahāñ maiḳhāne kā darvāza 'ġhālib' aur kahāñ vaa.iz", "hazaj_01"),      # aur = 2
    ("sitāroñ se aage jahāñ aur bhī haiñ", "mutaqarib_01"),                   # Iqbal, aur = 21
    ("abhī ishq ke imtihāñ aur bhī haiñ", "mutaqarib_01"),
    ("ham ko maalūm hai jannat kī haqīqat lekin", "ramal_musamman_makhboon"),  # Ghalib
])
def test_known_misras_match_their_meter(matcher, misra: str, group: str) -> None:
    syllables = scan_misra(misra)
    assert group in matcher.matches(syllables)
    assert matcher.similarity(syllables, group) == 1.0


def test_targets_contain_claude_md_patterns() -> None:
    for target, group in target_groups(load_groups(load_meters())).items():
        assert EXPECTED_TARGET_PATTERNS[target].replace(" ", "") in group.variants


def test_taskeen_only_at_listed_boundary() -> None:
    # Hazaj اخرب مکفوف سالم: taskeen between feet 2 and 3 gives اخرب سالم, nothing else.
    variants = expand(("221", "1221", "1221", "1222"), [{"taskeen": [2]}])
    assert variants == {"221122112211222", "22112222211222"}


def test_kamil_cannot_swap_every_foot() -> None:
    variants = expand(("11212",) * 2, [{"swap": [["متفاعلن", "مستفعلن"]], "feet": "all",
                                         "not_all": True}])
    assert "22122212" not in variants and len(variants) == 3


def test_extra_final_short_is_free() -> None:
    syllables = [Syllable("x", w) for w in (2, 1, 2, 1)]
    assert edit_distance(syllables, [2, 1, 2]) == 0


def test_wrong_meter_scores_below_one(matcher) -> None:
    syllables = scan_misra("hazāroñ ḳhvāhisheñ aisī ki har ḳhvāhish pe dam nikle")
    assert "khafif_mahzuf" not in matcher.matches(syllables)
    assert matcher.similarity(syllables, "khafif_mahzuf") < 1.0


@pytest.mark.parametrize("rukn, weights", [
    ("مفاعلاتن", "12122"),   # mu-fā-ʿi-lā-tun (Jamil); was wrongly 121122
    ("مفاعلتن", "12112"),    # mu-fā-ʿa-la-tun (Wafir)
    ("متفاعلن", "11212"),    # mu-ta-fā-ʿi-lun (Kamil)
    ("فاعلاتن", "2122"),
    ("مفاعیلن", "1222"),
])
def test_rukn_weights(rukn: str, weights: str) -> None:
    from scanner.meters import rukn_weight
    assert rukn_weight(rukn) == weights


def test_misra_fits_only_through_an_alternative_reading() -> None:
    from scanner.meters import load_matcher, misra_groups
    matcher = load_matcher()
    # Real misra from the dataset: "koī" must be read ku-ī (12) for Hazaj musaddas mahzuf.
    assert "hazaj_10" in misra_groups(matcher, "koī ab ke zamāne meñ na hogā")
    assert "hazaj_10" not in matcher.matches(scan_misra("koī ab ke zamāne meñ na hogā"))
