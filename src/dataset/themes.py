"""Theme keywords: each couplet's theme is one classic ghazal theme word it contains.

The dataset has no theme labels, so the theme is taken from the couplet itself. Only
words from THEMES count (content nouns a user could pick in the app), plural and oblique
forms included. When a couplet has several, the rarest wins, because it says the most
about the couplet (دل is in so many couplets that it tells little). The qafia and radif
are skipped: they are given to the model separately.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.lexicon import word_key  # noqa: E402

NO_THEME = ""
THEMES = [
    # love and the beloved
    "دل", "عشق", "محبت", "حسن", "جمال", "یار", "محبوب", "صنم", "دوست", "دشمن", "رقیب",
    "قاتل", "وفا", "جفا", "ستم", "وصل", "ہجر", "فراق", "انتظار", "وعدہ", "شکوہ", "آرزو",
    "تمنا", "حسرت", "امید", "یاد", "غم", "درد", "زخم", "اشک", "آنسو", "خون", "جگر", "سینہ",
    "جان", "دوا", "مسیحا", "دیوانہ", "جنوں", "وحشت", "ہوش", "تنہائی", "خوشی",
    # the beloved's face
    "آنکھ", "نظر", "نگاہ", "زلف", "لب", "چہرہ", "رخ", "ادا", "آئینہ",
    # time and fate
    "زندگی", "موت", "عمر", "جوانی", "وقت", "زمانہ", "قسمت", "تقدیر", "دنیا",
    # day and night
    "شب", "رات", "دن", "صبح", "شام", "چاند", "سورج", "ستارہ", "آسمان", "زمین", "خواب", "نیند",
    "شمع", "پروانہ", "چراغ", "روشنی", "اندھیرا", "سایہ", "دھوپ",
    # nature
    "بہار", "خزاں", "گل", "پھول", "چمن", "باغ", "بلبل", "صیاد", "قفس", "آشیاں", "صحرا", "دشت",
    "دریا", "سمندر", "ساحل", "کشتی", "طوفان", "موج", "بارش", "بادل", "صبا", "آگ", "پتھر",
    # the tavern
    "ساقی", "شراب", "مے", "میکدہ", "جام", "پیمانہ", "رند",
    # faith
    "خدا", "دعا", "سجدہ", "کعبہ", "بت", "حرم", "زاہد", "واعظ", "شیخ",
    # place and journey
    "شہر", "گھر", "در", "دیوار", "راہ", "منزل", "سفر", "گلی",
    # speech and silence
    "بات", "حرف", "لفظ", "خاموشی", "صدا", "آواز", "شعر", "غزل", "نغمہ",
]
# ہوا (wind) is left out: it is far more often the verb "happened".
# Endings that turn a theme word into its plural or oblique forms (آنکھ → آنکھوں، آنکھیں).
SUFFIXES = ("", "وں", "یں", "ے", "و", "ات", "اں")
# Words whose final ا changes in the oblique (اندھیرا → اندھیرے). Most don't (دنیا، دوا),
# and stripping theirs would match other words (دوا → دو "two").
INFLECTING_ALIF = {"اندھیرا"}


def theme_forms() -> dict[str, str]:
    """Every written form of every theme word, mapped to the theme word."""
    forms: dict[str, str] = {}
    for theme in THEMES:
        stems = [theme]
        if theme.endswith("ہ") or theme in INFLECTING_ALIF:
            stems.append(theme[:-1])   # چہرہ → چہرے، ستارہ → ستاروں
        for stem in stems:
            for suffix in SUFFIXES:
                forms.setdefault(word_key(stem + suffix), theme)
    return forms


FORMS = theme_forms()


def themes_in(record: dict) -> set[str]:
    """Theme words in a couplet, leaving out its qafia and radif."""
    skip = {word_key(record["qafia"] or "")} | {word_key(w) for w in (record["radif"] or "").split()}
    words = (record["misra_1"] + " " + record["misra_2"]).split()
    return {FORMS[k] for k in (word_key(w) for w in words) if k in FORMS and k not in skip}


def theme_counts(records: list[dict]) -> Counter:
    """How many couplets contain each theme word, used to find the rarest."""
    return Counter(t for r in records for t in themes_in(r))


def pick_theme(record: dict, counts: Counter) -> str:
    """The couplet's rarest theme word, or NO_THEME if it has none."""
    found = themes_in(record)
    if not found:
        return NO_THEME
    return min(sorted(found), key=lambda t: counts[t])
