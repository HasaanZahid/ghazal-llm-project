"""Split transliterated (`en`) Urdu words into syllables and give each a weight: 1 short, 2 long."""
import itertools
import re
from dataclasses import dataclass

SHORT, LONG = 1, 2

# Longest first, so "aa" is read as one long vowel and not as "a" + "a".
LONG_VOWELS = ("aa", "ii", "uu", "ai", "au", "ā", "ī", "ū", "e", "o", "ē", "ō")
SHORT_VOWELS = ("a", "i", "u")
VOWELS = LONG_VOWELS + SHORT_VOWELS

# Consonants that take a following "h" as aspiration (one letter in Urdu: بھ، کھ، ش، خ ...).
ASPIRABLE = set("bpcdgjkstzḍḳġ")
# m/n + h is a single aspirated letter only in these pronoun stems (tumheñ, unheñ),
# not in words like tanhā where n and h are separate letters.
ASPIRATED_NASAL_STEM = re.compile(r"^(tum|un|in|jin|kin)h")

NASAL = "ñ"          # nun ghunna: silent after a long vowel, a real "n" after a short one
AIN = "'"            # ain inside a word acts as a consonant
SEPARATOR = "."      # separates letters (hiatus or ain), never a sound of its own
IZAFAT = ("e", "o")  # the -e- of izafat and the -o- of "and" inside hyphenated compounds
STRIP_CHARS = "'‘’“”\"!?,;:*="  # pen-name quotes and punctuation around words
VOWEL_LETTERS = "aāiīuūeoēō"
# Words whose final consonant beat poets may drop: "aur" scans as 21 or as 2.
DROPPABLE_FINAL = {"aur"}
# Vowels a following ain shortens: Rekhta writes اِع، بَع، مُع، ماع as e' / baa' / mo' / mā'.
SHORT_BEFORE_AIN = ("e", "o", "aa", "ā")
# Rekhta writes zer/pesh before ہ as e/o (ehsās, mohabbat, chehra): the vowel is short.
# Not in the be- prefix before a vowel (be-had) or in koh/deh, where the vowel is long.
LONG_BEFORE_H = re.compile(r"^(beh[aāiīuū]|(koh|deh)(e|o)?$)")
# Short vowel + ñ: in rañg/jañg the n is pronounced, in hañs/añdherā it is only nasal
# colour. The spelling can't tell them apart, so both readings are tried.
SHORT_NASAL = re.compile(r"(?<![aāiīuūeoēō])([aiu])ñ")
# Rekhta spells dunyā/daryā/faryād as duniyā/dariyā/fariyād; poets use both forms.
# Only after an earlier vowel, so liye/kiyā/diyā keep their i.
INSERTED_I = re.compile(r"([aāiīuūeoēō][^aāiīuūeoēō.'\-]+)iy(?=[aāiīuūeoēō])")
# Words poets also pronounce another way, found by the dataset self-check
# (self_check.py): each fails its ghazal's meter in most misras when read only as written.
PRONUNCIATION_VARIANTS = [
    (re.compile(r"^koī$"), "kuī"),                  # ko-ī 22 or ku-ī 12
    (re.compile(r"^tarah$"), "tarh"),               # ta-rah 12 or tarh 21
    (re.compile(r"^pahuñch"), "pahch"),             # pahuñchā = pah-chā
    (re.compile(r"^sambh"), "sabh"),                # sambhal = sa-bhal
    (re.compile(r"^rakh(ā|e|ī)$"), r"rakkh\1"),     # Delhi rakkhā
    (re.compile(r"^chārāgar"), "chāragar"),         # چارہ گر: the he is a short a
    (re.compile(r"^yūñhī$"), "yuhī"),               # yūñ-hī or yu-hī
]
MAX_READINGS = 64  # cap on alternative readings per misra


@dataclass
class Syllable:
    """One prosodic unit. `flexible`: either weight fits. `optional`: the meter may drop it."""
    text: str
    weight: int
    flexible: bool = False
    optional: bool = False


@dataclass
class Phone:
    """One letter-sound: a consonant or a vowel."""
    text: str
    is_vowel: bool
    is_long: bool = False
    hamza: bool = False  # vowel after a hamza (jā.egā, qaa.em): short, flexible when open


def clean_word(word: str) -> str:
    """Lowercase and strip quotes/punctuation; T/D/Ḍ case only marks retroflex, not weight."""
    return word.strip(STRIP_CHARS).lower()


def is_scannable(word: str) -> bool:
    """False if the word still holds Urdu script or other characters we can't scan."""
    return bool(word) and all(ch.isascii() or ch in "āīūēōñḍḳġ" for ch in word)


def to_phones(word: str) -> list[Phone]:
    """Turn a cleaned word into a list of vowel and consonant phones."""
    # "a.a" / "e.a" / "o'a" before a single consonant write ain (ma.alūm = ma'lūm,
    # e.atibār = e'tibār), so the ain closes the syllable. Before a doubled consonant
    # (ta.alluq = ta-'al-luq) the ain opens the next syllable instead.
    word = re.sub(r"([aeo])[.']a(?=([^aāiīuūeoēō.'])(?!\2)|$)", r"\1" + AIN, word)
    # "." between a consonant and a vowel is ain/hamza starting the next syllable (sham.a).
    word = re.sub(r"(?<=[^aāiīuūeoēō.'\-])\.(?=[aāiīuūeoēō])", AIN, word)
    short_before_h = not LONG_BEFORE_H.match(word)
    aspirated_nasal = ASPIRATED_NASAL_STEM.match(word)
    phones: list[Phone] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch in (SEPARATOR, "-"):
            i += 1
            continue
        vowel = next((v for v in VOWELS if word.startswith(v, i)), None)
        if vowel:
            is_long = vowel in LONG_VOWELS
            after_hamza = i > 0 and word[i - 1] == SEPARATOR and bool(phones) and phones[-1].is_vowel
            hamza = after_hamza and vowel in IZAFAT
            if hamza or (vowel in IZAFAT and short_before_h and word.startswith("h", i + 1)):
                is_long = False
            phones.append(Phone(vowel, True, is_long, hamza))
            i += len(vowel)
            continue
        if ch == NASAL and phones and phones[-1].is_vowel and (phones[-1].is_long or phones[-1].hamza):
            i += 1  # nasalises the long vowel before it, adds no weight
            continue
        if ch == AIN and phones and phones[-1].text in SHORT_BEFORE_AIN:
            phones[-1] = Phone(phones[-1].text, True, False)
        next_is_h = word.startswith("h", i + 1)
        joins_h = ch in ASPIRABLE or (aspirated_nasal and i == aspirated_nasal.end() - 2)
        if next_is_h and joins_h:
            # "chh" (چھ) is ch (چ) plus aspiration: one letter, not ch + h.
            length = 3 if word.startswith("chh", i) else 2
            phones.append(Phone(word[i:i + length], False))
            i += length
            continue
        phones.append(Phone(ch, False))
        i += 1
    return phones


def phones_to_syllables(phones: list[Phone]) -> list[Syllable]:
    """Group phones into syllables: each vowel takes one onset consonant, the rest are codas."""
    vowel_positions = [i for i, p in enumerate(phones) if p.is_vowel]
    if not vowel_positions:
        return []
    syllables = []
    for n, v in enumerate(vowel_positions):
        # Onset: one consonant before the vowel (all of them for the word's first vowel, as in kyā).
        start = 0 if n == 0 else v - 1 if not phones[v - 1].is_vowel else v
        end = vowel_positions[n + 1] - 1 if n + 1 < len(vowel_positions) else len(phones)
        if n + 1 < len(vowel_positions) and phones[end].is_vowel:
            end += 1  # next vowel has no onset (hiatus), so no consonant is borrowed
        codas = [p for p in phones[v + 1:end] if not p.is_vowel]
        vowel = phones[v]
        text = "".join(p.text for p in phones[start:end])
        weight = LONG if (vowel.is_long or codas) else SHORT
        syllables.append(Syllable(text, weight, flexible=vowel.hamza and not codas))
        # An extra closing consonant (kaam = kā + m, dard = dar + d) counts as one more short.
        # A third consonant (dost) is not pronounced as a separate beat.
        if (vowel.is_long and codas) or len(codas) >= 2:
            syllables[-1].text = text[: len(text) - len(codas[-1].text)]
            syllables.append(Syllable(codas[-1].text, SHORT))
    return syllables


def syllabify_word(word: str) -> list[Syllable]:
    """Syllables of one word; a final open syllable is flexible (ke, ko, na can go either way)."""
    syllables = phones_to_syllables(to_phones(word))
    if syllables and syllables[-1].text[-1] in VOWEL_LETTERS:
        syllables[-1].flexible = True
    if word in DROPPABLE_FINAL:
        syllables[-1].optional = True
    return syllables


def apply_alif_wasl(previous: list[Syllable], word: list[Syllable]) -> None:
    """Let a final consonant join a following vowel-initial word (dil us → di-lus)."""
    if not previous or not word or word[0].text[0] not in VOWEL_LETTERS:
        return
    last = previous[-1]
    if last.text[-1] in VOWEL_LETTERS:
        return
    if not any(ch in VOWEL_LETTERS for ch in last.text):
        last.optional = True   # kā-m aa → kā-mā: the lone consonant beat disappears
    else:
        last.flexible = True   # ḳhir is → ḳhi-ris: the closed syllable opens and turns short


def join_izafat(word: str) -> list[str]:
    """Split a hyphenated word, gluing izafat -e-/-o- onto the part before it (mard-e → marde)."""
    parts = [p for p in word.split("-") if p]
    joined: list[str] = []
    for part in parts:
        if part in IZAFAT and joined:
            joined[-1] += part
        else:
            joined.append(part)
    return joined


def word_readings(word: str) -> list[str]:
    """The word as written, plus the spellings it may also be pronounced as (hañs → has)."""
    readings = [word]
    for pattern, replacement in PRONUNCIATION_VARIANTS:
        readings += [pattern.sub(replacement, r) for r in readings if pattern.search(r)]
    for pattern, replacement in ((SHORT_NASAL, r"\1"), (INSERTED_I, r"\1y")):
        readings += [pattern.sub(replacement, r) for r in readings]
    return list(dict.fromkeys(readings))


def misra_words(misra: str) -> list[str] | None:
    """Cleaned words of a misra with izafat joined; None if a word can't be scanned."""
    words = []
    for raw in misra.split():
        for word in join_izafat(clean_word(raw)):
            word = clean_word(word)
            if not word:
                continue
            if not is_scannable(word):
                return None
            words.append(word)
    return words


def scan_words(words: list[str]) -> list[Syllable]:
    """Syllables of a sequence of cleaned words, joining them across alif wasl."""
    syllables: list[Syllable] = []
    previous: list[Syllable] = []
    for word in words:
        current = syllabify_word(word)
        apply_alif_wasl(previous, current)
        syllables.extend(current)
        previous = current
    return syllables


def scan_misra(misra: str) -> list[Syllable] | None:
    """Syllables of a whole misra as written, or None if a word can't be scanned."""
    words = misra_words(misra)
    return None if words is None else scan_words(words)


def scan_readings(misra: str) -> list[list[Syllable]] | None:
    """Every reading of a misra (as written first), or None if a word can't be scanned."""
    words = misra_words(misra)
    if words is None:
        return None
    choices = itertools.product(*(word_readings(w) for w in words))
    return [scan_words(list(c)) for c in itertools.islice(choices, MAX_READINGS)]


def weight_pattern(syllables: list[Syllable]) -> str:
    """Weights as a digit string, e.g. "2122"; flexible syllables are not marked here."""
    return "".join(str(s.weight) for s in syllables)
