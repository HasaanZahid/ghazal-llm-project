"""Write izafat into Urdu misras, using the transliteration to find where it is spoken."""
ZER = "ِ"              # ◌ِ  izafat after a consonant: دلِ ناداں
HE = "ہ"               # ہ
HE_HAMZA = "ۂ"         # ۂ   izafat after a silent final he: جلوۂ یار
YE = "ی"               # ی
ALEF, WAW = "ا", "و"
YE_HAMZA_BARREE = "ئے"  # ئے  izafat after a vowel letter: خدائے سخن
BARI_YE = "ے"          # ے
NOON, NOON_GHUNNA = "ن", "ں"  # ن، ں
HAMZA_ABOVE = "ٔ"      # ◌ٔ  as in سعیٔ، ۂ
ALREADY_MARKED = (ZER, HE_HAMZA, YE_HAMZA_BARREE, "ۓ", HAMZA_ABOVE)
IZAFAT, CONJUNCTION = "e", "o"   # -e- is not written in Urdu; -o- is the separate word و
EN_STRIP = "'‘’“”\"!?,;:*=."
VOWEL_ENDINGS = ("a", "ā", "i", "ī", "u", "ū", "e", "o", "ai", "au")

# Urdu final letters that can spell each transliterated ending; used to check alignment.
FINAL_LETTERS = {
    # A final ain after a vowel is not transliterated (طلوع = tulū), so vowels allow ع.
    "ā": "اہیٰع", "a": "ہاع", "ī": "یع", "i": "یہع", "ū": "وع", "u": "وع", "o": "وع", "e": "ےی",
    "ai": "ےی", "au": "و", "ñ": "ں", "n": "ن", "m": "م", "r": "ر", "l": "ل", "b": "ب",
    "p": "پ", "t": "تطۃٹ", "d": "دڈ", "ḍ": "ڑ", "s": "سصث", "z": "زذضظ", "sh": "ش",
    "zh": "ژ", "ḳh": "خ", "ġh": "غ", "ġ": "غ", "q": "ق", "k": "ک", "g": "گ", "f": "ف", "v": "و",
    "y": "ی", "j": "ج", "ch": "چ", "h": "ہحھ", "'": "ع",
}


def en_words(en: str) -> list[tuple[str, bool]]:
    """Transliterated words in Urdu word order, each with "is followed by izafat"."""
    words: list[tuple[str, bool]] = []
    for token in en.split():
        for k, part in enumerate(token.split("-")):
            core = part.strip(EN_STRIP)
            if not core:
                continue
            if core == IZAFAT and k > 0 and words:
                words[-1] = (words[-1][0], True)
            else:
                words.append((core, False))
    return words


def ending(word: str) -> str:
    """The last sound of a transliterated word, as a FINAL_LETTERS key."""
    word = word.lower()
    for key in sorted(FINAL_LETTERS, key=len, reverse=True):
        if word.endswith(key):
            return key
    if word.endswith("h") and len(word) > 1:
        return "h"  # aspirated endings (kh, gh, ...) are written with ھ
    return word[-1:]


def compatible(ur_word: str, en_word: str) -> bool:
    """True if the Urdu word's last letter can spell the transliterated word's ending."""
    letters = FINAL_LETTERS.get(ending(en_word), "")
    core = without_izafat(ur_word)
    return bool(core) and core[-1] in letters


def without_izafat(ur_word: str) -> str:
    """The word with any izafat mark already written in it removed (سایۂ → سایہ)."""
    if ur_word.endswith(YE_HAMZA_BARREE):
        return ur_word[: -len(YE_HAMZA_BARREE)]
    if ur_word.endswith(HE_HAMZA):
        return ur_word[:-1] + HE
    return ur_word.rstrip(ZER + HAMZA_ABOVE)


def mark(ur_word: str, en_word: str) -> str:
    """The Urdu word with its izafat written, following standard spelling."""
    if ur_word.endswith(ALREADY_MARKED):
        return ur_word
    vowel_final = en_word.lower().endswith(VOWEL_ENDINGS)
    if ur_word.endswith(HE) and vowel_final:
        return ur_word[:-1] + HE_HAMZA                 # جلوہ → جلوۂ
    if ur_word.endswith(YE):
        return ur_word + ZER                           # شوخی → شوخیِ
    if ur_word.endswith((ALEF, WAW)) and vowel_final:
        return ur_word + YE_HAMZA_BARREE               # خدا → خدائے
    if ur_word.endswith(BARI_YE):
        return ur_word                                 # rare (مے); left as written
    if ur_word.endswith(NOON_GHUNNA):
        return ur_word[:-1] + NOON + ZER               # جہاں → جہانِ: the n is now spoken
    return ur_word + ZER                               # دل → دلِ


def add_izafat(ur: str, en: str) -> tuple[str, str]:
    """Urdu misra with izafat written, and a status: none, added, or unaligned."""
    words = en_words(en)
    targets = [i for i, (_, izafat) in enumerate(words) if izafat]
    if not targets:
        return ur, "none"
    ur_words = ur.split()
    shift = len(ur_words) - len(words)  # nonzero when a compound is split differently
    for i in targets:
        candidates = {i, i + shift} if shift else {i}
        fits = [j for j in candidates if 0 <= j < len(ur_words) and compatible(ur_words[j], words[i][0])]
        if len(fits) != 1:
            return ur, "unaligned"
        j = fits[0]
        ur_words[j] = mark(ur_words[j], words[i][0])
    return " ".join(ur_words), "added"
