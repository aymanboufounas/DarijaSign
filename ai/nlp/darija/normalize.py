"""Text normalisation for the English → Darija task.

Three levels are used, and they must not be mixed up:

* ``clean_*``  applied to training data and to model input and output. It removes
  noise (spaces, quotes, diacritics, tatweel) but keeps the spelling.
* ``key_*``    a looser form used only to detect duplicates and to build
  leak-free splits. Two sentences with the same key are "the same sentence".
* ``fold_*``   used only for the *normalised* evaluation scores. Darija has no
  official spelling, so ``bzzaf`` / ``bzaf`` or ``خدمة`` / ``خدما`` are folded
  together before scoring. Raw scores are always reported as well.
"""

import re
import unicodedata

ARABIC_LETTER = re.compile(r"[\u0621-\u064A\u067E\u0686\u06A4\u06A9\u06AD\u06AF\u06CC]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# Harakat, shadda, sukun, superscript alif and the Quranic marks, plus tatweel.
# Arabic-Indic digits (U+0660-0669) are deliberately left alone.
ARABIC_MARKS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "«": '"', "»": '"'})
SPACES = re.compile(r"\s+")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _base(text):
    text = unicodedata.normalize("NFKC", str(text)).translate(QUOTES)
    return SPACES.sub(" ", text).strip()


# ---------------------------------------------------------------- English


def clean_english(text):
    """Model input: Unicode, quotes and spaces normalised; case kept for NLLB."""
    text = _base(text)
    return re.sub(r"\s+([?.!,;:])", r"\1", text)


def key_english(text):
    return SPACES.sub(" ", PUNCT.sub(" ", clean_english(text).casefold())).strip()


# ---------------------------------------------------------------- Darija, Arabic script


ARABIC_PUNCT = str.maketrans({"?": "؟", ",": "،", ";": "؛"})


def clean_arabic(text):
    """Training target: no diacritics or tatweel, Arabic punctuation, Moroccan letters kept (ڭ, ڤ)."""
    text = ARABIC_MARKS.sub("", _base(text)).translate(ARABIC_PUNCT)
    text = re.sub(r"\s+([؟.!،؛:])", r"\1", text)
    return SPACES.sub(" ", text).strip()


def key_arabic(text):
    text = clean_arabic(text)
    text = re.sub("[أإآٱ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    return SPACES.sub(" ", PUNCT.sub(" ", text)).strip()


def fold_arabic(text):
    """Evaluation only: spelling variants folded (alif, ta marbuta, alif maqsura, ڭ/ك)."""
    text = key_arabic(text).replace("ڭ", "ك").replace("گ", "ك").replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"(.)\1+", r"\1", text)


# ---------------------------------------------------------------- Darija, Latin script (Arabizi)


def clean_latin(text):
    """Training target: lower case (the corpora use capitals inconsistently), spaces and quotes normalised."""
    text = clean_english(text).lower()
    return text


def key_latin(text):
    return SPACES.sub(" ", PUNCT.sub(" ", clean_latin(text))).strip()


ARABIZI_FOLDS = (
    ("ch", "x"), ("sh", "x"), ("kh", "5"), ("gh", "4"), ("ou", "u"), ("oo", "u"),
    ("8", "h"), ("2", ""), ("e", "a"), ("é", "a"), ("o", "u"), ("y", "i"),
)


def fold_latin(text):
    """Evaluation only: common Arabizi spelling variants folded (ch/x, ou/u, 8/h, vowels)."""
    text = key_latin(text)
    for old, new in ARABIZI_FOLDS:
        text = text.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", text)


# ---------------------------------------------------------------- script checks


def arabic_share(text):
    letters = ARABIC_LETTER.findall(text) + LATIN_LETTER.findall(text)
    return len(ARABIC_LETTER.findall(text)) / len(letters) if letters else 0.0


def is_arabic_script(text, minimum=0.9):
    return arabic_share(text) >= minimum


def is_latin_script(text):
    return bool(LATIN_LETTER.search(text)) and not ARABIC_LETTER.search(text)


def words(text):
    return len(text.split())


CLEAN = {"en": clean_english, "arab": clean_arabic, "latn": clean_latin}
KEY = {"en": key_english, "arab": key_arabic, "latn": key_latin}
FOLD = {"arab": fold_arabic, "latn": fold_latin}
