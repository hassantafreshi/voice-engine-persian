"""Numbers in words, each word with its phones.

Number words are a closed set, so nothing here is left to the lexicon: «نه» made from «۹» is /noh/ and
never /na/, and the «و» inside a number is the linking /o/ of speech (bist-o panj), not /va/.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..ir import Break, Ezafe, Kind, Reading, Word

ZERO = "صفر"
ONES = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")
THOUSAND, MILLION, MILLIARD, TRILLION = "هزار", "میلیون", "میلیارد", "تریلیون"

# «ششصد» is /SeSsad/, not the reduced /Sisad/: that is one consonant away from «سیصد» /sisad/, in amounts.
PHONES: dict[str, str] = {
    "صفر": "sefr", "یک": "yek", "دو": "do", "سه": "se", "چهار": "CahAr", "پنج": "panj", "شش": "SeS",
    "هفت": "haft", "هشت": "haSt", "نه": "noh", "ده": "dah", "یازده": "yAzdah", "دوازده": "davAzdah",
    "سیزده": "sizdah", "چهارده": "CahArdah", "پانزده": "pAnzdah", "شانزده": "SAnzdah", "هفده": "hefdah",
    "هجده": "hejdah", "نوزده": "nuzdah", "بیست": "bist", "سی": "si", "چهل": "Cehel", "پنجاه": "panjAh",
    "شصت": "Sast", "هفتاد": "haftAd", "هشتاد": "haStAd", "نود": "navad", "صد": "sad", "دویست": "devist",
    "سیصد": "sisad", "چهارصد": "CahArsad", "پانصد": "pAnsad", "ششصد": "SeSsad", "هفتصد": "haftsad",
    "هشتصد": "haStsad", "نهصد": "nohsad", "هزار": "hezAr", "میلیون": "milyun", "میلیارد": "milyArd",
    "تریلیون": "terilyun", "نیم": "nim", "ربع": "rob?", "و": "o",
}
# Spoken spellings of the same numbers, met in chat; they are read as typed and never emitted.
SPOKEN: dict[str, str] = {
    "یه": "ye", "چار": "CAr", "شیش": "SiS", "پونزده": "punzdah", "شونزده": "Sunzdah", "هیفده": "hivdah",
    "هیجده": "hijdah", "هژده": "heZdah", "یکصد": "yeksad", "پونصد": "punsad", "شیشصد": "SiSsad",
}
# Not formed by adding «م»: the vowel or the consonant of the number changes.
IRREGULAR_ORDINALS = {"دو": ("دوم", "dovvom"), "سه": ("سوم", "sevvom"), "سی": ("سی‌ام", "si?om")}

MAX_AMOUNT_DIGITS = 15  # a longer bare run is an identifier, not an amount
MAX_SPOKEN_DIGITS = 36  # beyond this no reader keeps count, separators or not


@dataclass(slots=True)
class Said:
    """One word the verbaliser says. `at` is its own place in the text; None means the whole expression."""

    norm: str
    phones: str = ""
    pos: str = "NUM"
    ezafe: Ezafe | None = Ezafe.NONE      # None: left open for the structural passes
    brk: Break = Break.NONE
    kind: Kind = Kind.WORD
    at: tuple[int, int] | None = None


def said(norm: str, phones: str = "") -> Said:
    return Said(norm, phones or PHONES[norm])


def link() -> Said:
    return Said("و", "o", "CCONJ")


def joined(parts: list[list[Said]]) -> list[Said]:
    """The parts of one number with the linking /o/ between them."""
    out: list[Said] = []
    for part in parts:
        if out:
            out.append(link())
        out += part
    return out


def _below_1000(n: int) -> list[Said]:
    parts: list[list[Said]] = []
    if n >= 100:
        parts.append([said(HUNDREDS[n // 100])])
    rest = n % 100
    if 10 <= rest < 20:
        parts.append([said(TEENS[rest - 10])])
    else:
        if rest >= 20:
            parts.append([said(TENS[rest // 10])])
        if rest % 10:
            parts.append([said(ONES[rest % 10])])
    return joined(parts)


def _below_million(n: int) -> list[Said]:
    thousands, rest = divmod(n, 1000)
    parts = []
    if thousands:  # «هزار», never «یک هزار»
        parts.append((_below_1000(thousands) if thousands > 1 else []) + [said(THOUSAND)])
    if rest:
        parts.append(_below_1000(rest))
    return joined(parts)


def cardinal(n: int) -> list[Said]:
    """Any whole number. Up to 10^15 large amounts are counted in «میلیارد» («دو هزار و پانصد میلیارد»), as
    money is; above it in «تریلیون», which repeats for numbers nobody has a name for."""
    if n == 0:
        return [said(ZERO)]
    parts: list[list[Said]] = []
    if n >= 10 ** MAX_AMOUNT_DIGITS:
        trillions, n = divmod(n, 10**12)
        parts.append(cardinal(trillions) + [said(TRILLION)])
    milliards, n = divmod(n, 10**9)
    millions, n = divmod(n, 10**6)
    if milliards:
        parts.append(_below_million(milliards) + [said(MILLIARD)])
    if millions:
        parts.append(_below_1000(millions) + [said(MILLION)])
    if n:
        parts.append(_below_million(n))
    return joined(parts)


def group(digits: str) -> list[Said]:
    """One group of digits: its leading zeros one by one, so that none is lost, then the rest as a number."""
    rest = digits.lstrip("0")
    return [said(ZERO) for _ in range(len(digits) - len(rest))] + (cardinal(int(rest)) if rest else [])


def groups(parts: list[str]) -> list[Said]:
    """Groups of digits, a short pause after each but the last."""
    out: list[Said] = []
    for i, part in enumerate(parts):
        words = group(part)
        if words and i < len(parts) - 1:
            words[-1].brk = Break.MINOR
        out += words
    return out


def split_pairs(digits: str) -> list[str]:
    """In twos; an odd run starts with a group of three, as people read a code aloud."""
    first = min(3, len(digits)) if len(digits) % 2 else 0
    head = [digits[:first]] if first else []
    return head + [digits[i : i + 2] for i in range(first, len(digits), 2)]


def split_mobile(digits: str) -> list[str]:
    """0912 345 67 89."""
    return [digits[:4], digits[4:7], digits[7:9], digits[9:]]


def split_landline(digits: str) -> list[str]:
    """021 and the number in twos."""
    return [digits[:3], *split_pairs(digits[3:])]


def split_national(digits: str) -> list[str]:
    """001 234 56 78."""
    return [digits[:3], digits[3:6], digits[6:8], digits[8:]]


def split_document(raw: list[str]) -> list[str]:
    """The parts of an invoice number: up to four digits as one number, longer ones in twos."""
    out: list[str] = []
    for part in raw:
        out += [part] if len(part) <= 4 and not part.startswith("0") else split_pairs(part)
    return out


def number(digits: str, typed_as_amount: bool = False) -> list[Said]:
    """A run of digits with nothing to say what it is. `typed_as_amount`: it had thousands separators."""
    if len(digits.lstrip("0")) > (MAX_SPOKEN_DIGITS if typed_as_amount else MAX_AMOUNT_DIGITS):
        return groups(split_pairs(digits))
    return group(digits)


def decimal(whole: str, fraction: str) -> list[Said]:
    """«سه ممیز پنج», «صفر ممیز صفر پنج». More than three places are said digit by digit: «سه ممیز یک
    چهار یک شش» can be followed, «هزار و چهارصد و شانزده» after a point cannot."""
    places = group(fraction) if len(fraction) <= 3 else [w for d in fraction for w in group(d)]
    return [*number(whole), Said("ممیز", "momayyez", "NOUN"), *places]


def ordinal_word(word: Said, superlative: bool = False) -> Said:
    norm, phones = IRREGULAR_ORDINALS.get(word.norm, (word.norm + "م", word.phones + "om"))
    if superlative:
        norm, phones = norm + "ین", phones + "in"
    return replace(word, norm=norm, phones=phones, pos="ADJ")


def ordinal(digits: str, superlative: bool = False) -> list[Said]:
    """«دوازدهم», «بیست و سوم», «سی‌ام»; with `superlative` «دوازدهمین»."""
    words = number(digits)
    words[-1] = ordinal_word(words[-1], superlative)
    return words


def fraction(top: str, bottom: str) -> list[Said]:
    """«یک دوم», «سه چهارم»."""
    return cardinal(int(top)) + ordinal(bottom)


# ------------------------------------------------------------------ number words typed as words

_ORDINALS: dict[str, str] = {}
for _w in (*ONES[1:], *TEENS, *TENS[2:], *HUNDREDS[1:], THOUSAND, MILLION, MILLIARD):
    for _s in (False, True):
        _o = ordinal_word(said(_w), _s)
        _ORDINALS[_o.norm] = _o.phones
_ORDINALS |= {"سی‌ام": "si?om", "سی‌امین": "si?omin", "سی‌ام‌ین": "si?omin"}

UNIT_WORDS = {*ONES[1:], "یه", "چار", "شیش"}
TEEN_WORDS = {*TEENS, "پونزده", "شونزده", "هیفده", "هیجده", "هژده"}
TEN_WORDS = set(TENS[2:])
HUNDRED_WORDS = {*HUNDREDS[1:], "یکصد", "پونصد", "شیشصد"}
SCALE_WORDS = {THOUSAND, MILLION, MILLIARD, TRILLION}
HALF_WORDS = {"نیم", "ربع"}
CARDINAL_WORDS = {ZERO} | UNIT_WORDS | TEEN_WORDS | TEN_WORDS | HUNDRED_WORDS | SCALE_WORDS
# Words of the set that are other words too: /na/, /deh/, /SoS/, /dow/, /safar/, "a little", /daham/ ...
AMBIGUOUS_WORDS = {"نه", "ده", "شش", "دو", "صفر", "یکم", "دهم", "نهم", "ششم", "یه"}
_ORDINAL_UNITS = {ordinal_word(said(w)).norm for w in ONES[1:]}
_ORDINAL_BELOW_100 = _ORDINAL_UNITS | {ordinal_word(said(w)).norm for w in (*TEENS, *TENS[2:])}


def word_phones(norm: str) -> str:
    """The phones of a typed number word, "" when it is not one."""
    return PHONES.get(norm) or SPOKEN.get(norm) or _ORDINALS.get(norm, "")


def _stem(norm: str) -> str:
    return norm.removesuffix("ین") if norm.endswith("مین") else norm


def continues(left: str, right: str) -> bool:
    """Is «left و right» one number? The second part must be of a smaller order: «بیست و پنج» is, «دو و سه»
    is two numbers and its «و» stays open."""
    right = _stem(right)
    if right in HALF_WORDS:
        return left in CARDINAL_WORDS
    if left in TEN_WORDS:
        return right in UNIT_WORDS or right in _ORDINAL_UNITS
    below_100 = right in UNIT_WORDS | TEEN_WORDS | TEN_WORDS or right in _ORDINAL_BELOW_100
    if left in HUNDRED_WORDS:
        return below_100
    if left in SCALE_WORDS:
        return below_100 or right in HUNDRED_WORDS or right == THOUSAND or right in _ORDINALS
    return False


# Of these only «نه» is held back: «نه روز تعطیله نه شب», «نه تا فردا» are "no".
_AFTER_NINE = {*SCALE_WORDS, "تومان", "تومن", "ریال", "گرم", "مثقال", "سوت", "درصد", "عیار", "دلار", "یورو"}
_COUNTED = _AFTER_NINE | set("تا نفر عدد روز ماه سال ساعت دقیقه ثانیه هفته کیلو کیلوگرم متر لیتر بار جلد دانه دونه سکه قلم فقره".split())
_DIVISIBLE = set("تومان تومن ریال دلار یورو گرم کیلوگرم کیلو مثقال سوت متر سانتی‌متر کیلومتر سال ماه هفته روز ساعت دقیقه ثانیه درجه".split())
_BEFORE_NUMBER = {"ساعت", "صفر"}


def read_typed(words: list[Word]) -> None:
    """Readings for number words that were typed as words.

    «بیست و نه هزار» gets /o/ and /noh/. A word with another sense («نه», «ده», «شش», «دو») is read as a
    number only where its neighbours show it; the rest is left to the lexicon and the passes.
    """
    sure = _links(words)
    for i, w in enumerate(words):
        phones = word_phones(w.norm) if w.kind is Kind.WORD and not w.readings and not w.marks else ""
        if not phones or w.norm == "و" or (w.norm in HALF_WORDS and i not in sure):
            continue
        if i in sure or w.norm not in AMBIGUOUS_WORDS or _shown_by_neighbours(words, i):
            _read(w, phones, "NUM" if w.norm in CARDINAL_WORDS else "ADJ")


def _read(w: Word, phones: str, pos: str) -> None:
    w.readings = [Reading(phones, pos, w.norm, sources=("verbalizer",), hard=True)]


def _norm_at(words: list[Word], i: int) -> str:
    return words[i].norm if 0 <= i < len(words) and words[i].kind is Kind.WORD else ""


def _links(words: list[Word]) -> set[int]:
    """Reads the «و» of each number as /o/ and returns the places of the words it joins."""
    sure: set[int] = set()
    for i, w in enumerate(words):
        if w.norm != "و" or w.kind is not Kind.WORD or w.readings:
            continue
        left, right = _norm_at(words, i - 1), _norm_at(words, i + 1)
        # «دو گرم و نیم», «سه ساعت و بیست دقیقه»
        after_unit = left in _DIVISIBLE and _norm_at(words, i - 2) in CARDINAL_WORDS and (
            right in HALF_WORDS or (right in CARDINAL_WORDS and _norm_at(words, i + 2) in _DIVISIBLE))
        one = continues(left, right)
        if one and words[i - 1].readings and right not in HALF_WORDS:
            words[i - 1].brk = Break.MINOR  # «۱۲۰ و ۵» are two numbers: a pause keeps them from being heard as 125
        elif one or after_unit:
            _read(w, "o", "CCONJ")
            w.ezafe_hard = words[i - 1].ezafe_hard = Ezafe.NONE
            sure |= {i + 1} if after_unit else {i - 1, i + 1}
    return sure


def _shown_by_neighbours(words: list[Word], i: int) -> bool:
    w, before, after = words[i].norm, _norm_at(words, i - 1), _norm_at(words, i + 1)
    if before in _BEFORE_NUMBER and w != "یکم":
        return True
    if w == ZERO:
        return before in CARDINAL_WORDS or after in CARDINAL_WORDS
    if w == "نه" and before in UNIT_WORDS and _norm_at(words, i - 2) in UNIT_WORDS:
        return True  # digits said one by one
    if w == "نه":
        return after in _AFTER_NINE and sum(x.norm == "نه" for x in words) == 1
    return w in CARDINAL_WORDS and after in _COUNTED
