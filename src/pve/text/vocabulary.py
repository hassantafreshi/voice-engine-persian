"""The closed list of words the verbaliser may add to a text, each with its phones."""
from __future__ import annotations

from ..ir import Break, Ezafe
from ..phonemes import ezafe_form
from . import numbers
from .numbers import Said

# Every word the rules may add, with its phones. A phrase is a list of words; «ِ» after one is an ezafe.
VOCABULARY: dict[str, str] = {
    "درصد": "darsad", "در": "dar", "هزار": "hezAr", "منفی": "manfi", "مثبت": "mosbat", "حدود": "hodud",
    "کمتر": "kamtar", "بیشتر": "biStar", "از": "?az", "یا": "yA", "مساوی": "mosAvi", "تا": "tA", "بر": "bar",
    "به": "be", "توان": "tavAn", "نقطه": "noqte", "به‌علاوه": "be?alAve", "تقسیم": "taqsim", "هشتگ": "haStag",
    "ات": "?at", "دات": "dAt", "اسلش": "?eslaS", "خط": "xat", "تیره": "tire", "بخش": "baxS", "شماره": "SomAre",
    "نسخه": "nosxe", "روی": "ruye", "تومان": "tumAn", "تومن": "toman", "ریال": "riyAl", "دلار": "dolAr",
    "یورو": "yuro", "پوند": "pond", "ین": "yen", "لیر": "lir", "روبل": "rubl", "روپیه": "rupiye", "درهم": "derham",
    "یوان": "yuAn", "بیت‌کوین": "bitkoyn", "تتر": "teter", "کیلومتر": "kilumetr", "متر": "metr",
    "سانتی‌متر": "sAntimetr", "میلی‌متر": "milimetr", "کیلوگرم": "kilugeram", "گرم": "geram",
    "میلی‌گرم": "miligeram", "میکروگرم": "mikrogeram", "لیتر": "litr", "میلی‌لیتر": "mililitr", "سی‌سی": "sisi",
    "مربع": "morabba?", "مکعب": "moka??ab", "ساعت": "sA?at", "دقیقه": "daqiqe", "ثانیه": "sAniye",
    "میلی‌ثانیه": "milisAniye", "وات": "vAt", "کیلووات": "kiluvAt", "مگاوات": "megAvAt", "ولت": "volt",
    "آمپر": "?Amper", "میلی‌آمپر": "mili?Amper", "هرتز": "hertz", "کیلوهرتز": "kiluhertz",
    "مگاهرتز": "megAhertz", "گیگاهرتز": "gigAhertz", "بایت": "bAyt", "کیلوبایت": "kilubAyt",
    "مگابایت": "megAbAyt", "گیگابایت": "gigAbAyt", "ترابایت": "terAbAyt", "مگابیت": "megAbit",
    "گیگابیت": "gigAbit", "درجه": "daraje", "سانتی‌گراد": "sAntigerAd", "فارنهایت": "fArenhAyt",
    "پیکسل": "piksel", "اینچ": "?inC", "فوت": "fut", "تن": "ton", "کالری": "kAlori", "کیلوکالری": "kilukAlori",
    "عیار": "?ayAr", "جی": "ji", "سال": "sAl", "ماه": "mAh", "صبح": "sobh", "ظهر": "zohr", "عصر": "?asr",
    "شب": "Sab", "بعدازظهر": "ba?dazzohr", "ایران": "?irAn", "معلولین": "ma?lulin", "تشریفات": "taSrifAt",
    "هجری": "hejri", "خورشیدی": "xorSidi", "شمسی": "Samsi", "قمری": "qamari", "میلادی": "milAdi", "قبل": "qabl", "بعد": "ba?d",
    "میلاد": "milAd", "صلی": "sallA", "الله": "?allAh", "علیه": "?alayh", "و": "va", "آله": "?Aleh", "سلم": "sallam",
    "علیه‌السلام": "?alayhessalAm", "سلام‌الله": "salAmollAh", "علیها": "?alayhA", "علیهم‌السلام": "?alayhemossalAm",
    "رحمت‌الله": "rahmatollAh", "رضی‌الله": "raziyallAh", "عنه": "?anh", "عجل‌الله": "?ajjalallAh",
    "تعالی": "ta?AlA", "فرجه": "farajah", "جمهوری": "jomhuri", "اسلامی": "?eslAmi", "رجوع": "roju?",
    "قاشق": "qASoq", "غذاخوری": "qazAxori", "چای‌خوری": "CAyxori",
    "کنید": "konid", "صفحه": "safhe", "پلاک": "pelAk", "کوچه": "kuCe", "طبقه": "tabaqe", "خیابان": "xiyAbAn", "جلد": "jeld",
    "میدان": "meydAn", "واحد": "vAhed", "صندوق": "sanduq", "پستی": "posti", "کد": "kod", "صفحات": "safahAt",
}

JALALI = {
    "فروردین": "farvardin", "اردیبهشت": "?ordibeheSt", "خرداد": "xordAd", "تیر": "tir", "مرداد": "mordAd",
    "شهریور": "Sahrivar", "مهر": "mehr", "آبان": "?AbAn", "آذر": "?Azar", "دی": "dey", "بهمن": "bahman", "اسفند": "?esfand",
}
GREGORIAN = {
    "ژانویه": "Zanviye", "فوریه": "fevriye", "مارس": "mArs", "آوریل": "?Avril", "مه": "me", "ژوئن": "Zu?an",
    "ژوئیه": "Zu?iye", "اوت": "?ut", "سپتامبر": "septAmbr", "اکتبر": "?oktobr", "نوامبر": "novAmbr", "دسامبر": "desAmbr",
}
_LUNAR = {"محرم": "moharram", "صفر": "safar", "رجب": "rajab", "شعبان": "Sa?bAn", "رمضان": "ramezAn", "شوال": "SavvAl"}
MONTHS = JALALI | GREGORIAN | _LUNAR | {
    "امرداد": "?amordAd", "می": "mey", "ژولای": "ZulAy", "جولای": "julAy", "جون": "jun", "آگوست": "?Agust",
    "ژوییه": "Zu?iye", "آپریل": "?April",
}
JALALI_NAMES, GREGORIAN_NAMES = list(JALALI), list(GREGORIAN)
MONTHS_WITH_OTHER_SENSE = {"تیر", "مهر", "صفر", "می", "مه", "جون"}
AFTER_YEAR = {"م": "میلادی", "ش": "شمسی", "ق": "قمری"}

LETTER_NAMES = dict(zip("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنهی", (
    "?alef be pe te se jim Ce he xe dAl zAl re ze Ze sin Sin sAd zAd tA zA ?eyn qeyn fe qAf kAf gAf lAm mim nun he ye"
).split(), strict=True))


def say(phrase: str, pos: str = "NOUN", last: Ezafe | None = Ezafe.NONE) -> list[Said]:
    """Words of VOCABULARY; «ِ» after a word links it to the next («مترِ مربع»)."""
    out = []
    for w in phrase.split():
        plain = w.rstrip("ِ")
        phones = VOCABULARY.get(plain) or MONTHS.get(plain) or numbers.PHONES[plain]
        out.append(Said(plain, phones, pos, Ezafe(ezafe_form(phones)) if plain != w else Ezafe.NONE))
    if last is not Ezafe.NONE:
        out[-1].ezafe = last
    return out


def linked(words: list[Said]) -> list[Said]:
    """The same words with an ezafe on the last («دوازدهِ مرداد»)."""
    words[-1].ezafe = Ezafe(ezafe_form(words[-1].phones))
    return words


def pause(words: list[Said]) -> list[Said]:
    words[-1].brk = Break.MINOR
    return words


def placed(words: list[Said], a: int, b: int) -> list[Said]:
    for w in words:
        w.at = (a, b)
    return words
