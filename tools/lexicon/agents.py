"""Nouns that form one word with the present stem of a verb: src/pve/data/agents.tsv, read by pve.text.agents.

    python tools/lexicon/agents.py --wiki wiki1.parquet --virgool data_virgol_alltext.jsonl --comments comments.parquet --work DIR

«نان‌فروش», «امکان‌پذیر», «جمع‌بندی»: running text writes such a word with a half-space, joined, or apart. A pair goes into the table
when a good part of its uses are written as one word and the lexicon says it as the noun and the stem. The form with -i has
its own line, for «میز کاری» and «میز کار» are not the same question. HAND holds pairs that are right whatever the counts
say, NOT those that running text shows to be two words, or that are pieces of other words; both were written by an AI model.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pve.lexicon import Lexicon
from pve.lexicon.spelling import ZWNJ, fold
from pve.passes.view import loose
from pve.text.agents import endings

STEMS = dict(x.split(":") for x in ["سوار:savAr", "باز:bAz", "فروش:foruS", "ساز:sAz", "کار:kAr", "دوز:duz", "نویس:nevis", "خوان:xAn", "شناس:SenAs", "پز:paz", "دار:dAr", "بر:bar|bor", "کش:keS|koS", "گیر:gir", "زن:zan", "دان:dAn", "شکن:Sekan", "رسان:resAn", "پرست:parast", "پوش:puS", "گذار:gozAr", "خور:xor", "تراش:tarAS", "یاب:yAb", "بین:bin", "آموز:?Amuz", "پرداز:pardAz", "نشین:neSin", "خواه:xAh", "نواز:navAz", "ران:rAn", "نگار:negAr", "سنج:sanj", "گرا:gerA", "ستیز:setiz", "زدا:zodA", "پذیر:pazir", "انگیز:?angiz", "آور:?Avar", "افکن:?afkan", "آمیز:?Amiz", "طلب:talab", "جو:ju", "گو:gu", "باف:bAf", "کوب:kub", "انداز:?andAz", "بند:band", "گردان:gardAn", "نما:namA", "پرور:parvar", "گستر:gostar", "مند:mand", "روب:rub", "پیما:peymA", "نورد:navard", "فریب:farib", "سوز:suz", "سرا:sarA", "ربا:robA", "پسند:pasand"])
HAND = """
    سوار: موتور دوچرخه اسب موج قایق اسکیت شتر چابک تک
    باز: فوتبال والیبال بسکتبال شطرنج تنیس گلف اسکی حقه قمار شعبده آتش کبوتر کفتر چتر طناب بند عروسک لج هوس عشق پارتی رفیق دختر خانم سفته زبان سیاست گاو هم‌جنس تاس ورق بیلیارد بدمینتون
    فروش: نان کتاب گل میوه سبزی شیرینی بستنی ماهی مرغ گوشت لباس کفش فرش طلا جواهر جوراب بلیت بلیط دست خرده عمده کم گران ارزان مواد خود وطن دوا دارو لبو جگر چای پارچه پرنده روزنامه سیگار عتیقه آب‌میوه آجیل لوازم موبایل بادکنک بادبادک هلیم آهن اسباب‌بازی
    ساز: آهنگ فیلم مجسمه دست زمینه دارو شبیه مستند دردسر سرنوشت مشکل خبر خودرو بدن عروسک خطر کلید دندان جواهر بازی کابینت قفل عینک ساعت چاقو سرگرمی خاطره بستنی پادکست حاشیه تصمیم فرهنگ ماشین اسلحه بمب تاریخ جریان انسان کار انیمیشن اپلیکیشن خانه پل سد فضا عطر چهره زیر رو
    کار: ورزش گناه خدمت جنایت خلاف محافظه پیمان تازه تعمیر خیانت خراب فدا کهنه ریا پرهیز خطا بزه جوش برق گچ کاشی سیمان نقره طمع هوس ستم افت مدد فریب تبه طلب بده بستان کنده خاتم منبت جودو کاراته تکواندو رزمی گندم پنبه گریم آرماتور
    دوز: لباس کفش کیف پرده چادر کلاه پالان لحاف زر گل دست مانتو
    نویس: رمان برنامه فیلمنامه نمایشنامه داستان ترانه وبلاگ مقاله ستون خوش تاریخ طنز کد دعا سفرنامه خاطره روزنامه وقایع تند رو پا زیر پیش دست پاک بازی‌نامه فیلم‌نامه نمایش‌نامه
    خوان: کتاب آواز ترانه کارت درس شاهنامه نقشه نوحه روضه قرآن غزل مرثیه تعزیه فال پیش هم تک روزنامه دعا رجز قصه شعر
    شناس: روان کار سر جامعه زبان زیست ستاره باستان حق زمین ایران گیاه شرق موسیقی هوا عصب انسان جانور مردم دارو وقت اقیانوس زلزله کیهان وظیفه اسلام خاک سم قارچ حشره پرنده خط چهره خدا نمک سکه دیرین آسیب جمعیت آفت رفتار قوم اسطوره نشانه غذا
    پز: آش بخار زود پلو کباب شیرینی آرام آب کله هلیم حلیم فلافل نان کیک خشت آجر غذا دست
    دار: پول خانه بچه مغازه سهام سرمایه خزانه دکان دکه ریشه خنده معنی معنا ادامه حساب کتاب پرچم پرده گله دام مرغ زنبور هتل عیال زن شوهر خار تیغ دنباله جهت زاویه نقش گل دسته چرخ امانت میهمان مهمان نام صندوق طلب مزه آب بو نیش مشکل مسئله مغز تب سابقه اسم وصله خش باغ ملک سرای رستوران
    بر: زمان هزینه نامه بار پیام مسافر میان فرمان باد کار
    کش: زحمت بار خط نقشه سیم لوله آدم حشره نفت یدک پدر مادر برادر مگس موش گردن آب جارو نفس مسافر تریاک نخ رنج ستم عذاب
    گیر: ماهی کشتی وقت تصمیم چشم نفس سخت گوشه دزد نمک غلط ضربه آفتاب زور مچ باج پاچه همه دامن بهانه ایراد مار موش آب نور فال گل معرکه جشن گروگان
    زن: شمشیر طبل چمن شیپور قلم آمپول لاف بوق مشت تار تنبک نی زنگ
    دان: زبان ریاضی فیزیک شیمی حقوق تاریخ موسیقی اقتصاد جغرافی سیاست نکته قدر گل نمک یخ آشغال زباله قلم شمع
    شکن: یخ قند رکورد قانون پیمان کمر دندان فیلتر سنگ تحریم دل سکوت ساختار سنت اعتصاب شیشه بت چوب هنجار باد
    رسان: پیام خدمت آسیب خبر نامه روزی یاری اطلاع زیان سود گاز سوخت خون
    پرست: بت میهن وطن نژاد آتش خدا آفتاب پول شکم خرافه بیگانه یکتا مال ظاهر
    پوش: سیاه سفید زره چادر شیک ژنده کفن خوش سبز زرد قرمز سرخ آبی نقاب کم
    گذار: سرمایه قانون بنیان بیمه سیاست تاثیر تأثیر اثر پایه بمب بدعت سپرده تخم سپاس صحه
    خور: شراب گوشت گیاه میراث مفت مردار رشوه نان مشروب آدم علف کم پر میوه مورچه لاش غصه نزول ربا آب گنده
    تراش: ریش مداد سنگ پیکر بت الماس چوب
    یاب: مسیر جهت فلز رد کم گنج مکان نقطه قیمت دوست عیب
    بین: خوش بد واقع ذره فال کوته باریک نکته خود
    آموز: دانش زبان نو هنر قرآن کار مهارت علم
    پرداز: نظریه خیال داستان رویا رؤیا دروغ نکته قصه ایده واژه
    نشین: اجاره حاشیه آپارتمان شهر چادر کوچ کاخ کوخ هم خوش ته پشت خانه مرز روستا کپر زاغه ویلا گوشه بالا تنها شاه صدر جا
    خواه: جمهوری آزادی مشروطه عدالت زیاده سلطنت خیر تمامیت هوا ترقی تجزیه اصلاح
    نواز: پیانو گیتار نی تنبک سه‌تار سنتور کمانچه ویولن ویولون دف مهمان گوش چشم روح دل تار ترومپت ساکسیفون یتیم غریب
    ران: قایق سخن حکم شهوت اتومبیل کالسکه کشتی
"""
# «پول داری؟», «بار بری», «در فیلم عشق بازی کرد»: with -i these stems are a finite verb or a game, but for these nouns
HAND_YE = """
    دار: سرمایه خزانه گله دام باغ هتل پرچم امانت مهمان میهمان
    باز: حقه شعبده قمار سفته پارتی رفیق هوس آتش طناب بند سیاست
    زن: شمشیر چمن
"""
NOT = """
    *: هم
    باز: فیلم ماشین وسط مرگ حرف نقش شاه بازی آرتا
    بازی: بچه کلمه متن سیاسی خون کتاب
    بافی: هم
    باف: هم
    بر: بنا راه ره رود گلا کول کلوچه پرکار هار نواخت نابرا علف سوسن بالا بیرون برون درون آزاد موج رنج ناو فله گوش
    بری: راه بالا برون هوش ناو نابرا درون رنگ حوصله جمجمه بنا
    بند: پای راه علاقه ترکیب طبقه خالی بیضه زمان هوا نای دسته بخش بازو بار گور گلو کمیا نیا نعل میکو میا فیل عجی شتا ساق زرد رگ دزد دریا خسته خرا حجا بنو بشتا بارا شگفت نشان پوزه سیل زانو نقش میان
    بندی: اصل کار پای
    بین: *
    بینی: نزدیک نیک قابل برگ برجسته دهان خوک تور بینا نم کوچک
    جو: دانه کنار تهران باز بان دانش
    جویی: باز بان
    خواه: سیم کار جنت فراست
    خواهی: مرده باز
    خوان: خوراک رنگین فرا گربه
    خور: فرا دم بچه تک فلش
    خوری: دل گندی
    داری: میدان شرکت جانب دل خونه راز زمین راه جلو تیم همسر زمام کش مدرسه مجموعه مال جان باز بار شیب سایه درجه گاو پای هوا دامنه خور جهان استان کیسه کودک کامیون پدی پاس میان معشوقه مرجع فرمان داغ خری بها بنک بخش بال اسب شهر عزا علم طرف خبر
    دار: گوش چوب پای خونه پدی خری دای خور سرخ سفید سوز سرکش جهان میان باز کهن بار چاو گاو بها بنک ور سر
    دان: *
    دانی: *
    ران: *
    رانی: واپس کامیا کام چنا مدی مامو شما سفی سردا دینا دستیا خود خریدا بیما بها بری برون بردا
    رسان: هم باز آنتی
    رسانی: هم باز تدارکات
    روب: برگ
    زن: رای رأی داور سیاه سایه تیغ تن بال باد هوا لای فرو فرا بری بدو بندا میسو میسا موشک خنده تور نری سینه سنج لاس گردن
    زنی: پس داور دم رگ باز
    ساز: هم زندگی جشن
    سرا: آق
    سنج: چرخ
    سوز: پس
    شناس: روا وکار گیر
    شناسی: گیر روا گاه ساز
    شکن: ناو
    طلب: آشوب
    کار: خود درست میز سالن دور دانش پال زهرا صاف آتش گاوان کام پارا پاد مور مار بنیاد ایس اوتو اتا آسو زمینی جدی تمیز زشت سرد کشت بهداشت مک راست وهم خون آزاد شیرین
    کاری: خود درست باز بهداشت آب سرو کام وهم زنا راست تاب ایشی آتش
    کش: مرا کشا فرو هندو گالی عسل باد گاو کشان خود
    کشی: کشا مرا دست
    کوب: بال دار سخت دانه
    گذار: حالت پل
    گردان: باز بازی جهان
    گردانی: باز بازی جهان
    گو: مک مونتا سیه خور ایندی شکم ایچی
    گیر: زمان پیغام کف شماره جای نم عالم جهان باد قرض باز کمان آدم
    گیری: باز جای
    مند: میان
    نشینی: باز
    نمایی: باز جهان راه کار
    نما: پس دور
    نویس: باز خود
    یاب: دار باز دیر
    یابی: باز
"""
# pieces of three words, «گفت و گو» with a half-space before the «و»
PIECES = frozenset(["گفت‌و", "کسب‌و", "پرس‌و", "ساخت‌و", "به‌روز", "پیش‌بینی", "شب‌زنده", "خیمه‌شب"])
SALE = "فروش"                                    # what follows it is sold: «فروش نان», so «نان فروش» is a baker's shop
OFTEN, SHARE = 4, 0.25                           # written as one word: so many times, and this part of all uses
HEAD = """# Nouns that form one word with the present stem of a verb, also when they are written apart: «نان فروش», «جمع بندی».
# stem, or stem+ی for the form with -i <TAB> nouns. Counted in Persian Wikipedia (CC BY-SA 4.0), blog posts and shop comments (Apache-2.0),
# completed by hand. Made by tools/lexicon/agents.py, read by pve.text.agents.
"""
TOKEN = re.compile(f"[آ-یءأإؤئ]+(?:{ZWNJ}+[آ-یءأإؤئ]+)*|\\S")
PLAIN = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "ـ": "", "\u200f": "", "\u200e": "", "\u200d": ZWNJ, "\xac": ZWNJ}
                      | {chr(c): "" for c in range(0x64B, 0x653)})


def lines(text: str) -> dict[str, list[str]]:
    return {k.strip(): v.split() for k, v in (x.split(":") for x in text.strip().splitlines())}


def texts(wiki: Path, virgool: Path, comments: Path) -> Iterator[str]:
    import pyarrow.parquet as pq
    for path, column in ((wiki, "text"), (comments, "Text")):
        for batch in pq.ParquetFile(path).iter_batches(columns=[column]):
            yield from (x or "" for x in batch.column(0).to_pylist())
    with virgool.open(encoding="utf-8") as f:
        yield from (json.loads(line)["text"] or "" for line in f)


def count(source: Iterator[str]) -> tuple[Counter, Counter]:
    """How often each word is written, and each pair of words whose second is a stem."""
    ends = {s + x for s in STEMS for forms in endings(s) for x in forms}
    words: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    for text in source:
        found = TOKEN.findall(text.translate(PLAIN))
        words.update(w for w in found if w[0] > "\u0600")
        pairs.update((a, b) for a, b in itertools.pairwise(found) if (b in ends or a == SALE) and a[0] > "\u0600")
    return words, pairs


def table(words: Counter, pairs: Counter) -> dict[str, set[str]]:
    lex = Lexicon(shards=["own", "wiktionary", "cc0", "geonames", "titles"])
    stems = sorted(STEMS, key=len, reverse=True)
    seen: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])       # noun, stem -> with a half-space, joined, apart
    forms = [(s, s + x, ye) for s in stems for ye, ends in zip(("", "+ی"), endings(s), strict=True) for x in ends]
    by_end = defaultdict(list)
    for s, form, ye in forms:
        by_end[form[-2:]].append((s, form, ye))
    for w, n in words.items():
        for s, form, ye in by_end.get(w[-2:], ()):
            if w.endswith(form) and len(w) > len(form) + 1:
                noun = w[: -len(form)]
                seen[noun.removesuffix(ZWNJ), s + ye][noun[-1] != ZWNJ] += n
    for (noun, b), n in pairs.items():
        for s, form, ye in by_end.get(b[-2:], ()):
            if b == form:
                seen[noun, s + ye][2] += n

    def said(noun: str, stem: str, mark: str) -> bool:
        """Does the lexicon say the whole as the noun and the stem?"""
        known = lex._known(fold(noun + mark + stem))
        firsts = {loose(r.phones) for r in lex._known(fold(noun)).readings}
        return "W-GUESS" not in known.flags and any(loose(a + b) == loose(known.readings[0].phones) for a in firsts for b in STEMS[stem].split("|"))

    def listed(noun: str) -> bool:
        known = lex._known(fold(noun))
        return "W-GUESS" not in known.flags and any(
            r.pos in ("NOUN", "ADJ", "PROPN", "ADV", "PRON") and not r.feats.get("Clitic") and r.scores["lex"] > -2.5 for r in known.readings)

    out: dict[str, set[str]] = defaultdict(set)
    never = lines(NOT)
    for (noun, key), (half, joined, apart) in seen.items():
        stem, ye = key.removesuffix("+ی"), key.endswith("+ی")
        if not apart and stem != SALE or half + joined < (1 if stem == SALE else OFTEN) or len(noun) < 2 or ZWNJ in noun and noun not in PIECES or not listed(noun) and noun not in PIECES:
            continue
        if noun in never["*"] or {noun, "*"} & set(never.get(stem + "ی" if ye else stem, ())):
            continue
        sold = stem == SALE and pairs[SALE, noun] >= 5 and pairs[SALE, noun] >= 2 * apart
        if joined and (len(noun) < 3 or not said(noun, stem, "")):
            joined = 0
        if (sold or half + joined >= OFTEN) and half + joined >= SHARE * (half + joined + apart) and said(noun, stem, ZWNJ):
            out[key].add(noun)
    by_hand, with_ye = lines(HAND), lines(HAND_YE)
    for stem, nouns in by_hand.items():
        out[stem] |= set(nouns)
        out[stem + "+ی"] |= set(with_ye.get(stem, ())) if stem in with_ye or stem in ("بر", "دان", "خور") else set(nouns)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--wiki", "--virgool", "--comments", "--work"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "src/pve/data/agents.tsv")
    a = ap.parse_args()
    kept = a.work / "agents.pkl"
    if not kept.exists():
        kept.write_bytes(pickle.dumps(count(texts(a.wiki, a.virgool, a.comments))))
    found = table(*pickle.loads(kept.read_bytes()))
    a.out.write_text(HEAD + "".join(f"{key}\t{' '.join(sorted(nouns))}\n" for key, nouns in sorted(found.items()) if nouns), "utf-8")
    print(len(found), "stems,", sum(map(len, found.values())), "pairs")


if __name__ == "__main__":
    main()
