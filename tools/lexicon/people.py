"""people.tsv: persons with names of other languages, for `pve.lexicon.people` and `pve.passes.names`.

    python tools/lexicon/people.py --dumps DIR --work DIR [--data src/pve/data]

DIR of --dumps holds fawiki-latest-{page,langlinks,redirect}.sql.gz (dumps.wikimedia.org, CC BY-SA 4.0). A title whose words stand one
to one beside the words of its English (French, German ...) title is a first name and a family name when many titles share the first
and the second word: «جف بزوس» = Jeff Bezos. How foreign a first name is follows from the company it keeps: beginning with a few
seeds, first names and family names judge each other in turn. What the counts cannot know was written by hand (by an AI model, no
native speaker has checked it): the sounds of names that the lexicon reads as something else, and which names are words as well.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools" / "lexicon")]
from train_letters import ID, bare, beside, dump, latin_words

from pve.lexicon import Lexicon
from pve.lexicon.pool import loose
from pve.lexicon.spelling import fold

# First names whose sound was written by hand, for the word as a first name
GIVEN = ["جف:jef", "هنری:henri", "جو:jo", "تام:tAm", "کوین:kevin", "بن:ben", "فرد:fred", "دن:dan", "دنی:dani", "کن:ken", "سم:sam", "تری:teri", "روی:roy", "اما:?emA", "اوله:?ole", "اولی:?uli", "کلی:keli", "کلر:keler", "لری:lari", "گرگ:gereg", "امی:?emi", "کنت:kenet", "درک:derek", "ویل:vil", "راس:rAs", "برد:berad", "وین:veyn", "بلا:belA", "پر:per", "کنی:keni", "لن:len", "الک:?alek", "هدر:heder", "مل:mel", "بت:bet", "رگ:reg", "شری:Seri", "سندی:sandi", "اتل:?etel", "لو:lu", "کرت:kert", "لیلی:lili", "تای:tAy", "جم:jem", "هرب:herb", "کرک:kerk", "انه:?ane", "الی:?eli", "بنی:beni", "برند:bernd", "جی:jey", "پیر:piyer", "مگ:meg", "کول:kol", "ایوان:?ivAn", "جرمی:jeremi", "پرسی:persi", "کوری:kori", "دبی:debi", "اولین:?evelin", "درو:deru", "ادوار:?edvAr", "اووه:?uve", "کنجی:kenji", "مولی:moli", "دان:dAn", "جان:jAn", "مارک:mArk", "بیل:bil", "پل:pol", "راب:rAb", "ران:rAn", "تد:ted", "تیم:tim", "دین:din", "پت:pat", "مت:mat", "رز:roz", "شان:SAn", "کیفر:kifer", "هتر:heter", "هیتر:hiter", "ترسا:teresA", "ارن:?eren", "ریا:riyA", "کین:kin", "دوگ:dAg", "نت:nat", "نل:nel", "پرل:perl", "جود:jud", "درن:daren", "نرمن:norman", "تمی:tami", "ونس:vans", "هنی:heni", "بونی:boni", "کیم:kim", "جک:jak", "سام:sAm", "جین:jeyn", "آن:?An", "مری:meri", "سوزان:suzAn", "ایان:?iyAn", "تونی:toni", "گرت:geret", "بری:beri", "گری:geri", "پاول:pAvel", "ارل:?erl", "پیت:pit", "بابی:bAbi", "استن:?estan", "کارل:kArl", "ژان:ZAn", "هانس:hAns", "یان:yAn", "فیل:fil", "نیل:nil", "ری:rey", "ریک:rik", "نیک:nik", "داگ:dAg", "دیک:dik", "هال:hAl", "جیل:jil", "کیت:keyt", "کای:kAy", "رید:rid", "روت:rut", "ریس:ris", "باب:bAb", "لین:lin", "لی:li", "جون:jun", "جیم:jim", "چاک:CAk", "وس:ves", "پم:pam", "رای:rAy", "تس:tes", "جد:jed", "رالف:rAlf", "مکس:maks", "بروک:beruk", "هری:hari", "ایرا:?irA", "کیس:kis", "هانا:hAnA", "دونا:donA", "ادن:?eden", "مید:mid", "لوری:lori", "سرنا:serenA", "کالب:kAleb", "گرث:geret", "کالم:kAlom", "رجی:reji", "آدا:?AdA", "سلی:sali", "ارنی:?erni", "بیلی:bili", "آنتی:?Anti", "براین:berAyan", "خوان:xu?An", "فرانک:ferAnk", "ورنر:verner", "اتو:?oto", "ادل:?adel", "اندرو:?Andru", "سوفی:sofi", "رون:ron", "دون:don", "کری:keri", "دیون:diyon", "شلی:Seli", "بتی:beti", "برت:beret", "فرن:fern", "کامرون:kAmeron", "رونی:roni", "چارلز:CArlz", "کلیر:keler", "پیج:peyj", "مارشا:mArSA"]
# First names of one spelling and two sounds: what the English title says -> the sound that GIVEN does not have
OTHER_SOUND = {"برت": {"bert": "bert", "burt": "bert"}, "جین": {"gene": "jin", "jean": "jin"}, "کیت": {"keith": "kit", "kit": "kit"}}
# The same for family names. *: an ordinary word as well, so only in the names of known persons
FAMILY = ["هنری:henri", "پرز:perez", "بنت:benet", "کروز:keruz", "کلر:keler", "بکر:beker", "برنز:bernz", "برک:berk", "پین:peyn", "دی:dey*", "لو:lo", "تری:teri*", "کر:ker", "پرس:peres*", "هوپ:hop", "کروگر:keruger", "بور:bor", "فرای:ferAy", "پو:po", "فیلد:fild", "کرک:kerk", "سرا:serA*", "انگل:?engel", "کنی:keni", "بردی:beradi", "بریدی:bereydi", "کرن:kern", "بوی:boy*", "ون:van*", "کولر:koler*", "کولی:kuli", "بودن:boden*", "گرگ:gereg*", "بندر:bender*", "لوند:lund", "روسا:rosA*", "فروم:ferom", "کل:kol*", "هویت:hevit*", "پلت:pelat*", "جوی:joy*", "پتی:peti", "گلوک:geluk", "مسا:mesA", "کلونی:keluni", "بومن:boman", "پک:pek", "روزن:rozen", "ویا:viyA*", "لوو:lov", "هوس:hus*", "بران:berAn", "نری:neri", "ردی:redi", "جگر:jager*", "جووی:jovi", "پیتون:peyton", "دوران:durAn*", "بروم:berum", "کوته:kote", "روا:ruA*", "گلر:geler*", "اشر:?aSer", "برن:bern*", "راس:rAs", "بست:best*", "پرت:perat*", "کش:kaS*", "وارد:vArd*", "کلی:keli*", "بری:beri*", "پری:peri*", "کندی:kenedi", "برد:berd*", "می:mey*", "کوین:ku?in*", "برگ:berg*", "هس:hes", "اروینگ:?erving", "کوری:kuri", "پیر:piyer*", "الی:?eli*", "اور:?or*", "رو:ro*", "سنا:senA*", "لاک:lAk", "پیج:peyj", "کوک:kuk", "پیت:pit", "بافت:bAfet*", "مان:mAn", "گیر:gir*", "لنگ:lang*", "دپ:dep", "باخ:bAx", "وب:veb", "شاو:SAv", "جابز:jAbz", "ماسک:mAsk", "مسی:mesi", "لاو:lAv", "مکی:maki", "گود:gud", "بک:bek*", "مک:mak*", "رمزی:ramzi", "استر:?ester*", "رابی:rAbi", "کی:key*", "بین:bin*", "بی:bey*", "کامرون:kAmeron", "اندرو:?Andru", "ایزاک:?AyzAk", "بلوم:belum", "بیلی:beyli", "دیلی:deyli", "کین:keyn*", "دون:don*", "کانن:kAnon", "گریس:gereys*", "ادل:?adel*", "هدلی:hedli", "اورتون:?orton", "مدیسون:madison", "کینی:keyni", "خوان:xu?An*", "ایوان:?ivAn*", "کیت:keyt*", "براین:berAyan*", "جرمی:jeremi*", "رونی:runi", "کنت:kent*", "بول:bul*", "پلات:pelAt*", "دیون:diyon*", "ورنر:verner*", "ریگان:reygAn", "تاچر:tACer", "اینشتین:?eynSteyn"]
# First names that are ordinary words as well: a listed family name has to follow
ALSO_WORD = ["جان", "مارک", "پل", "بیل", "بن", "سم", "رز", "جک", "راب", "ران", "فیل", "شان", "سندی", "جو", "تام", "هنری", "لری", "ویل", "ری", "دن", "وین", "شری", "کول", "کرت", "کیت", "پیت", "باب", "سام", "دیک", "جیم", "پم", "سلی", "چاک", "جی", "نیل", "نیک", "جین", "ایوان", "سوزان", "کوین", "لی", "مری", "یان", "کای", "دوگ", "کالم", "کالب", "کیس", "هانا", "لوری", "هری", "کرک", "پرسی", "هنی", "نل", "دبی", "امی", "اتل", "مولی", "درن", "مگ", "لیلی", "کلر", "شارل", "مارشال", "آرت", "رابی", "گریم", "مارکو", "مایک", "دون", "پیج", "جرمی", "کری", "شلی", "رون", "سوفی", "بتی", "اتو"]
# Words that are first names only in the names of known persons
ONLY_KNOWN = ["تیم", "اما", "روی", "کن", "اولین", "پر", "الی", "برد", "دنی", "بنی", "اوله", "اولی", "کلی", "هدر", "دین", "درک", "جد", "تری", "کوری", "ادوار", "راس", "رای", "جون", "لو", "کنت", "مل", "بت", "نت", "گرگ", "بلا", "تای", "جم", "پیر", "مید", "هال", "آن", "دان", "بری", "رگ", "فرد", "مدی", "سرنا", "ارن", "کین", "سالی", "درو", "کنی", "کری", "شین", "روت", "استون", "ارا", "بلن", "انه", "یانی", "کوهی", "فران", "سکو", "مته", "ریا"]
# First names although a word list has them as something else
NAMES_THOUGH_LISTED = ["مایک", "جاناتان", "مارکو", "دانیل", "گابریل", "رافائل", "متیو", "ایگور", "باربارا", "مارسل", "دیگو", "فرانتس", "برنارد", "میخائیل", "اولگا", "فرانسوا", "ژانگ", "جسیکا", "داوید", "اتو", "هارولد", "ژوزف", "مارگارت", "ادموند", "جوئل", "ورنر", "کارول", "مونیکا", "جاستین", "کارولین", "پی\u200cیر", "لارس", "وینسنت", "لودویگ", "نانسی", "کری", "دانیله", "کنستانتین", "هکتور", "لارنس", "ناتاشا", "کارمن", "اماندا", "الین", "دون", "جاشوا", "تایلر", "لسلی", "کریستی", "انجلا", "یانا", "دامیان", "هانری", "لوییس", "رندی", "لیونل", "ترنس", "تامس", "نلسون", "شوتا", "اومبرتو", "تیمو", "هاینز", "آنتی", "آرسن", "هوارد", "مارتن", "لویس", "اسپنسر", "نانا", "دایکی", "ایلین", "استیسی", "هیلاری", "ماساتو", "توبی", "لیف", "هوراس", "ویویان", "بوگدان", "مورین", "آرتم", "آنته", "هایک", "شانون", "برندان", "آمادو", "نونو", "جاکوب", "روبین", "جوردن", "کلوین", "دومینگو", "اتیلا", "گریم", "ورنون", "آندرش", "گاوین", "دژان", "براین", "پیج", "آیدان", "مارشا", "یاک", "هانو", "جونیا", "شوکو", "مارسلینو", "خیمی", "کارولی", "تروور", "فرانک", "خوان", "مارشال", "آرت", "رابی"]
# Words that stand first in titles and are no first names
NO_FIRST = ["ابو", "نورث", "بیگ", "بلک", "بانک", "لاس", "سری", "ابا", "مهر", "نوه", "شیه", "کارت", "پدر", "امان", "لوت", "گاد", "دکتر", "نام", "مالی", "پری", "چین", "پارک", "یوان", "کور", "سوره", "آوا", "خون", "دانگ", "اندر", "آرام", "آرا", "آری", "نوا", "لیز", "گرد", "الف", "کانی", "جنی", "ادا", "کرگ", "پول", "بنت", "بینگ", "ملی", "تنگ", "واد", "پکا"]
# Words of the language, and Persian names, that are no family name behind just any first name
NO_FAMILY = ["کنی", "جوری", "سیاه", "هنری", "پولی", "سالی", "بردی", "جنی", "مان", "گرا", "پلا", "گوری", "نویس", "مینی", "پتی", "باوری", "بدلی", "میانی", "سعودی", "کولی", "گولی", "برنز", "بارونی", "کوته", "پالی", "تابی", "فیلی", "کافین", "هندل", "کاپری", "فلکس", "پوت", "شیل", "برنچ", "دران", "گالان", "لاک", "رینگ", "ورلد", "متال", "روم", "پینا", "انگل", "کر", "نری", "لان", "مسا", "هاسه", "دکو", "بکر", "فرای", "پنا", "پک", "کرک", "شین", "لو", "آخرو", "بویی", "دومون", "روزن", "گانگ", "بیرو", "ایرو", "سید", "توران", "هومن", "موسی", "مینا", "هدی", "پویا", "پاپ", "هندی", "آفریقایی", "افریقایی", "باینایی", "بویایی", "مشن", "بابل", "سیلک", "امریکا", "میامی", "المان", "خمری", "هوم", "پینتر"]
# Places and brands: «شهر پاریس» and the like are no persons
PLACES = ["لندن", "پاریس", "برلین", "بروکلین", "واشینگتن", "واشنگتن", "نیویورک", "میلان", "سیتی", "یونایتد", "فورد", "نایک", "آدیداس", "سونی", "هوندا", "تویوتا", "یاماها", "سوزوکی", "کاواساکی", "پورشه", "فراری", "بنز", "بوش", "زیمنس", "فیلیپس", "دیزنی", "گوچی", "پرادا", "شانل", "دیور", "ورساچه", "آرمانی", "مرسدس", "رنو", "پژو", "هیوندای", "سامسونگ", "اپل", "گوگل", "ایران", "آلمان", "ایتالیا", "مادرید", "والنسیا", "ریور", "کریک", "پارک", "اسپرینگز", "ویلیج", "استیشن", "ایرلاینز", "ایرویز", "کورپوریشن", "رکوردز", "انترتینمنت", "سیکسون", "آرسنال", "چلسی", "لیورپول", "منچستر", "استرالیا", "کالیفرنیا", "تاون", "فالز", "اتومبیل", "لاج", "فوتبال", "جانکشن", "سنتر", "هلدینگ", "مترو"]
# Small words: a pair with one of them has to be a well-known person
SMALL = ["را", "هم", "ها", "های", "این", "ان", "اون", "ولی", "می", "بین", "من", "تو", "چه", "یه", "ای", "اگر", "سه", "دو", "سی", "رو", "شو", "بر", "او", "داد", "دور", "کل", "مدل", "بستر", "پیر", "لرد", "اهم", "امت", "کن", "الی", "بی", "وی", "کی", "گو", "برو", "پس", "نام", "یون", "آن", "مون", "اما", "پلی", "چون", "بانگ"]
# First names that Persians carry too: only known persons
SHARED = ["سارا", "سلما", "لیلا", "سامی", "ماسیمو", "جووانی", "کارلو", "لوئیجی", "پیترو", "الیاس", "اسحاق", "آرمین", "هانی", "عمر", "عثمان", "جمال", "سونیتا", "کیران", "یاسمین", "مینا", "دانیال", "هدی", "سعاد"]
SEEDS = {"john", "david", "michael", "peter", "robert", "mark", "marc", "william", "paul", "thomas", "richard", "frank", "george", "james", "charles", "maria", "anna", "carlos", "jose", "hans", "karl", "ivan", "sergey", "yuri", "pierre", "jean", "marco", "andrea", "antonio", "lee", "kim", "elena", "olga", "lars", "erik", "eric", "tom", "bill", "jim", "mary", "susan", "jennifer", "emma"}
IRANIAN = re.compile(".*(زاده|پور|نژاد|نیا|وند|منش|لو|چی|آبادی|الله|الدین|دوست|فر|راد)$")
JOB = re.compile("born|foot|actor|actress|cyclist|tennis|swim|basket|politic|rower|wrestl|singer|music|writer|gymnast|athlet|compos|box|"
                 "physic|soccer|shooter|filmmak|sailor|cinemato|lifter|novel|poet|paint|driver|author|scientist|بازیکن|بازيکن|بازیگر|بازيگر|"
                 "هنرپی|ورزشکار|خواننده|شناگر|نویسنده|کارگردان|سیاست")
LANGUAGES = ("en", "fr", "de", "it", "es")
FOREIGN, SOME = 0.58, 0.4                # share of foreign family names behind a first name: surely / perhaps foreign
HEAD = """# Persons with names of other languages. Whose names they are and which words are family names: from the page titles of Persian
# Wikipedia and their English titles, by its contributors, CC BY-SA 4.0; changed: single words, sorted and counted.
# The sounds were written for this project by an AI model. Made by tools/lexicon/people.py, read by pve.lexicon.people.
#   first name <TAB> kind <TAB> phones <TAB> family names of known persons, word or word:phones; with first+second
#     both sounds are given, for this person the first name has another sound («کیت» is Kate and Keith)
#     kind: empty = a name, before any word that can be one; s = also an ordinary word, only before a family name of the
#     last line or of its own list; p = only before its own list. Phones only where the lexicon says something else.
#   * <TAB> family names of many persons, word or word:phones
"""


def aligned(dumps: Path, out: Path) -> None:
    """The titles whose words stand one to one beside Latin ones: words, Latin words, page, what stands in parentheses, a redirect?"""
    text = r"'((?:[^'\\]|\\.)*)'"
    other: dict[str, dict[str, str]] = {}
    for page, lang, title in dump(dumps / "fawiki-latest-langlinks.sql.gz", rf"\((\d+),'({'|'.join(LANGUAGES)})',{text}\)"):
        other.setdefault(page, {})[lang] = title
    titles, turned = {}, {}
    for page, space, title, away in dump(dumps / "fawiki-latest-page.sql.gz", rf"\((\d+),(\d+),{text},(\d)"):
        if space == "0" and away == "1":
            turned[page] = title
        elif space == "0" and page in other:
            titles[title] = page

    @cache
    def fits(word: str, latin: str) -> bool:
        return len(bare(word)) > 1 and 0.4 <= len(latin) / len(bare(word)) <= 3 and beside(word, latin)[0] < 0.3

    with out.open("w", encoding="utf-8") as f:
        def look(title: str, page: str, red: int) -> None:
            names = other[page]
            fa = [fold(w) for w in re.sub(r"\(.*?\)|،.*", "", title).split()]
            if not 2 <= len(fa) <= 4 or any(c not in ID for w in fa for c in w):
                return
            for lang in LANGUAGES:
                if lang not in names or "(" in names[lang] and lang != "en":
                    continue
                latin = latin_words(names[lang])
                if len(latin) == len(fa) and all(map(fits, fa, latin)):
                    f.write(json.dumps([fa, latin, page, re.findall(r"\((.*?)\)", title + " " + names.get("en", "")), red], ensure_ascii=False) + "\n")
                    return
        for title, page in titles.items():
            look(title, page, 0)
        for page, _, title in dump(dumps / "fawiki-latest-redirect.sql.gz", rf"\((\d+),(0),{text}"):
            if page in turned and title in titles:
                look(turned[page], titles[title], 1)


def first_names(people: list, data: Path) -> dict[str, tuple[int, float, float]]:
    """First name -> how many family names it has, how foreign they are, and the share of titles that name a profession."""
    known: dict[str, set[str]] = defaultdict(set)
    for line in (data / "grammar.tsv").read_text("utf-8").splitlines():
        kind, _, words = line.partition("\t")
        if kind in ("given", "given_other", "family"):
            known["family" if kind == "family" else "given"] |= {w.replace("آ", "ا") for w in words.split("\t")[0].split()}
    behind: dict[str, set[str]] = defaultdict(set)
    before: dict[str, set[str]] = defaultdict(set)
    latin: dict[str, Counter[str]] = defaultdict(Counter)
    job: Counter[str] = Counter()
    for fa, x, _, notes, _ in people:
        a, b = fa[0], fa[-1]
        if len(fa) > 3 or b in behind[a]:
            continue
        behind[a].add(b)
        before[b].add(a)
        latin[a][x[0]] += 1
        job[a] += any(JOB.search(n) for n in notes)
    iranian = {a for a in behind if a.replace("آ", "ا") in known["given"]}
    seeds = {a for a, c in latin.items() if sum(c[x] for x in SEEDS) > 0.5 * sum(c.values())}
    start = {a: 0.0 if a in iranian else 1.0 if a in seeds else 0.5 for a in behind}
    seen = set().union(*(behind[a] for a in seeds | iranian))
    foreign, family = dict(start), {}
    for _ in range(6):
        for b, group in before.items():
            prior, n = (0.0, 3.0) if b.replace("آ", "ا") in known["family"] or IRANIAN.match(b) else (0.1, 0.2) if b.endswith("ی") and len(b) > 4 else (0.7, 1.0)
            family[b] = (sum(foreign[a] for a in group) + prior * n) / (len(group) + n)
        for a, group in behind.items():
            mean = sum(family[b] for b in group) / len(group)
            foreign[a] = mean if start[a] == 0.5 else 0.5 * start[a] + 0.5 * mean
    out = {}
    for a, group in behind.items():
        n = len(group)
        if n >= 5 and (job[a] / n >= 0.008 or n < 60 and sum(b in seen for b in group) / n >= 0.35):
            out[a] = (n, round(sum(family[b] for b in group) / n, 2), job[a] / n)
    return out


def table(people: list, links: Counter[str], data: Path) -> str:
    lex = Lexicon(data, shards=["own", "wiktionary", "cc0", "geonames", "titles"])
    given = first_names(people, data)
    by_hand = dict(x.split(":") for x in GIVEN)
    sounds = dict(x.rstrip("*").split(":") for x in FAMILY)
    only_known = {x.split(":")[0] for x in FAMILY if x.endswith("*")}
    for w in ("الی", "مکس"):                                         # too few family names of their own
        given[w] = (100, 0.66, 0.1)

    def ordinary(word: str) -> bool:
        """Has a word list the word as something else than a name?"""
        known = lex._known(word)
        listed = [r for r in known.readings if r.pos != "PROPN" and (
            r.feats.get("AltPOS") != "PROPN" or {"lex:own", "lex:curated", "lex:wiktionary"} & set(r.sources))]
        return "W-GUESS" not in known.flags and sum(math.exp(r.scores["lex"]) for r in listed) > 0.3

    def needed(word: str, phones: str) -> str:
        """The phones, "" when the lexicon says the word like that by itself."""
        first = lex.readings(word)[0]
        return "" if loose(first.phones) == loose(phones) and first.scores["lex"] > -0.11 else phones

    counts = next(s for s in lex.shards if s.info.name == "cc0")

    def plain(word: str, name_only: bool) -> bool:
        """An ordinary word that stands behind a first name in just any sentence: «جان هم», «مایکل رد شد», «تیم روز»."""
        if word in sounds or not ordinary(word):
            return False
        often = sum(e.weight for e in counts.get(word))
        noun = lex.readings(word)[0].pos in ("NOUN", "ADJ", "PROPN", "")
        return word == "بس" or often > ((300 if noun else 80) if name_only else 20)

    kind: dict[str, str] = {}
    for w, (_, foreign, job) in given.items():
        if w in by_hand or foreign >= FOREIGN and (w in NAMES_THOUGH_LISTED or not ordinary(w) and job >= 0.008 and len(w) > 2):
            kind[w] = "p" if w in ONLY_KNOWN else "s" if w in ALSO_WORD else ""
    for w in NO_FIRST:
        kind.pop(w, None)

    known: Counter[tuple[str, str]] = Counter()                     # person -> language links of the page
    before: dict[str, set[str]] = defaultdict(set)
    popular: Counter[str] = Counter()
    other: dict[tuple[str, str], str] = {}                          # person -> the other sound of the first name
    behind: dict[str, set[str]] = defaultdict(set)
    for fa, latin, page, _, _ in people:
        if fa[0] in given and len(fa) <= 3:
            behind[fa[-1]].add(fa[0])
        if len(fa) == 2 and fa[0] in given:
            a, b = fa
            if links[page] >= known[a, b]:
                known[a, b] = links[page]
                other[a, b] = OTHER_SOUND.get(a, {}).get(latin[0], "")
            if given[a][1] >= FOREIGN:
                before[b].add(a)
                popular[b] = max(popular[b], links[page])

    @cache
    def foreign(b: str) -> float:
        group = [given[a][1] for a in behind[b]]
        return sum(group) / len(group) if group else 0.0

    family = {b: sounds.get(b, "") for b in before
              if len(b) > 2 and b not in PLACES and b not in only_known and not (b.startswith("ال") and foreign(b) < 0.62)
              and (b in sounds or (len(before[b]) >= 5 or popular[b] >= 40) and foreign(b) >= 0.6 and not ordinary(b))}
    family |= {b: p for b, p in sounds.items() if b not in only_known}
    for b in NO_FAMILY:
        family.pop(b, None)
    family = {b: p and needed(b, p) for b, p in family.items()}

    persons: dict[str, dict[str, str]] = defaultdict(dict)
    for (a, b), n in known.items():
        if a in kind:
            least = 8 if kind[a] == "p" or b in only_known else 20 if b not in family and (kind[a] or ordinary(b)) else 10**9
        elif a in SHARED and SOME <= given[a][1] < FOREIGN and foreign(b) >= 0.62:
            least = 20
        else:
            continue
        if other[a, b]:
            least = min(least, 8)
        if n >= (40 if b in SMALL else least) and ((a, b) in FAMOUS or not plain(b, not kind.get(a, "p"))) and (b not in PLACES or (a, b) == ("هنری", "فورد")):
            persons[a][b] = (other[a, b] and other[a, b] + "+") + (sounds.get(b, "") if b not in family else "")
    for pair in (("جان", "داد"), ("کیت", "کت"), ("تیم", "ملی")):         # he died; a chocolate; the national team
        persons[pair[0]].pop(pair[1], None)
    persons["جان"]["بولتون"] = ""

    lines = []
    for a in sorted(kind.keys() | {a for a, found in persons.items() if found}):
        found = " ".join(b + (p and ":" + p) for b, p in sorted(persons[a].items()))
        if found or kind.get(a) != "p":
            lines.append(f"{a}\t{kind.get(a, 'p')}\t{needed(a, by_hand[a]) if a in by_hand else ''}\t{found}".rstrip("\t"))
    lines.append("*\t" + " ".join(b + (p and ":" + p) for b, p in sorted(family.items())))
    print(f"{len(lines) - 1} first names, {len(family)} family names, {sum(map(len, persons.values()))} known persons")
    return HEAD + "\n".join(lines) + "\n"


# persons so well known that an everyday word as the surname does not matter
FAMOUS = {tuple(x.split()) for x in ("وارن بافت", "جورج بست", "جرج بست", "ژان پل", "ران پل", "شان پل", "آرون پل", "شان پن", "تام سایر", "پل رود", "سم نیل", "دنی رز",
                                     "بیل ماهر", "دیوید تنت", "کارن بس", "لنس بس", "آلفرد برم", "برونو باور", "اتو باور", "سیمون وی", "جان درک", "فیونا شو", "بیل هدر", "نلی فورتادو",
                                     "رابرت بارانی", "روبرت بارانی", "جیمز بلانت", "چارلی روز", "ژان روش", "جردن پول", "اریک دیر", "تری نیل", "کول پورتر")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="the titles found are kept here")
    ap.add_argument("--data", type=Path, default=ROOT / "src" / "pve" / "data")
    a = ap.parse_args()
    found = a.work / "people.jsonl"
    if not found.exists():
        aligned(a.dumps, found)
    people = [json.loads(x) for x in found.open(encoding="utf-8")]
    links = Counter(page for page, _ in dump(a.dumps / "fawiki-latest-langlinks.sql.gz", r"\((\d+),'([^']+)'"))
    (a.data / "people.tsv").write_text(table(people, links, a.data), "utf-8")


if __name__ == "__main__":
    main()
