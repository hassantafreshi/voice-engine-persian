"""Latin script in Persian text: brands and technical words from a list, acronyms by their letters, the
rest by a rough rule. The phones are the ones a Persian speaker uses (ji pi ti, vAtsAp), not English.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ..ir import Kind
from ..phonemes import VOWELS
from .numbers import Said

_FILE = Path(__file__).resolve().parent.parent / "data" / "latin.tsv"
LETTER_NAMES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "?ey bi si di ?i ?ef ji ?eC ?Ay jey key ?el ?em ?en ?o pi kiyu ?Ar ?es ti yu vi dabelyu ?iks vAy zed").split(),
    strict=True))

_WORDS = """
whatsapp vAtsAp; google gugel; instagram ?instAgerAm; insta ?instA; telegram telegerAm; email ?imeyl; mail meyl;
gmail jimeyl; yahoo yAhu; youtube yutiyub; facebook feysbuk; twitter tu?iter; linkedin linkedin; tiktok tiktAk;
snapchat ?esnapCat; skype ?eskAyp; zoom zum; discord diskord; reddit redit; pinterest pinterest; spotify ?espAtifAy;
netflix netfeliks; amazon ?AmAzon; ebay ?ibey; paypal peypAl; uber ?uber; airbnb ?erbi?enbi; wikipedia vikipediyA;
apple ?apel; iphone ?Ayfon; ipad ?Aypad; ipod ?Aypod; imac ?Aymak; mac mak; macbook makbuk; macos mak?o?es;
ios ?Ay?o?es; airpods ?erpAdz; siri siri; android ?androyd; windows vindoz; linux linuks; ubuntu ?ubuntu;
microsoft mAykerosAft; office ?Afis; word vord; excel ?eksel; powerpoint pAverpoynt; outlook ?Atluk; teams timz;
samsung sAmsung; galaxy galaksi; huawei huvAvey; xiaomi SiyA?omi; nokia nokiyA; sony soni; lg ?elji; hp ?eCpi;
dell del; lenovo lenovo; asus ?eysus; acer ?eyser; intel ?intel; amd ?ey?emdi; nvidia ?envidiyA; cisco sisko;
oracle ?orAkel; ibm ?Aybi?em; tesla teslA; toyota toyotA; bmw bi?emdabelyu; benz benz; mercedes mersedes;
hyundai hiyundAy; kia kiyA; peugeot peZo; renault reno; ford ford; volvo volvo; nike nAyk; adidas ?Adidas;
openai ?open?ey?Ay; chatgpt Catjipiti; claude kelod; gemini jeminAy; copilot kopAylot; anthropic ?Anteropik; github githAb;
gitlab gitlab; git git; docker dAker; python pAyton; java jAvA; javascript jAvA?eskeript; typescript tAyp?eskeript;
php pi?eCpi; html ?eCti?em?el; css si?es?es; sql ?eskiyu?el; mysql mAy?eskiyu?el; json jeyson; api ?eypi?Ay;
react ri?akt; vue viyu; angular ?angulAr; node nod; django jAngo; wordpress vordperes; telegraph telegerAf;
nasa nAsA; nato nAto; fifa fifA; uefa yufA; unesco yunesko; unicef yunisef; opec ?opek; ielts ?Ayelts; toefl tAfel;
covid kovid; sim sim; pin pin; ram ram; rom rom; captcha kapCA; laser leyzer; radar rAdAr; ok ?okey; okay ?okey;
wifi vAyfAy; wi-fi vAyfAy; bluetooth bulutus; internet ?internet; online ?AnlAyn; offline ?AflAyn; web veb;
website vebsAyt; site sAyt; blog velAg; link link; login lAgin; logout lAg?Awt; signup sAyn?Ap; password pasvord;
user yuzer; username yuzerneym; admin ?admin; server server; client kelAyent; software sAftver; hardware hArdver;
computer kAmpiyuter; laptop laptAp; tablet tablet; mobile mobAyl; phone fon; smart ?esmArt; app ?ap; file fAyl;
folder folder; download dAnlod; upload ?Aplod; update ?Apdeyt; upgrade ?Apgereyd; version verZen; beta betA;
backup bakAp; cloud kelAwd; data deytA; code kod; bug bAg; test test; chat Cat; bot bAt; chatbot CatbAt; robot robAt;
video vide?o; audio ?odiyo; music miyuzik; photo foto; story ?estori; post post; live lAyv; like lAyk; comment kAment;
share Ser; follow fAlo; follower fAlo?er; direct dAyrekt; reels rilz; hashtag haStag; channel CAnel; group gurup;
card kArt; credit keredit; bank bAnk; bitcoin bitkoyn; ethereum ?eteriyum; tether teter; crypto keripto; nft ?en?efti;
dollar dolAr; euro yuro; pro pero; plus pelAs; max maks; mini mini; ultra ?ultrA; lite lAyt; premium peremiyum; vip vi?Aypi;
free feri; new niyu; best best; top tAp; shop SAp; store ?estor; sale seyl; black belak; friday ferAydey; home hom;
game geym; play peley; playstation peley?esteySen; xbox ?iksbAks; netbook netbuk; usb yu?esbi; hdmi ?eCdi?em?Ay;
hello helo; hi hAy; bye bAy; thanks tanks; thank tank; you yu; please peliz; sorry sAri; yes yes; no no; love lAv;
good gud; the de; a ?ey; an ?an; and ?and; or ?or; of ?Av; in ?in; on ?An; at ?at; to tu; is ?iz; it ?it; i ?Ay; my mAy;
for for; with vid; from ferAm; by bAy; this dis; that dat; we vi; he hi; me mi; world vorld; time tAym; one vAn;
support sAport; team tim; startup ?estArtAp; business biznes; marketing mArketing; manager menejer; ceo si?i?o;
design dizAyn; model model; machine mASin; learning lerning; deep dip; open ?open; source sors; key key; error ?eror;
iran ?irAn; tehran tehrAn; zarlio zarlio; digikala dijikAlA; snapp ?esnap; divar divAr; aparat ?ApArAt; bale bale; rubika rubikA;
com kAm; ir ?AyAr; org ?org; net net; www dabelyudabelyudabelyu; http ?eCtitipi; https ?eCtitipi?es; info ?info; co ko; dev dev;
io ?Ay?o; ai ?ey?Ay; it's ?its; i'm ?Aym; off ?Af; don't dont; dr doktor; mr mister; mrs misiz; vs versus; etc ?etsetrA;
c++ sipelAspelAs; c# siSArp; a+ ?eypelAs; mp3 ?empiseri; mp4 ?empifor; 3d seri?di; 2d tudi; 4k forkey; b2b bitubi; b2c bitusi;
at&t ?eytiyandti; r&d ?Aranddi; q&a kiyuyandey; pdf pidi?ef; sms ?es?em?es; gps jipi?es; atm ?eyti?em; tv tivi; pc pisi;
"""
WORDS: dict[str, str] = {e.split()[0]: e.split()[1] for e in _WORDS.replace("\n", " ").split(";") if e.strip()}
if _FILE.exists():                               # more of them, sorted; without the file such a word gets the rough rule
    WORDS = dict(line.split("\t") for line in _FILE.read_text("utf-8").splitlines() if line[0] != "#") | WORDS

# Longest first; the second value is what a Persian reader of English or Finglish says for it.
_GRAPHEMES: tuple[tuple[str, str], ...] = tuple(sorted({
    "tion": "Sen", "sion": "Sen", "ture": "Cer", "ough": "Af", "igh": "Ay", "sch": "S", "tch": "C", "dge": "j",
    "ch": "C", "sh": "S", "zh": "Z", "kh": "x", "gh": "q", "ph": "f", "th": "t", "ck": "k", "qu": "kv", "wh": "v",
    "ee": "i", "ea": "i", "oo": "u", "ou": "u", "ow": "ow", "ai": "ey", "ay": "ey", "ey": "ey", "ei": "ey", "oa": "o",
    "au": "o", "aw": "o", "oi": "oy", "oy": "oy", "ie": "i", "ue": "u", "aa": "A", "x": "ks", "a": "a", "b": "b",
    "c": "k", "d": "d", "e": "e", "f": "f", "g": "g", "h": "h", "i": "i", "j": "j", "k": "k", "l": "l", "m": "m",
    "n": "n", "o": "o", "p": "p", "q": "k", "r": "r", "s": "s", "t": "t", "u": "u", "v": "v", "w": "v", "z": "z",
}.items(), key=lambda kv: -len(kv[0])))

_GREEK = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω", (
    "?AlfA betA gAmA deltA ?epsilon zetA ?etA tetA yotA kApA lAmbdA mu nu ksi ?omikeron pi ro sigmA sigmA tA?o "
    "?upsilon fi ki psi ?omegA").split(), strict=True))
_CYRILLIC = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя", (
    "a b v g d e yo Z z i y k l m n o p r s t u f x ts C S S  i  e yu ya").split(" "), strict=True))

_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_HIATUS = re.compile(f"(?<=[{VOWELS}])(?=[{VOWELS}])")
_FIRST_CLUSTER = re.compile(f"^([^{VOWELS}y?])([^{VOWELS}y?])")


def spell(word: str) -> str:
    """Letter by letter: GPT -> jipiti, USA -> yu?es?ey."""
    out = ""
    for c in word.upper():
        name = LETTER_NAMES.get(c, "")
        out += name[1:] if name.startswith("?") and out and out[-1] not in VOWELS else name
    return out


def rule(word: str) -> str:
    """A rough reading of a word in no list. Good for names and Finglish, approximate for English."""
    w = re.sub(r"([bcdfgjklmnpqrstvz])\1", r"\1", word.lower())
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiou":
        w = w[:-1]  # the silent e
    w = re.sub(r"(?<=[bcdfgkpstz])l$", "el", w)  # example, table
    out, i = "", 0
    while i < len(w):
        for key, phones in _GRAPHEMES:
            if w.startswith(key, i):
                if key == "c" and w[i + 1 : i + 2] in tuple("eiy"):
                    phones = "s"
                out += phones
                i += len(key)
                break
        else:  # y
            if w[i] == "y":
                out += "y" if w[i + 1 : i + 2] in tuple("aeiou") else "i"
            i += 1
    return _syllables(out)


def _syllables(phones: str) -> str:
    """Persian has no initial cluster and no two vowels in a row: st- -> ?est-, tr- -> ter-, ia -> i?a."""
    if phones[:1] == "s" and _FIRST_CLUSTER.match(phones):
        phones = "?e" + phones
    phones = _FIRST_CLUSTER.sub(r"\1e\2", phones)
    if phones[:1] in tuple(VOWELS):
        phones = "?" + phones
    return _HIATUS.sub("?", phones)


def _spelled(word: str) -> bool:
    """Is this read by its letters: no vowel in it, or a short word all in capitals?"""
    return len(word) == 1 or not re.search("[aeiouy]", word.lower()) or (word.isupper() and len(word) <= 5)


@lru_cache(maxsize=4096)
def read(word: str) -> tuple[str, bool]:
    """(phones, is it approximate) of a run of Latin letters. Acronyms and rule readings are approximate."""
    known = WORDS.get(word.lower())
    if known and not (word.isupper() and 1 < len(word) <= 3 and word.lower() in _LITTLE_WORDS):
        return known, False
    if known is None and word.lower().endswith("'s") and len(word) > 2:
        phones, approximate = read(word[:-2])
        return phones + "s", approximate
    letters = "".join(c for c in word if c.isascii() and c.isalpha())
    if not letters:
        return _other_script(word), True
    if _spelled(letters):
        return spell(letters), True
    parts = _CAMEL.findall(letters)
    if len(parts) > 1 and all(len(p) > 1 for p in parts):
        return "".join(read(p)[0] for p in parts), True
    return rule(letters), True


# English function words that are acronyms when typed in capitals: IT, IS, OR ...
_LITTLE_WORDS = {"it", "is", "in", "on", "at", "to", "of", "or", "an", "by", "we", "he", "me", "my", "no", "the", "and", "for", "you", "yes",
                 "as", "us", "so", "who", "if", "be", "up", "can", "act", "add"}


_MAX_GREEK = 4  # letters used as signs; a longer run is a Greek word


def _other_script(word: str) -> str:
    """Greek letters by name, Cyrillic by sound; "" for a script with no reading here."""
    low = word.lower()
    if all(c in _GREEK for c in low):
        return "".join(_GREEK[c] for c in low) if len(low) <= _MAX_GREEK else ""
    if all(c in _CYRILLIC for c in low):
        return _syllables("".join(_CYRILLIC[c] for c in low))
    return ""


def said(word: str) -> Said:
    return Said(word, read(word)[0], "X", None, kind=Kind.LATIN)
