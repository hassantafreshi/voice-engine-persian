"""The symbol table: every reading a written word can have, with a prior and its sources.

Layers, the higher decides over the lower:

    request > doc > user > project > calibrated      `overrides.Overrides`   (hard)
    curated                                          readings and shares written by hand
    shards                                           one per licence, see `store.SHARDS`
    morphology                                       `verbs`, `nouns`, `compounds`
    guess                                            only when nothing else answers

Nothing is discarded on the way: the layers below a decision stay in the list with a low prior or with
`pruned_by`. The prior, `Reading.scores["lex"]`, is the natural logarithm of the share of the reading among
all occurrences of the spelling in ordinary text. Weights are expected occurrences in a corpus of three
million words; a source that only lists a word counts as a few occurrences.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from ..ir import Ezafe, Kind, Reading, Utterance, Word
from . import compounds, nouns
from .guess import Guesser, RuleGuesser
from .letters import LetterGuesser
from .marks import compatible, geminate, split_marks
from .overrides import Override, Overrides
from .pool import (
    FINITE,
    HEADWORDS,
    NAMES,
    PREVERBS,
    Cand,
    Pool,
    is_finite,
    loose,
    strict,
)
from .spelling import ZWNJ, false_plural, fold, respell, respelled
from .store import Entry, open_shards
from .verbs import COLLOQUIAL, LITERARY, Analysis, Verbs

DATA = Path(__file__).resolve().parents[1] / "data"
FLOOR = 1e-6                       # smallest share a reading may have
# What speaks for a reading of a word that nobody lists (natural-log units). Fitted by tools/lexicon/fit_unlisted.py on the
# words of the published shards, each hidden in turn, and with a guesser that has not seen it.
_UNLISTED = {"letters": 0.23, "guessed": 0.54, "guess": 1.07, "morph:noun": 2.13, "morph:verb": 4.73, "morph:split": 3.92,
             "morph:derived": 2.73, "morph:compound": 2.8, "morph:spelling": 2.47, "names": 2.95, "frequency": 0.22, "spoken":
             -0.13, "ezafe": -0.1, "cut:share": 0.44, "cut:rare": -0.2, "cut:short": -2.0, "cut:three": -1.02, "cut:suffix": 0.4,
             "cut:prefix": 0.13, "cut:prefix3": 1.21, "cut:stem": 0.64, "stem:2": 0.67, "stem:3": 0.69, "stem:4": 0.77, "rival":
             0.66, "end:your": 1.77, "end:poss": 0.65, "end:plural": 0.54, "end:ye": 0.5, "end:degree": 0.08}
IT_IS = 0.05                       # share of "it is a …" in a spelling that is a thing with -e as well
_ENDING_KINDS = {"Clitic": "poss", "Number": "plural", "Ye": "ye", "Degree": "degree"}
CERTAIN = 0.9                      # below this share the best reading of such a word is reported as a guess
_PLAIN = ("ها", "های", "هایی", "ی", "شان", "ترین")
UNSURE = 1.0, 2.0                  # weight in own.tsv of a word whose own writers were not sure how it is said (1.5; a sure one has 6)
NOISE = 0.003                      # share below which an unexplained reading is no rival of a listed word
OLD_I = 0.03                       # share of «بندهای» for «بنده‌ای», as it was spelled without the half space
SLIP = 20.0                        # the same after a letter that joins («بیمهای» for «بیمه‌ای»): times what the frequency of the stems says.
#                                    In Wikipedia, where the half space is typed, bime?i is that much more frequent beside bimhA
_APART = "اآدذرزژو"                # letters that never join the next one
_INFINITIVE = {"شه": "شدن", "دهم": "دادن", "بگذره": "گذشتن", "خوای": "خواستن", "خواید": "خواستن", "رو": "رفتن", "آرد": "آوردن"}
KEEP = 14                          # readings returned for one word, at most
LONGEST, PARTS = 40, 5             # a longer "word" is no word: it is read piece by piece
_AGREE = {"own": 5.0, "wiktionary": 5.0, "sokhan": 5.0, "aryanpour": 5.0, "moein": 1.6, "dehkhoda": 1.3, "morph": 2.0, "names": 1.2}
_MODERN = {"curated", "own", "form", "cc0", "wiktionary", "sokhan", "aryanpour"}
_LIVING = _MODERN | {"morph"}
_INVENTED = {"guess", "morph:split", "morph:derived", "morph:compound"}       # no list and no stem with an ending behind it
_GUESSED = {"guess", "morph:split"}                # sources that are no knowledge about the word


@dataclass(slots=True, frozen=True)
class _Known:
    readings: tuple[Reading, ...]
    flags: tuple[str, ...]


class Lexicon:
    """`lookup(word)` returns all readings; `annotate(utterance)` fills them in for a whole text.

    data        directory of the compiled files
    shards      names of the shards to open; None: all that exist and are on by default. The engine works
                with an empty list: the hand-written words, the morphology and the guesser remain.
    overrides   user and project corrections
    guesser     anything with `guess(word, n)`; None: `LetterGuesser`
    """

    def __init__(self, data: Path | str = DATA, shards: Iterable[str] | None = None,
                 overrides: Overrides | None = None, guesser: Guesser | None = None):
        self.data = Path(data)
        opened = open_shards(self.data, None if shards is None else set(shards))
        self.shards = [s for s in opened if s.info.kind != "guess"]
        self.titles = next((s for s in opened if s.info.kind == "guess"), None)        # for the guesser: no list of known words
        self.verbs = Verbs(self.data)
        self.curated: dict[str, str] = {}
        self.closed: set[str] = set()
        self.related: dict[str, tuple[dict[str, str], set[str]]] = {}
        self.glosses: dict[str, list[tuple[str, ...]]] = {}
        for line in (self.data / "curated.tsv").read_text("utf-8").splitlines():
            if line and line[0] != "#":
                word, _, rest = line.partition("\t")
                if word[0] == "~":                               # only a meaning: phones POS gloss | ...
                    self.glosses[word[1:]] = [tuple(item.split(None, 2)) for item in rest.split("|")]
                    continue
                if word[0] == "!":                               # sounds related by hand: main=variant,variant | -wrong,wrong
                    self.related[word[1:]] = _relations(rest)
                    continue
                if word[0] == "=":
                    word = word[1:]
                    self.closed.add(word)
                self.curated[word] = rest
        self.overrides = overrides or Overrides()
        self._guesser = guesser
        self._suffixoids = self._present_stems()
        self._pasts: dict[str, list[Analysis]] = defaultdict(list)                  # «دوخت‌ودوز», «رفت‌وآمد»
        for let, ph, *_ in self.verbs.table:
            self._pasts[let].append(Analysis(ph.split("/")[0], "NOUN", let + "ن", {}, 3.0))
        self._base = lru_cache(maxsize=30_000)(self._base_uncached)
        self._known = lru_cache(maxsize=50_000)(self._known_uncached)
        self._senses = lru_cache(maxsize=2_000)(self._infinitive_senses)

    # ----------------------------------------------------------------------------------- public
    def lookup(self, word: Word) -> list[Reading]:
        """All readings of `word.norm`, best first, as new objects. Typed diacritics prune, they do not reorder."""
        readings, _ = self._read(word, self.overrides)
        return readings

    def readings(self, spelling: str) -> list[Reading]:
        """`lookup` for a bare string, diacritics allowed."""
        letters, marks = split_marks(spelling)
        return self.lookup(Word(spelling, letters, 0, len(spelling), marks=spelling if any(marks) else ""))

    def annotate(self, utterance: Utterance, overrides: Overrides | None = None) -> Utterance:
        """Fill `readings`, the hard ezafe marks and the flags of every Persian word, in place.

        Words that already have readings (numbers, dates) keep them. `overrides` are those of the request.
        """
        active = self.overrides + overrides if overrides else self.overrides
        for sentence in utterance.sentences:
            words = sentence.words
            for before, w in zip([None, *words], words, strict=False):
                if w.kind is not Kind.WORD or w.readings:
                    continue
                w.readings, flags = self._read(w, active)
                _second_half(w, before)
                for f in flags:
                    if f not in w.flags:
                        w.flags.append(f)
                if w.ezafe_hard is None:
                    live = w.live
                    if live and all(r.feats.get("Ezafe") == "ye" for r in live):
                        w.ezafe_hard = Ezafe.YE
            if active:
                self._correct(words, active)
        return utterance

    # ----------------------------------------------------------------------------------- one word
    def _read(self, word: Word, overrides: Overrides) -> tuple[list[Reading], tuple[str, ...]]:
        key = fold(word.norm)
        if not key:
            return [], ()
        touched = any(key != s and key.startswith(s) for s in overrides.stems) if overrides.stems else False
        known = self._known_uncached(key, overrides) if touched else self._known(key)
        out = [replace(r, feats=dict(r.feats), scores=dict(r.scores)) for r in known.readings]
        flags = known.flags
        if word.marks:
            out, flags = self._obey_marks(word.marks, out, flags)
        return out, flags

    def _obey_marks(self, marked: str, out: list[Reading], flags: tuple[str, ...]) -> tuple[list[Reading], tuple[str, ...]]:
        ok = compatible(marked, [r.phones for r in out])
        if not any(ok):
            # no known reading agrees with what was typed: the marks win, the rest is guessed around them
            letters, _ = split_marks(marked)
            found = [(p, s) for p, s in self.guesser.guess(letters, 24)]
            fits = compatible(marked, [p for p, _ in found])
            made = [(p, s) for (p, s), f in zip(found, fits) if f][:3]
            for r in out:
                r.pruned_by = "marks" if made else ""
            total = sum(math.exp(s) for _, s in made)
            out += [Reading(geminate(marked, p), sources=("marks", "guess"), scores={"lex": s - math.log(total)}) for p, s in made]
            flags = tuple(dict.fromkeys((*flags, "W-GUESS")))
        else:
            for r, good in zip(out, ok):
                if not good:
                    r.pruned_by = "marks"
                else:
                    r.phones = geminate(marked, r.phones)
        live = [r for r in out if not r.pruned_by]
        if live and len(live) < len(out):
            flags = (*flags, "I-USER")
        if len({loose(r.phones) for r in live}) == 1:
            for r in live:
                r.hard = True
        return out, flags

    def _correct(self, words: list[Word], active: Overrides) -> None:
        i = 0
        while i < len(words):
            w = words[i]
            o = active.find(words, i) if w.kind is Kind.WORD else None
            if o is None:
                i += 1
                continue
            for k, phones in enumerate(o.readings):
                self._force(words[i + k], phones, o, last=k == len(o.readings) - 1)
            i += len(o.words)

    def _force(self, w: Word, phones: str, o: Override, last: bool) -> None:
        layer = o.scope.split(":")[0]
        if any(r.pruned_by == "marks" and loose(r.phones) == loose(phones) for r in w.readings):
            return                                                  # what was typed in the text is more specific
        same = [r for r in w.readings if loose(r.phones) == loose(phones)]
        if not same:
            same = [Reading(phones, o.pos, w.norm, sources=(), scores={"lex": 0.0})]
            w.readings.insert(0, same[0])
        for r in w.readings:
            if r in same:
                r.phones, r.hard, r.pruned_by = phones, True, ""
                r.sources = (layer, *(s for s in r.sources if s != layer))
                r.pos = o.pos or r.pos
            else:
                r.pruned_by, r.hard = r.pruned_by or "override", False
        w.flags = [f for f in w.flags if f not in ("W-GUESS", "W-CONFLICT")]
        if "I-USER" not in w.flags:
            w.flags.append("I-USER")
        if last and o.ezafe is not None:
            w.ezafe_hard = o.ezafe

    @property
    def guesser(self) -> Guesser:
        if self._guesser is None:
            self._guesser = LetterGuesser.load(self.data / "letters.onnx", RuleGuesser(), self.titles)
        return self._guesser

    # ----------------------------------------------------------------------------------- stems
    def _present_stems(self) -> dict[str, list[Analysis]]:
        """Present stems as second members: کتاب‌خوان، آتش‌نشان، درآمدزا."""
        out: dict[str, list[Analysis]] = defaultdict(list)
        for let, _, plet, pph, flags in self.verbs.table:
            p = pph.split("/")[0]
            if len(plet) < 2 or "l" in flags.split():
                continue
            phones = "?" + p if p[0] in "aeoAiu" else p
            forms = [(plet, phones)]
            if p[-1] in "Au":
                forms.append((plet + "ی", phones + "y"))
            for a, b in forms:
                out[a].append(Analysis(b, "ADJ", let + "ن", {"Suffixoid": "1"}, 3.0))
                out[a + "ی"].append(Analysis(b + ("?i" if b[-1] in "Au" else "i"), "NOUN", let + "ن", {"Suffixoid": "1", "Ye": "i"}, 3.0))
        return dict(out)

    def _verbal_noun(self, key: str) -> list[Analysis]:
        """«پالایش» pAlAyeS, «پراکنش» parAkaneS: present stem + -eS, and no "refine it!"."""
        if len(key) < 4 or not key.endswith("ش") or key[-2] in "او":
            return []
        return [Analysis(a.phones + "eS", "NOUN", key, {"Derived": "ش"}, 3.0, "", "morph:derived", "")
                for a in self._suffixoids.get(key[:-1], ()) if a.phones[-1] not in "Aui"]

    def _base_uncached(self, letters: str) -> tuple[Analysis, ...]:
        """The listed readings of a spelling that can carry noun endings, as analyses."""
        pool = self._listed(letters)
        pool.drop_denied()
        out = list(self.verbs.nominal(letters))
        total = sum(c.weight for c in pool)
        by_hand = sum(c.share for c in pool)
        if by_hand:
            total = max(total, 30.0)
        forms = [a for a in self.verbs.analyse(letters) if is_finite(a.feats)] if pool else []
        finite = {loose(a.phones) for a in forms}
        common = any(a.weight >= 1 for a in forms)
        weak = {"cc0", "form", *NAMES}
        weights = {id(c): c.share / 100 * total if by_hand else c.weight for c in pool}
        weights = pool.judge(weights)
        # «مادرش» is in the corpus but it is no stem: its own analysis carries every further ending
        forms_of = []
        if any(c.groups <= weak for c in pool):
            forms_of = [a.feats for a in nouns.analyse(letters, self._base) if a.weight > 0.002 * total]
        inflected = any(f.keys() & {"Clitic", "Number", "Degree"} for f in forms_of)
        maybe = any("Ye" in f for f in forms_of)                     # «ماهی» is a fish or "a month"
        for c in pool:
            pos = c.best_pos or "NOUN"
            if inflected and c.groups <= weak and not c.share:
                continue
            if not c.pos.keys() - {"VERB"} and (loose(c.best_phones) in finite or common and c.groups <= weak):
                continue                                 # «بخواب» is no noun, so «بخوابید» is no noun with a copula
            if pos in ("AUX", "CCONJ", "SCONJ", "PART", "INTJ") or is_finite(c.feats) or c.feats.keys() & {"Clitic", "Ezafe"}:
                continue
            w = weights[id(c)]
            if w < 0.01 * total:
                continue
            if maybe and c.groups <= weak and not c.share:
                w *= 0.3
            feats = {k: v for k, v in c.feats.items() if pos == "VERB" or k not in ("VerbForm", "Tense")}
            if c.variant_of:
                feats["VariantOf"] = c.variant_of
            out.append(Analysis(c.best_phones, pos, letters, feats, w * (0.5 if pos == "ADP" else 1.0), c.register, sense=c.sense))
        out.sort(key=lambda a: -a.weight)
        seen: dict[str, None] = {}
        best = []
        for a in out:
            if (k := pool.key(a.phones)) not in seen:
                seen[k] = None
                best.append(a if a.sense else replace(a, sense=next((c.sense for c in pool if c.sense and pool.key(c.best_phones) == k), "")))
        return tuple(best[:6])

    def _stems(self, overrides: Overrides | None):
        def find(letters: str) -> tuple[Analysis, ...]:
            if overrides and letters in overrides.stems:
                o = overrides.stems[letters]
                return (Analysis(o.readings[0], o.pos or "PROPN", letters, {}, 1e4, source=o.scope.split(":")[0]),)
            return self._base(letters)
        return find

    # ----------------------------------------------------------------------------------- evidence
    def _listed(self, key: str) -> Pool:
        """What the hand-written file and the shards say about a spelling."""
        pool = Pool()
        hand = self.curated.get(key)
        if hand:
            items = [item.split() for item in hand.split("|")]
            pool.contrast(f[0] for f in items)
            for f in items:
                share = f[2]
                feats = dict(x.split("=") for x in f[4].split(",")) if len(f) > 4 else {}
                c = pool.add(f[0], f[1], 0.0, "curated", "lex:curated", {"l": LITERARY, "c": COLLOQUIAL}.get(share[-1], ""), feats)
                n = float(share.rstrip("lc"))
                if n > c.top and len(f) > 3:                     # mardom is "people", though also "pupil of the eye"
                    c.sense, c.top = f[3].replace("_", " "), n
                c.share += n
                c.lemma = self._infinitive(key, f[0], c.register) if f[1] == "VERB" else key
                c.variant_of = feats.get("VariantOf", c.variant_of)
            if key in self.closed:                               # no new readings; the glosses are welcome
                linked = any(c.variant_of for c in pool)
                for shard in self.shards:
                    for e in shard.get(key) if shard.info.name == "own" else ():
                        known = pool.cands.get((pool.key(e.phones), ""))
                        if known is not None and e.weight:
                            known.sense = known.sense or e.sense
                            if not linked:
                                known.variant_of = e.feats.get("VariantOf", "")
                self._explain(key, pool)
                self._relate(key, pool)
                return pool
        for shard in self.shards:
            entries: list[Entry] = shard.get(key)
            if not entries and not key.startswith(("می" + ZWNJ, "نمی" + ZWNJ)):      # «می‌دانی» is not «میدانی»
                for other in respell(key):
                    entries = shard.get(other)
                    for e in entries:
                        e.phones = respelled(key, e.phones)
                    entries = [e for e in entries if e.phones]
                    if entries:
                        for e in entries:
                            e.weight *= 0.5
                        break
            entries = [e for e in entries if not false_plural(key, e.phones)]
            name = shard.info.name
            pool.contrast(e.phones for e in entries)
            for e in entries:
                if name == "own":
                    if e.weight <= 0:
                        pool.deny(e.phones)
                        continue
                    if "Part" not in e.feats:                    # the whole word was described, so the shares mean something
                        pool.judged += e.weight
                c = pool.add(e.phones, e.pos, e.weight, "form" if "Form" in e.feats else name, f"lex:{name}", e.register,
                             {"Ezafe": "ye"} if e.ezafe else None)
                if name == "own":
                    c.variant_of = e.feats.get("VariantOf", "")
                    c.liaison = "Liaison" in e.feats
                    if "Part" not in e.feats:
                        c.usual += e.weight
                c.sense = c.sense or e.sense
                c.lemma = c.lemma or key
        self._explain(key, pool)
        self._relate(key, pool)
        return pool

    def _relate(self, key: str, pool: Pool) -> None:
        """What a reviewer said about the sounds: another way to say the word, or none at all."""
        if key not in self.related:
            return
        variants, wrong = self.related[key]
        for k, c in list(pool.cands.items()):
            sound = strict(c.best_phones)
            if sound in wrong and len(pool.cands) > 1:
                del pool.cands[k]
            elif sound in variants:
                c.variant_of = variants[sound]
            elif sound in {strict(p) for p in variants.values()}:
                c.variant_of = ""

    def _explain(self, key: str, pool: Pool) -> None:
        """The hand-written meanings come before those of the shards; one for sere is no meaning of serre."""
        for phones, pos, sense in self.glosses.get(key, ()):
            exact = [c for c in pool if strict(c.best_phones) == strict(phones)]
            for c in exact or [c for c in pool if not c.sense and loose(c.best_phones) == loose(phones)]:
                c.sense, c.explained = sense.strip(), True
                c.pos[pos] = c.pos.get(pos, 0.0) + 1e7

    def _known_uncached(self, key: str, overrides: Overrides | None = None) -> _Known:
        pool = self._listed(key)
        if key in self.closed:
            return self._finish(key, pool)
        if len(key) > LONGEST or key.count(ZWNJ) >= PARTS:
            return self._piecewise(key)
        find = self._stems(overrides)
        suffixoids = self._suffixoids

        def second(letters: str) -> list[Analysis]:
            # «نویس» after a noun is nevis, whatever a label says; «بزرگداشت», «سرگذشت»: a past stem
            own = suffixoids.get(letters) or [a for a in self._pasts.get(letters, ()) if len(letters) > 2]
            return [*own, *(a for a in find(letters) if not own or a.pos not in ("VERB", "PROPN"))]

        def tail(letters: str) -> list[Analysis]:
            """Second members of compounds: a listed word, one of its inflected forms, or a present stem."""
            inflected = sorted(nouns.analyse(letters, second), key=lambda a: -a.weight)[:3]
            return sorted([*second(letters), *inflected], key=lambda a: -a.weight)

        def head(letters: str) -> list[Analysis]:
            out = [*self._pasts.get(letters, ()), *find(letters)] or sorted(nouns.analyse(letters, find), key=lambda a: -a.weight)[:2]
            return out or (compounds.by_zwnj(letters, find, tail) if ZWNJ in letters else [])

        pool.take(self.verbs.analyse(key))
        pool.take(self._verbal_noun(key))
        if ZWNJ in key:
            pool.take(compounds.periphrastic(key, lambda s: self._known(s).readings))
        adverbs = compounds.tanvin(key, find)
        said = {a.phones for a in adverbs} if key[-1] == "ن" else set()              # «معمولن» is no "they are usual"
        known = any(c.groups - NAMES for c in pool)                                  # a listed «خاصیت» needs no "خاص + -iyyat"
        inflected = [a for a in nouns.analyse(key, find) if a.phones not in said and not (known and a.feats.get("Derived") == "یت")]
        pool.take(inflected, joined=ZWNJ not in key)
        pool.spoken_is(a for a in inflected if a.feats.get("CliticRole") == "Cop|Def" and a.feats.keys() == {"Clitic", "CliticRole"})
        pool.take(adverbs)
        pool.take(compounds.madda(key, find))
        pool.take(compounds.madda(key, self.verbs.analyse))
        if not known and key[0] == "ا":
            pool.take(compounds.madda(key, lambda s: [a for a in nouns.analyse(s, find) if a.weight > 1]))      # «ادمایی»
        pool.take(compounds.joined_ke(key, lambda s: [*find(s), *nouns.analyse(s, find)]))
        _mislabelled(key, pool)
        for k, c in list(pool.cands.items()):
            put = key.endswith("های") and c.best_phones.endswith("e?i") and "VerbForm" in c.feats and not c.usual      # «نهادهای»: no "you have put"
            if (put or false_plural(key, c.best_phones)) and not all(false_plural(key, x.best_phones) for x in pool):
                del pool.cands[k]
        pool.settle_finite()
        pool.drop_denied()
        self._stem_decides(key, pool)
        living = max((c.weight for c in pool if c.groups & _LIVING), default=0.0)
        weighed = False
        if not any(c.share for c in pool):
            if living < 3:
                pool.take(compounds.tehrani(key, find))
            if living < 0.002 or ZWNJ + "ال" in key:
                pool.take(compounds.arabic_pair(key, find))
            if living < 0.002:
                pool.take(compounds.derived(key, head))
                pool.take(compounds.run_together(key, find))
                if ZWNJ in key and not (key.endswith(tuple(ZWNJ + e for e in _OUR)) and any(c.feats.get("CliticRole") == "Poss" for c in pool)):
                    pool.take(compounds.by_zwnj(key, head, tail))
                if max((c.weight for c in pool), default=0.0) < 0.02 or nouns.bound_stem(key):      # «غیرقانونی‌ها»: an ending on a derived word
                    pool.take(nouns.analyse(key, self._unlisted_stem(key)))
            if all(c.groups <= {"morph", *NAMES} for c in pool) and not any(self._firm(c, key) for c in pool):
                pool.take(compounds.article(key, find))
                pool.take(compounds.by_split(key, find, tail))
                self._weigh(key, pool)
                weighed = True
        if any(not c.pos for c in pool):
            pool.classify([*compounds.derived(key, head), *(compounds.by_zwnj(key, head, tail) if ZWNJ in key else ()),
                           *nouns.analyse(key, self._unlisted_stem(key))], lambda a: compounds.word_class(key, a, find))
        return self._finish(key, pool, weighed)

    def _infinitive(self, key: str, phones: str, register: str) -> str:
        """The verb of a finite form that is written by hand: «برم» beram is of رفتن. The spelling itself where no rule makes the form,
        and where the same letters are forms of two verbs that are spelled alike («کشتی» of koStan and keStan)."""
        forms = self.verbs.analyse(key)
        same = [a for a in forms if loose(a.phones) == loose(phones)]
        if not same:
            return _INFINITIVE.get(key, key)
        lemma = max(same, key=lambda a: (a.register == register, a.weight)).lemma
        return key if lemma in self.verbs.homographs and len({loose(a.phones) for a in forms if a.lemma == lemma}) > 1 else lemma

    def _judged_stem(self, key: str) -> str:
        """The stem of a plural or -i form, when it was judged by hand."""
        stem = next((key[: -len(e)].removesuffix(ZWNJ) for e in _OPEN_ENDINGS if key.endswith(e)), "")
        return stem if len(stem) > 1 and stem in self.curated else ""

    def _stem_decides(self, key: str, pool: Pool) -> None:
        """Where the stem was judged by hand, a label of the corpus on its plural or -i form has no say: «ادعاها» is
        ?edde?AhA, for «ادعا» is ?edde?A."""
        if key[-1] in "متش" and any(c.morph > 0.05 and c.lemma == key[:-1] and c.feats.get("CliticRole", "").startswith("Poss") for c in pool):
            for k, c in list(pool.cands.items()):                 # one label against a known stem: «سایزش» is no "sAyezaS"
                if not c.morph and c.count <= 1 and c.groups == {"cc0"}:
                    del pool.cands[k]
        if key.endswith(_OUR) and key not in self.glosses and key not in self.related:  # didanemAn, barAdaremAn: the ending says what stands before it
            shown = ZWNJ in key[-4:]                                    # the writer cut the ending off
            formed = [c for c in pool if c.morph > (0.0 if shown else 0.05) and key.startswith(c.lemma) and len(c.lemma) > (1 if shown else 2)
                      and c.feats.get("CliticRole", "").startswith("Poss")]
            for c in pool:
                if not c.morph and c.groups <= {"cc0", *NAMES} and not key[:-3].endswith("و") and any(
                        shown or len(key) > 6 or c.best_phones.startswith(f.best_phones[:-4]) for f in formed):
                    c.weight, c.count = min(c.weight, 1e-4 * max(f.morph for f in formed)), 0.0  # «تیرکمان»: three letters are easily cut off
        stem = self._judged_stem(key)
        if not stem or key in self.glosses or not any(c.morph and c.lemma == stem for c in pool):
            return
        weak = {"cc0", *NAMES} if key[-2:] not in ("ها", "ای") else {"own", "form", "cc0", *NAMES}
        for k, c in list(pool.cands.items()):
            if not c.morph and c.groups <= weak:
                del pool.cands[k]

    def _unlisted_stem(self, key: str):
        """The stem that the spelling cuts off by itself, read by whatever means there are: a derived word, a compound, a guess."""
        stem = nouns.bound_stem(key)

        def find(letters: str) -> list[Analysis]:
            if not stem or letters != stem:
                return []
            out = []
            for r in self._known(stem).readings[:4]:
                feats = {k: v for k, v in r.feats.items() if k != "AltPOS"}
                if feats.get("CliticRole") == "Cop|Def" and r.phones.endswith("e"):      # میان + ه: whatever it is, the word is miyAne
                    feats = {}
                if not is_finite(feats) and not feats.keys() & {"Clitic", "Ezafe"}:
                    source = "guess" if set(r.sources) <= _GUESSED else "morph:derived"
                    out.append(Analysis(r.phones, r.pos or "NOUN", stem, feats, math.exp(r.scores["lex"]), r.register, source, r.sense))
            return out
        return find

    def _firm(self, c: Cand, key: str) -> bool:
        """Is there a rule behind the reading, and not only a way to cut the letters?"""
        if ZWNJ in key and c.sources.keys() - {"morph:split", *(f"lex:{n}" for n in NAMES)}:
            return True                                             # the writer showed the border
        if "morph:joined" in c.sources:
            return True
        if len(c.lemma) > 3 and "morph:noun" in c.sources and self._judged_stem(key) == c.lemma:
            return True
        if "guess" in c.sources or c.lemma == key[:-1] + "ا" and key[-1] == "ن":
            return True
        if "morph:verb" not in c.sources:
            return False
        if c.register == COLLOQUIAL:                                # «میافته», «نمیافته», «بیافته»: the prefix and the ending of افتادن
            return len(key) > 5 and c.lemma == "افتادن"
        # a rare verb is still a verb («نمیپوسند»), but four letters are easily cut into one, and most words into "do it to him!".
        # The limits come from the 1,199 words of the own dictionary and of Wiktionary that also cut into a verb form, read without
        # any shard. (An earlier limit was picked after a look at the errors on KaamelDict; that choice was thrown away.)
        personal = is_finite(c.feats) and c.feats.get("Mood") != "Imp" and not c.feats.get("Clitic")
        if len(key) < 5:
            return personal and c.weight >= 0.1
        return c.weight >= (1e-5 if personal and len(key) > 5 else 0.02)

    def _weigh(self, key: str, pool: Pool) -> None:
        """Nobody lists the word. Known pieces, romanised names and guesses compete, and the letters have a say in all of them,
        so that «ورساچه» is no "varasA + Ce" and «میلو» no "his wish"."""
        guesses = self.guesser.guess(key, 5)
        for phones, _ in guesses:
            c = pool.add(phones, "", 0.0, "guess", "guess")
            c.lemma = c.lemma or key                         # a form that the letters suggest as well keeps its stem
        chance = {pool.key(p): s for p, s in reversed(guesses)}
        if len(key) > 4 and key.endswith(("ای", "وی")):              # «جلفای»: an unknown name with its written ezafe
            for r in self._known(key[:-1]).readings[:3]:
                if r.phones[-1] in "Auo" and not is_finite(r.feats) and not r.feats.keys() & {"Clitic", "Case"}:
                    c = pool.add(r.phones, r.pos, 0.0, "guess", "guess", r.register, {"Ezafe": "ye"})
                    c.lemma, c.count = key[:-1], math.exp(r.scores["lex"])
        for c, f in self._signs(key, pool, chance):
            c.weight = math.exp(sum(_UNLISTED[k] * v for k, v in f.items()))

    def _signs(self, key: str, pool: Pool, chance: dict[str, float]) -> list[tuple[Cand, dict[str, float]]]:
        """The evidence for each candidate of an unlisted word, by the names of `_UNLISTED`."""
        judge = getattr(self.guesser, "score", None)
        letters = {id(c): judge(key, c.best_phones) if judge else None for c in pool}
        top = max((s for s in letters.values() if s is not None), default=0.0)
        nominal = max((c.morph for c in pool if "morph:noun" in c.sources), default=0.0)
        out = []
        for c in pool:
            s = letters[id(c)]
            f = {"letters": max(-12.0, (s if s is not None else top - 5.0) - top)}
            p = chance.get(pool.key(c.best_phones))
            if p is not None:
                f |= {"guess": 1.0, "guessed": max(p, -6.0)}
            for x in c.sources:
                if x.startswith("morph:"):
                    f[x] = 1.0
            if c.groups & NAMES:
                f["names"] = 1.0
            if c.feats.get("Ezafe") and not c.morph:
                f = {"ezafe": 1.0, "guessed": max(math.log(c.count or 1e-3), -6.0)}
            f |= {"cut:" + k: v for k, v in c.cut.items()}
            if "morph:noun" in c.sources:
                f["rival"] = max(-5.0, math.log(c.morph / nominal)) if c.morph else -5.0
                f[f"stem:{min(4, max(2, len(c.lemma)))}"] = 1.0
                for k, name in _ENDING_KINDS.items():
                    if k in c.feats:
                        f["end:" + ("your" if c.feats[k] == "2Sing" else name)] = 1.0
                        break
            if c.morph:
                f["frequency"] = max(-12.0, math.log(c.morph))
                if c.register == COLLOQUIAL:
                    f["spoken"] = 1.0
            out.append((c, f))
        return out

    def _piecewise(self, key: str) -> _Known:
        """A string that somebody tied together with ZWNJs, or a run of letters without a space."""
        parts = [p[i : i + LONGEST] for p in key.split(ZWNJ) for i in range(0, len(p), LONGEST)]
        phones = "".join(self._known(p).readings[0].phones for p in parts)
        return _Known((Reading(phones, "", key, sources=("guess",), scores={"lex": 0.0}),), ("W-GUESS",))

    def _finish(self, key: str, pool: Pool, weighed: bool = False) -> _Known:
        """Turn evidence into shares: agreement counts more than volume, old dictionaries never outrank today's use."""
        self._relate(key, pool)
        written = self._attested_first(key, pool)
        formed = max((c.morph for c in pool), default=0.0)
        for c in pool:
            if c is not written and c.groups <= {"cc0", *NAMES} and formed > 0.002 * c.weight:
                c.weight *= 0.05                 # a label of the corpus that the grammar cannot produce: mahasulAt, *mikanam
        for c in pool:
            if c is not written and formed >= 2 and c.groups <= {"cc0", "morph", *NAMES} and c.morph < 1e-3 * formed:
                c.weight = min(c.weight, 3e-3 * formed)      # a frequent stem with its ending: «مادرت» is not *mAderat
        rivals = [c for c in pool if c.morph > 0.02 * formed]
        listed = [c.weight - c.morph for c in rivals]
        if not weighed and written is None and len(rivals) > 1 and max(listed) < max(20.0, 0.9 * sum(listed)):
            for c in pool:                       # mixed labels of a homograph are noise: stem and ending decide
                if not c.share and c.groups <= {"morph", "cc0", *NAMES}:
                    c.weight = c.morph + 0.1 * (c.weight - c.morph)
        _settle_clitics(pool)
        for c in pool:
            if len(c.groups) > 1:
                c.weight *= math.prod(_AGREE.get(g, 1.0) for g in c.groups)
        # any dictionary that has the whole word knows better than the parts: «کمرشکن» is kamarSekan, no "kamr + -a- + Sken"
        attested = max((c.weight for c in pool if c.groups & HEADWORDS), default=0.0)
        if attested:
            for c in pool:
                if c.sources.keys() <= _INVENTED:
                    c.weight = min(c.weight, 0.2 * attested)
        today = [c for c in pool if c.groups & _LIVING and set(c.registers) != {LITERARY} and not (attested and c.sources.keys() <= _INVENTED)]
        if top := max((c.weight for c in today), default=0.0):
            for c in pool:
                if not c.groups & (_LIVING | {"guess"}) or set(c.registers) == {LITERARY}:
                    c.weight = min(c.weight, 0.02 * top)
                    if not c.groups & NAMES:
                        c.registers = {LITERARY: 1.0}
        if by_hand := sum(c.share for c in pool):
            # the hand-written shares leave the rest to the generated forms; anything else is kept as a rarity
            left = max(0.3, 100.0 - by_hand)
            formed = sum(c.weight for c in pool if not c.share and c.morph) or 1.0
            for c in pool:
                c.weight = c.share or (left * c.weight / formed if c.morph else 0.02)
        plurals = [c for c in pool if c.best_phones.endswith("hA")] if key.endswith("های") else []
        if plurals:
            plural = max(plurals, key=lambda c: c.weight)
            for c in pool:                       # bande?i beside bandhA
                if c.best_phones.endswith("e?i") and c.morph and not c.share:
                    apart = key[-4] in _APART and plural.lemma != c.lemma       # «بندهای» is how bandhA is spelled, «بیمهای» is a slip in any case
                    c.weight = plural.weight * (OLD_I if apart else min(SLIP * c.morph / (plural.morph or 1.0), 20.0))
        weights = pool.judge({id(c): c.weight for c in pool})
        for c in pool:
            c.weight = weights[id(c)]
        _twins(key, pool)
        if key in self.related:                  # before the noise is cut, so that no main reading is lost to its variant
            _main_first(pool)
        total = sum(c.weight for c in pool) or 1.0
        ranked = sorted(pool, key=lambda c: -c.weight)
        ranked = _without_noise(key, ranked, total)
        total = sum(c.weight for c in ranked) or 1.0
        ranked = self._persons(key, ranked)
        self._link_variants(ranked, pool)
        _main_first(ranked)
        ranked.sort(key=lambda c: (-c.weight, bool(c.variant_of)))
        flags: tuple[str, ...] = ()
        doubted = UNSURE[0] < pool.judged < UNSURE[1] and ranked[0].groups <= {"own", "guess", *NAMES}
        if set(ranked[0].sources) <= _GUESSED or weighed and ranked[0].weight < CERTAIN * total or doubted:
            flags = ("W-GUESS",)
        out = []
        for i, c in enumerate(ranked[:KEEP]):
            share = max(c.weight / total, FLOOR)
            if twin := _quality(key, c):
                after = ranked[i + 1].weight / c.weight if i + 1 < len(ranked) else 0.0      # another sound does not come first for it
                k = max(0.95, min(0.99, after * 1.01))
                usual = self._reading(key, c, share * k)
                pos, feats, lemma = twin
                out += [usual, replace(usual, pos=pos, feats=feats, lemma=lemma, scores={"lex": math.log(max(share * (1 - k), FLOOR))})]
                continue
            if c.copula is None or is_finite(c.feats) or c.feats.get("CliticRole") == "Cop":
                out.append(self._reading(key, c, share))
                continue
            # an e after a quality is "is" («خوبه»); after a thing it is mostly «the» or the word goes on, and rarely "is" («کتابه»)
            is_ = {"Clitic": "3Sing", "CliticRole": "Cop"}
            if c.feats.get("CliticRole") == "Cop|Def" and c.best_pos not in ("NOUN", "PROPN", ""):
                c.feats = {**c.feats, **is_}
                out.append(self._reading(key, c, share))
                continue
            out.append(self._reading(key, c, share * (1 - IT_IS)))
            a = c.copula
            out.append(Reading(c.best_phones, a.pos, a.lemma, a.sense, is_, ("morph:noun",), {"lex": math.log(max(share * IT_IS, FLOOR))},
                               COLLOQUIAL))
        out.sort(key=lambda r: -r.scores["lex"])
        if self._conflict(ranked):
            flags = (*flags, "W-CONFLICT")
        return _Known(tuple(out), flags)

    @staticmethod
    def _attested_first(key: str, pool: Pool) -> Cand | None:
        """A reading that people wrote down for this very word beats one that only the grammar can think of: «بازو» is bAzu,
        no "bAz + o"; «آمیزش» is ?AmizeS. (Of 1,400 words with a second witness the written one was right five times as often.)
        The grammar is believed against it for a personal verb form, for the command of a frequent verb, for a plain plural or -i seen once, and for a stem with
        its own ending where the two differ in the ending only (ketAbaS, ketAbeS)."""
        best = max((c for c in pool if c.count >= 0.5 and not is_finite(c.feats)), key=lambda c: c.count, default=None)
        if best is None or best.count < 2 and key.endswith(_PLAIN):
            return None
        rivals = [c for c in pool if c.morph and not (c.count or c.share or c.usual or c.groups & HEADWORDS)]
        if any(is_finite(c.feats) and not c.feats.get("Clitic") and c.morph > (3 if c.feats.get("Mood") == "Imp" else 0.02) for c in rivals):
            return None
        said = False
        for c in rivals:
            if best.morph and best.lemma == c.lemma and best.feats.get("Clitic") == c.feats.get("Clitic"):
                continue
            c.weight = c.morph = min(c.morph, 0.2 * best.count)
            said = True
        return best if said else None

    def _persons(self, key: str, ranked: list[Cand]) -> list[Cand]:
        """Every personal form says who acts. A dictionary that calls «شوی» a verb does not; the generator knows the form with that
        sound, or the one at the end of «به‌دست‌آورد». The two become one reading."""
        out = []
        for c in ranked:
            if c.best_pos != "VERB" or c.feats.get("VerbForm") or c.feats.get("Derived") or c.feats.get("Number") and not c.feats.get("Person"):
                out.append(c)
                continue
            twin = next((x for x in ranked if is_finite(x.feats) and strict(x.best_phones) == strict(c.best_phones)), None)
            if twin is not None:
                twin.weight += c.weight
                twin.share += c.share
                twin.sense = c.sense or twin.sense
                twin.explained = twin.explained or c.explained
                twin.groups |= c.groups
                twin.sources = dict.fromkeys((*c.sources, *twin.sources))
                twin.variant_of = twin.variant_of or c.variant_of
                continue
            for k in (0, *range(2, len(key) - 1)):
                if k and key[k] == ZWNJ:
                    continue
                forms = [a for a in self.verbs.analyse(key[k:]) if is_finite(a.feats) and strict(c.best_phones).endswith(strict(a.phones))
                         and (k or strict(c.best_phones) == strict(a.phones))]
                if forms and (not k or c.groups & {"own", "curated", "form"}):
                    c.feats = {**c.feats, **max(forms, key=lambda a: a.weight).feats}
                    break
            out.append(c)
        return sorted(out, key=lambda c: -c.weight)

    def _link_variants(self, ranked: list[Cand], pool: Pool) -> None:
        """Two ways to say one word are no question of meaning. `VariantOf` names the main reading as it stands in the list."""
        forms: dict[tuple, Cand] = {}
        for c in ranked:
            if is_finite(c.feats) and c.lemma not in self.verbs.homographs:      # beSnavad, beSenavad
                same = (c.lemma, *sorted(c.feats.items()))
                if same in forms and not c.variant_of:
                    c.variant_of = forms[same].best_phones
                forms.setdefault(same, c)
        for c in ranked:                                             # one gloss for «کره‌ها» was given to korehA and karehA
            if c.sense and any(m.sense == c.sense and _two_stems(m, c) for m in ranked if m is not c):
                c.sense, c.explained = c.built.sense if c.built else "", False
        for c in ranked[1:]:                                         # the second sound of a word that nobody explained is a form
            if c.built and c.built.sense and not (c.feats or c.sense or c.share or c.usual or c.variant_of or c.groups & HEADWORDS):
                c.feats, c.lemma, c.sense = dict(c.built.feats), c.built.lemma, c.built.sense
        for i, c in enumerate(ranked):
            if not c.variant_of and not c.share and not is_finite(c.feats):
                main = next((m for m in ranked[:i] if not m.variant_of and _one_word(m, c)), None)
                if main is not None:
                    c.variant_of = main.best_phones
        by_key = {pool.key(c.best_phones): c for c in reversed(ranked)}
        for c in ranked:
            if c.variant_of:
                main = by_key.get(pool.key(c.variant_of))
                if main is not None and main.variant_of and main is not c:
                    main = by_key.get(pool.key(main.variant_of))
                c.variant_of = "" if main is None or main is c or loose(main.best_phones) == loose(c.best_phones) else main.best_phones

    def _verb_sense(self, lemma: str, phones: str) -> str:
        """The gloss of the infinitive whose stem is in this form: کشت is kill or sow, koSt or keSt."""
        senses = self._senses(lemma)
        if not senses and lemma.endswith("اندن"):                 # لرزاندن: to make it لرزیدن
            plain = next((s for s in (*self._senses(lemma[:-4] + "یدن").values(), *self._senses(lemma[:-4] + "تن").values()) if s), "")
            return "causing: " + plain if plain else ""
        if len(senses) < 2:
            return next(iter(senses.values()), "")
        phones = phones.replace("ow", "av")
        for past, pres in self.verbs.pasts_of(lemma):
            if past in phones or pres in phones:
                return senses.get(loose(past + "an"), "")
        return "" if lemma in self.verbs.homographs else next(iter(senses.values()))

    def _infinitive_senses(self, lemma: str) -> dict[str, str]:
        out = {loose(phones): sense.strip() for phones, _, sense in self.glosses.get(lemma, ())}
        for c in self._listed(lemma):
            if c.sense and c.best_phones.endswith("an"):
                out.setdefault(loose(c.best_phones), c.sense)
        return out

    def _reading(self, key: str, c: Cand, share: float) -> Reading:
        pos, feats = c.best_pos, dict(c.feats)
        if not is_finite(feats):
            also = [p for p, w in c.pos.items() if p != pos and w > 0.05 * c.pos[pos]]
            also += [p for p in feats.pop("AltPOS", "").split("/") if p and p not in (pos, *also)]      # curated.tsv: AltPOS=ADJ/ADV
            if c.groups & NAMES and "PROPN" not in (pos, *also):
                also.append("PROPN")
            if also:
                feats["AltPOS"] = "|".join(also)
        if c.variant_of:
            feats["VariantOf"] = c.variant_of
        else:
            feats.pop("VariantOf", None)
        if c.liaison:
            feats["Liaison"] = "1"
        lemma = c.lemma or key
        sense = c.sense or (self._verb_sense(lemma, c.best_phones) if pos in ("VERB", "AUX") or "VerbForm" in feats else "")
        return Reading(c.best_phones, pos, lemma, sense, feats, tuple(c.sources), {"lex": math.log(share)}, c.register)

    @staticmethod
    def _conflict(ranked: list[Cand]) -> bool:
        """Known only from sources of low trust, and they do not agree on the reading."""
        if len(ranked) < 2 or any(c.share or c.groups & (_LIVING | {"guess"}) for c in ranked):
            return False
        return ranked[1].weight > 0.34 * ranked[0].weight


def _second_half(w: Word, before: Word | None) -> None:
    """«(علم) الادب» ?ol?adab, «(آب) وهوا» ?ohavA are second halves. With nothing before them the word is ?al?adab, vahavA; after a
    noun the half is the usual one, though the word is listed as it sounds alone."""
    halves = [r for r in w.readings if r.feats.get("Liaison")]
    whole = [r for r in w.readings if not r.feats.get("Liaison")]
    if not halves or not whole:
        return
    if before is None or before.kind is not Kind.WORD or not before.readings:
        w.readings = whole
        for r in whole:
            if r.feats.get("VariantOf") in {h.phones for h in halves}:
                r.feats = {k: v for k, v in r.feats.items() if k != "VariantOf"}
        return
    half, main = halves[0], w.readings[0]
    if main is not half and main.phones.startswith("?a") and before.readings[0].pos in ("NOUN", "PROPN", "ADJ"):
        half.scores["lex"], main.scores["lex"] = main.scores["lex"], half.scores["lex"]
        half.feats = {k: v for k, v in half.feats.items() if k != "VariantOf"}
        main.feats = {**main.feats, "VariantOf": half.phones}
        w.readings.sort(key=lambda r: -r.scores["lex"])


def _mislabelled(key: str, pool: Pool) -> None:
    """Two endings that the machine labels of the corpus get wrong as a class: «خسته‌ست» is xastast, no "xastest", and
    «وانگذاشته» has its negation after the preverb: vAnagozASte."""
    is_ = key.endswith("ه" + ZWNJ + "ست")
    if not is_ and not any(key.startswith(p + "ن") for p in PREVERBS):
        return
    formed = {strict(c.best_phones) for c in pool if c.morph and (is_ or c.feats.get("Polarity") == "Neg" and c.lemma.startswith(PREVERBS))}
    for k, c in list(pool.cands.items()):
        said = strict(c.best_phones)
        if c.morph or c.count > 5 or not c.groups <= {"cc0", *NAMES} or not formed:
            continue
        if not is_ or said.endswith("est") and said[:-3] + "ast" in formed:
            del pool.cands[k]


def _quality(key: str, c: Cand) -> tuple[str, dict[str, str], str] | None:
    """An adjective with -i is two words: «شهر بزرگی» a big one, «بزرگی شهر» its size. (class, features, lemma) of the second one.
    Arabic participles, comparatives and ordinals make no such noun: «مختلفی», «بیشتری», «دومی»."""
    a = c.built
    if a is None or a.pos != "ADJ" or a.feats != {"Ye": "i"} or c.copula is not None or c.feats.get("Clitic") or c.best_pos not in ("ADJ", "NOUN"):
        return None
    also = {k: c.variant_of for k in ("VariantOf",) if c.variant_of}
    if c.best_pos == "NOUN":
        return ("ADJ", {"Ye": "i", **also}, a.lemma) if "Ye" not in c.feats else None
    if "Ye" not in c.feats or a.lemma.startswith("م") and a.phones[:2] in ("mo", "ma") or a.lemma.endswith(("تر", "ترین", "م", "مین")):
        return None
    return "NOUN", also, key


def _main_first(cands: Iterable[Cand]) -> None:
    """A variant never outweighs the reading it is a variant of: a stem said jarayAn, sometimes jaryAn, keeps that in «جریان‌های»."""
    cands = list(cands)
    for c in cands:
        if c.variant_of:
            main = max((x for x in cands if x is not c and strict(x.best_phones) == strict(c.variant_of)), key=lambda x: x.weight, default=None)
            if main is not None and main.weight < c.weight:
                main.weight, c.weight = c.weight, main.weight


def _one_word(main: Cand, c: Cand) -> bool:
    """Do two sounds of a spelling differ in one short vowel only, and does nobody know a second word? «غرامت» qarAmat and
    qerAmat have one meaning; the demukrAt of a label has none, next to a demokrAt that is explained."""
    a, b = _VOWEL.split(_flat(main.best_phones)), _VOWEL.split(_flat(c.best_phones))
    if a[::2] != b[::2] or sum(x != y for x, y in zip(a[1::2], b[1::2], strict=True)) != 1:
        return False
    if any(main.feats.get(k) != c.feats.get(k) for k in FINITE) or is_finite(main.feats) or _two_stems(main, c):
        return False
    if c.built and c.built.sense and not c.variant_of:                              # «برش» is a cut, and also "on him"
        ending = main.built.feats if main.built else main.feats
        if any(ending.get(k) != c.built.feats.get(k) for k in ("Clitic", "Case")):
            return False
    if c.sense:
        return c.sense == main.sense
    if c.groups <= {"cc0", "guess"}:                              # a label, or the second guess at a name
        return True
    if c.groups <= {"morph"} and not main.sense:                 # built from a stem that is a word of its own (koSti, keSti)
        return False
    # old dictionaries and the endings give sounds without a meaning; a frequent one may still be a word that nobody explained
    return c.weight < 0.5 * main.weight and c.groups <= {"cc0", "morph", "moein", "dehkhoda", *NAMES}


def _two_stems(a: Cand, b: Cand) -> bool:
    """Are both built from a stem, and do the stems mean two things? «کره‌ها» korehA spheres, karehA butters."""
    if a.built is None or b.built is None or {a.variant_of, b.variant_of} & {a.best_phones, b.best_phones}:
        return False
    return bool(a.built.sense and b.built.sense) and a.built.sense != b.built.sense


def _flat(phones: str) -> str:
    return re.sub("ow(?![aeoAiu])", "u", loose(phones)).replace("iyo", "yo").replace("iyu", "yu")


_VOWEL = re.compile("([aeou])")


def _relations(text: str) -> tuple[dict[str, str], set[str]]:
    variants: dict[str, str] = {}
    wrong: set[str] = set()
    for item in text.split(" | "):
        main, _, others = item.partition("=")
        if item[0] == "-":
            wrong |= {strict(p) for p in item[1:].split(",")}
        else:
            variants |= {strict(p): main for p in others.split(",")}
    return variants, wrong


_OUR = ("مان", "تان", "شان", "مون", "تون", "شون")
_OPEN_ENDINGS = ("هایی", "های", "ها", "ی")
_LEANING = re.compile(f"گرا(?=$|ی|ئ|ها|{ZWNJ})")


def _twins(key: str, pool: Pool) -> None:
    """«گرا» at the end of a compound is gerA in every dictionary of today and often garA in speech: the same word."""
    at = _LEANING.search(key)
    if not at or not at.start():
        return
    for c in [c for c in pool if re.search(r"gerA(?=$|y|\?i|h)", c.best_phones)]:
        other = re.sub(r"gerA(?=$|y|\?i|h)", "garA", c.best_phones)
        same = {k: x for k, x in pool.cands.items() if loose(x.best_phones) == loose(other)}
        if not any(x.share or x.usual or x.variant_of for x in same.values()):
            for k in same:
                del pool.cands[k]
            pool.cands[pool.key(other), "garA"] = replace(c, phones={other: 1.0}, weight=0.15 * c.weight, variant_of=c.best_phones,
                                                          share=0.0, sources=dict.fromkeys(("morph:variant",)))


def _without_noise(key: str, ranked: list[Cand], total: float) -> list[Cand]:
    """Where the whole word is known, what hardly ever happens and nobody explains is no reading but noise: a cut into a stem
    and an ending («نقش» is no "his nag"), a hamlet with the same letters, a slip in the labels of the corpus. A rare reading
    with a gloss, a hand-written one and a regular verb form stay."""
    if not ranked[0].groups - {"guess", "morph", *NAMES} and not is_finite(ranked[0].feats):
        return ranked

    best = ranked[0]
    if key[-1] != "ه":                                                # the ezafe left on a label: «تحت» tahte
        ranked = [c for c in ranked if c is best or c.share or c.usual or c.morph
                  or loose(c.best_phones) not in {loose(x.best_phones) + "e" for x in ranked}]
    explained = best.sense or ranked[0].groups & HEADWORDS

    def stays(c: Cand) -> bool:
        if c.share or c.usual or "morph:variant" in c.sources or c.sense and c.groups & HEADWORDS:
            return True
        if is_finite(c.feats) and c.register != COLLOQUIAL and not (           # «گسترش» is no "spread it!", «بلند» no "mutter!"
                best.groups & HEADWORDS and not is_finite(best.feats) and c.weight < NOISE * total
                and (c.feats.get("Clitic") or c.feats.get("Mood") in ("Imp", "Sub") or not c.groups - {"morph"})):
            return True
        if c.weight < NOISE * total:
            return ZWNJ in key and bool(c.morph) and c.register != COLLOQUIAL and c.weight > 1e-4 * total
        return bool(c.sense) or c.weight >= 6 * NOISE * total or not explained or len(c.groups & {"morph", "cc0"}) == 2
    return [c for c in ranked if stays(c)]


def all_glossed(readings: Iterable[Reading]) -> bool:
    """Has every live reading a gloss? Ways to say one word (`VariantOf`, a glottal stop, a doubled consonant) count once.
    A model that compares glosses is only fair to a word when this holds."""
    seen: dict[str, bool] = {}
    for r in readings:
        if not r.pruned_by:
            k = loose(r.feats.get("VariantOf", r.phones))
            seen[k] = seen.get(k, False) or bool(r.sense)
    return bool(seen) and all(seen.values())


def _settle_clitics(pool: Pool) -> None:
    """ketAbaS and ketAbeS are one form in two styles, and the labels of the corpus mix them. The standard one leads."""
    formal = {c.best_phones: c for c in pool if not c.share}
    for spoken in [c for c in formal.values() if c.feats.get("Clitic") in ("2Sing", "3Sing") and c.best_phones[-2:] in ("eS", "et")]:
        c = formal.get(spoken.best_phones[:-2] + "a" + spoken.best_phones[-1])
        if c is not None and c.feats.get("Clitic") == spoken.feats["Clitic"]:
            both = c.weight + spoken.weight
            c.weight, spoken.weight = 0.8 * both, 0.2 * both
            spoken.registers = {COLLOQUIAL: 1.0}
            spoken.variant_of = c.best_phones
