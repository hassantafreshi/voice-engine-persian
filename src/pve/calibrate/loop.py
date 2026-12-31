"""The correction loop: somebody hears a wrong word, says what is right, and the engine never says it wrong again.

    k = Calibrator(Compiler.load(), Path("corrections"))
    d = k.report("علی کشتی گرفت", "کشتی", "koSti")
    print(d)                    # which layer is at fault, what decided, what to do about it
    k.accept(d)                 # stores the override and the golden line, after checking that nothing else breaks

Files in the directory of the calibrator:
    cases.jsonl        every report with its diagnosis; nothing is ever thrown away
    overrides.jsonl    the user/project dictionary, in the format of pve.lexicon.overrides
    golden.tsv         one test line per accepted correction, in the format of tests/golden; when corrections with a scope
                       id were in force, their scopes stand in a fourth column (JSON) and the line is tested with them
    examples.jsonl     weighted training examples for tools/passes/prep.py --examples; what is right in one project or
                       document only (a calibrator whose scope has an id) is no example for everybody and stays out

A report by a person may become an override. A label taken from SPEECH may not: a recogniser or a reader can be
wrong, so it only enters the next training as an example whose weight is its confidence.
"""
from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ..codegen.phones_speech import lines as spoken_lines
from ..compiler import Compiler
from ..ir import Ezafe, Reading, Utterance
from ..lexicon import Overrides
from ..passes.postlex import Style, surface
from ..passes.view import Token, View, same_sound, sound_of
from ..phonemes import VOWELS, ezafe_form, is_valid
from ..scopes import active, load_all

LAYERS = {
    "none": "the engine already says it this way",
    "normaliser": "the text layer cut or expanded the text differently, so this word does not exist for the later passes",
    "marks": "diacritics in the text, or an earlier correction, fixed another reading",
    "missing reading": "the lexicon does not know this pronunciation of the word",
    "lexicon": "the lexicon knows the reading but thinks it so rare that the context cannot save it",
    "scorer": "the reading was there and the context evidence chose another one",
    "ezafe": "the word is right, the ezafe is not",
    "ezafe constraint": "a rule of grammar forbids the ezafe that is wanted here",
    "sound rule": "the reading is right, but beside its neighbours a rule of pronunciation says it otherwise",
    "stress": "the phones are right, the stress is not; it follows from the grammar and a correction cannot move it",
}
_ADVICE = {
    "none": "nothing to do",
    "normaliser": "look at pve/text: add a case to its tests",
    "marks": "remove the mark or the older correction",
    "missing reading": "add the reading to the lexicon; until then an override says it",
    "lexicon": "check the frequency of the reading in the lexicon",
    "scorer": "keep it as a training example; more sentences of this sense are the real cure",
    "ezafe": "keep it as a training example of the ezafe tagger",
    "ezafe constraint": "look at the word lists of data/grammar.tsv and Grammar.may_link",
    "sound rule": "look at surface() in pve/passes/postlex.py",
    "stress": "look at stress() in pve/codegen/phones_speech.py",
}


@dataclass(slots=True)
class Diagnosis:
    text: str
    word: str
    index: int                              # which spoken word of the text; -1 when it was not found
    want: str                               # reading asked for, without ezafe; "" = only the ezafe was reported
    want_ezafe: bool | None
    got: str
    got_ezafe: bool
    p: float                                # what the engine thought of the reading that was asked for
    layer: str
    reason: str
    source: str = "user"                    # "user" | "speech"
    weight: float = 1.0
    evidence: list[tuple[str, float]] = field(default_factory=list)      # what spoke against the right answer, log-odds
    override: dict | None = None
    golden: str = ""
    scopes: list[str] = field(default_factory=list)                      # the scopes with an id it was judged in

    @property
    def advice(self) -> str:
        return _ADVICE[self.layer]

    def __str__(self) -> str:
        want = (self.want or self.got) + ("" if self.want_ezafe is None else "-e" if self.want_ezafe else " (no ezafe)")
        lines = [f"{self.word}: said {self.got}{'-e' if self.got_ezafe else ''}, wanted {want}", f"layer: {self.layer} — {self.reason}"]
        lines += [f"    {x:+.1f}  {name}" for name, x in self.evidence]
        lines.append("to do: " + self.advice)
        if self.override:
            lines.append("override: " + json.dumps(self.override, ensure_ascii=False))
        return "\n".join(lines)


class Calibrator:
    def __init__(self, compiler: Compiler, directory: Path | str, scope: str = "user", scopes: Iterable[str] = ()):
        """`scope`: what its corrections are stored under. `scopes`: ids whose corrections count beside those of `scope`."""
        self.compiler, self.dir, self.scope = compiler, Path(directory), scope
        self.scopes = frozenset(scopes) | ({scope} if ":" in scope else frozenset())
        self.dir.mkdir(parents=True, exist_ok=True)

    def _compile(self, text: str, overrides: Overrides) -> Utterance:
        return self.compiler.compile(text, replace(self.compiler.options, overrides=overrides))

    # ------------------------------------------------------------------------------------ report
    def report(self, text: str, word: str | int, reading: str = "", ezafe: bool | None = None, *, source: str = "user", weight: float = 1.0) -> Diagnosis:
        """`word`: the word as typed, or its index among the spoken words. `reading` in our phone alphabet without
        ezafe (a trailing "-e" or "-ye" is understood as an ezafe). It is compared phone by phone: zarlio is not
        zarliyo, banA is not bannA. The stress may be marked as `pve phones` marks it: zarli'o."""
        if source not in ("user", "speech"):
            raise ValueError('source is "user" or "speech"')
        for tail in ("-ye", "-e"):
            if reading.endswith(tail):
                reading, ezafe = reading.removesuffix(tail), True
        reading, stress = _unstressed(reading)
        if reading and not is_valid(reading):
            raise ValueError(f'"{reading}" is not written in the phone alphabet (pve.phonemes)')
        if not reading and ezafe is None:
            raise ValueError("say the right reading, or whether there is an ezafe, or both")
        u = self._compile(text, self.overrides())
        tokens = _tokens(u)
        i = word if isinstance(word, int) else _find(tokens, word)
        said = _said(u, tokens, self.compiler.options.style)[i] if 0 <= i < len(tokens) else ""
        if said and reading and reading != said and reading[0] in VOWELS and not any(r.phones[0] in VOWELS for r in tokens[i].word.live):
            reading = "?" + reading                                  # so are all words written that begin with a vowel
        d = self._diagnose(u, tokens, i, word, reading, ezafe, said)
        d.scopes = sorted(self.scopes)
        d.source, d.weight = source, weight if source == "user" else min(max(weight, 0.0), 1.0)
        if d.layer not in ("none", "normaliser", "sound rule"):
            if source == "user":
                d.override = self._override(tokens, d)
            d.golden = _golden(tokens, d)
        if stress >= 0 and d.index >= 0:
            self._check_stress(u, d, stress)
        _append(self.dir / "cases.jsonl", asdict(d))
        if d.index >= 0 and ":" not in self.scope:
            _append(self.dir / "examples.jsonl", {"text": text, "word": d.index, "reading": reading or d.got, "ezafe": ezafe, "source": source, "weight": round(d.weight, 3)})
        return d

    def _check_stress(self, u: Utterance, d: Diagnosis, wanted: int) -> None:
        if d.override:                                               # as it will be said with the correction
            u = self._compile(d.text, self.overrides() + Overrides.of([d.override]))
        word = _tokens(u)[d.index].word
        said = next((x for line in spoken_lines(u, self.compiler.options.style, self.compiler.grammar) for x in line.words if x.source is word), None)
        if said is None or (now := _vowel_number(said.phones, said.stress)) == wanted:
            return
        if d.layer == "none":
            d.layer, d.reason = "stress", LAYERS["stress"]
            d.got, d.want = _stressed(d.got, now), _stressed(d.want, wanted)
        else:
            d.reason += f"; a correction cannot move the stress, which stays {_stressed(said.phones, now)}"

    def _diagnose(self, u: Utterance, tokens: list[Token], i: int, word: str | int, reading: str, ezafe: bool | None, said: str) -> Diagnosis:
        if not 0 <= i < len(tokens):
            spoken = " | ".join(t.form for t in tokens)
            return Diagnosis(u.text, str(word), -1, reading, ezafe, "", False, 0.0, "normaliser", f"{LAYERS['normaliser']}: {spoken}")
        t = tokens[i]
        w, got = t.word, t.word.reading
        assert got is not None, "every spoken word of a compiled text has a reading"
        make = lambda layer, reason="", p=w.p, ev=(): Diagnosis(
            u.text, w.text, i, reading, ezafe, got.phones, bool(w.ezafe.value), round(p, 4), layer, LAYERS[layer] + (f": {reason}" if reason else ""), evidence=list(ev))
        if reading and reading not in (got.phones, said):
            if got.hard:
                return make("marks", ", ".join(got.sources), 0.0)
            right = _candidate(t, reading)
            if right is None or right.phones != reading and same_sound(t, got, reading):       # not even as a variant of what was said
                known = ", ".join(dict.fromkeys(r.phones for r in t.word.live))
                return make("missing reading", f"it knows {known}", 0.0)
            weights = self._weights(u)
            ev = [(k, round(x, 2)) for k, x in ((k, weights.reading.get(k, 0.0) * (right.scores.get(k, 0.0) - got.scores.get(k, 0.0))) for k in right.scores | got.scores if k != "posterior") if x < -0.05]
            ev.sort(key=lambda x: x[1])
            p = math.exp(right.scores.get("posterior", -30.0))
            prior = next((x for k, x in ev if k == "lex"), 0.0)
            layer = "lexicon" if "posterior" not in right.scores or prior < -4 and prior < 0.7 * sum(x for _, x in ev) else "scorer"
            return make(layer, "", p, ev)
        if ezafe is not None and ezafe != bool(w.ezafe.value):
            if w.ezafe_hard is not None:
                return make("marks", "the ezafe is fixed by the text or by a correction")
            n = tokens[i + 1] if i + 1 < len(tokens) else None
            after = n.word.reading if n else None
            if ezafe and not self.compiler.grammar.may_link(t, got, n, after):
                return make("ezafe constraint", f"no link from {got.phones} ({got.pos}) to {after.phones + ' (' + after.pos + ')' if after else 'the end'}")
            weights, sign = self._weights(u), 1.0 if ezafe else -1.0
            ev = sorted(((k, round(sign * weights.ezafe.get(k, 0.0) * x, 2)) for k, x in w.ezafe_logit.items()), key=lambda x: x[1])
            return make("ezafe", f"the engine gave the ezafe p={w.ezafe_p:.2f}", ev=[x for x in ev if x[1] < -0.05])
        if reading and reading != said:
            return make("sound rule", f"{got.phones} is said {said} here")
        return make("none")

    def _weights(self, u: Utterance):
        return self.compiler._weights(u)

    def _override(self, tokens: list[Token], d: Diagnosis) -> dict:
        """The narrowest entry that repairs this sentence: a word with one natural reading is corrected everywhere,
        a homograph only next to the word that tells the sense."""
        t = tokens[d.index]
        o: dict = {"word": t.form, "reading": d.want or strict_reading(t).phones}
        right = sound_of(t.sounds, o["reading"])
        rivals = [s for j, s in enumerate(t.sounds) if s.lex > math.log(0.02) and j != right]
        ezafe_wrong = d.want_ezafe is not None and d.want_ezafe != d.got_ezafe
        if "W-GUESS" in t.word.flags or len(t.sounds) == 1 and all(x.startswith(("lex:cc0", "morph")) for r in t.word.live for x in r.sources):
            rivals = []                      # no dictionary vouches for the only reading: the new one replaces it everywhere
        if (rivals or ezafe_wrong) and (cue := _cue(tokens, d.index, next_only=ezafe_wrong)):
            side, form, window = cue
            o["when"] = {side: [form]} | ({"window": window} if window > 1 else {})
        if ezafe_wrong:
            o["ezafe"] = ezafe_form(o["reading"]) if d.want_ezafe else ""
        return o | {"scope": self.scope, "source": "report"}

    # ------------------------------------------------------------------------------------ accept
    def accept(self, d: Diagnosis) -> list[str]:
        """Store the override and the golden line. Returns the golden sentences that would break; when there are
        any, or the override does not repair its own sentence, nothing is stored."""
        if d.source != "user":
            raise ValueError("a label from speech is a training example, never an override")
        if d.override is None:
            raise ValueError(f"nothing to accept: {d.reason}")
        trial = load_all(self.dir / "overrides.jsonl") + Overrides.of([d.override])
        if in_force := sorted({o.scope for o in trial.entries} & set(d.scopes)):
            d.golden = "\t".join(d.golden.split("\t")[:3] + [json.dumps(in_force, ensure_ascii=False)])
        lines = _lines(self.dir / "golden.tsv")
        broken = [x for x in [*lines, d.golden] if not self._holds(x, trial)]
        if not broken:
            _append(self.dir / "overrides.jsonl", d.override)
            if d.golden not in lines:
                with (self.dir / "golden.tsv").open("a", encoding="utf-8") as f:
                    f.write(d.golden + "\n")
        return broken

    def holds(self, line: str) -> bool:
        """Does the engine say a golden line as written, with the scopes of that line? "_" stands for a word that is not
        judged."""
        return self._holds(line, load_all(self.dir / "overrides.jsonl"))

    def _holds(self, line: str, everything: Overrides) -> bool:
        text, phones, *more = line.split("\t")
        u = self._compile(text, active(everything, _line_scopes(more)))
        tokens, want = _tokens(u), phones.split()
        if len(want) != len(tokens):
            return False
        for t, x, said in zip(tokens, want, _said(u, tokens, self.compiler.options.style)):
            if x == "_":
                continue
            bare = x.removesuffix("-ye") if x.endswith("-ye") else x.removesuffix("-e")
            if t.word.reading is None or bare not in (t.word.reading.phones, said) or (bare != x) != bool(t.word.ezafe.value):
                return False
        return True

    def overrides(self) -> Overrides:
        """Those that count here."""
        return active(load_all(self.dir / "overrides.jsonl"), self.scopes)

    def check(self) -> list[str]:
        """All stored golden lines that no longer hold."""
        return [x for x in _lines(self.dir / "golden.tsv") if not self.holds(x)]


# ------------------------------------------------------------------------------------------------ helpers
def strict_reading(t: Token) -> Reading:
    return t.word.reading or t.word.readings[t.sounds[0].readings[0]]


def _tokens(u: Utterance) -> list[Token]:
    return [t for s in u.sentences for t in View(s).tokens]


def _find(tokens: list[Token], word: str) -> int:
    key = word.replace("\u200c", "")
    for test in (lambda t: t.word.text == word, lambda t: t.form.replace("\u200c", "") == key, lambda t: t.form.startswith(word)):
        for i, t in enumerate(tokens):
            if test(t):
                return i
    return -1


def _said(u: Utterance, tokens: list[Token], style: Style) -> list[str]:
    """What is heard of each token, without its ezafe: Sambe where the reading is Sanbe, haq where it is haqq."""
    heard = {id(w): x.removesuffix(ezafe_form(w.reading.phones)) if w.ezafe is not Ezafe.NONE and w.reading else x for s in u.sentences for w, x in zip(s.words, surface(s, style))}
    return [heard[id(t.word)] for t in tokens]


def _unstressed(reading: str) -> tuple[str, int]:
    """(phones, number of the vowel after the stress mark); -1 when none is marked."""
    before, mark, after = reading.partition("'")
    if mark and ("'" in after or not any(c in VOWELS for c in after)):
        raise ValueError(f"\"{reading}\": one ' before the stressed vowel")
    return before + after, sum(c in VOWELS for c in before) if mark else -1


def _vowel_number(phones: str, place: int) -> int:
    return sum(c in VOWELS for c in phones[:place]) if place >= 0 else -1


def _stressed(phones: str, number: int) -> str:
    v = [i for i, c in enumerate(phones) if c in VOWELS]
    return phones[: v[number]] + "'" + phones[v[number] :] if 0 <= number < len(v) else phones


def _candidate(t: Token, phones: str) -> Reading | None:
    """The live reading with these phones, or the best one of the same sound."""
    rs = [r for r in t.word.live if same_sound(t, r, phones)]
    rs = [r for r in rs if r.phones == phones] or rs
    return max(rs, key=lambda r: r.scores.get("posterior", -99.0) if "posterior" in r.scores else -50 + r.scores.get("lex", 0.0), default=None)


def _cue(tokens: list[Token], i: int, next_only: bool = False) -> tuple[str, str, int] | None:
    """The nearest content word, the right side first."""
    if next_only:
        return ("right", tokens[i + 1].form, 1) if i + 1 < len(tokens) else ("left", tokens[i - 1].form, 1) if i else None
    for d in (1, 2, 3):
        for side, j in (("right", i + d), ("left", i - d)):
            if 0 <= j < len(tokens) and tokens[j].cls[:1] in "NAEV" and tokens[j].form != tokens[i].form:
                return side, tokens[j].form, d
    return ("right", tokens[i + 1].form, 1) if i + 1 < len(tokens) else ("left", tokens[i - 1].form, 1) if i else None


def _golden(tokens: list[Token], d: Diagnosis) -> str:
    out = ["_"] * len(tokens)
    ez = d.got_ezafe if d.want_ezafe is None else d.want_ezafe
    p = d.want or d.got
    out[d.index] = p + ("-" + (ezafe_form(p) or "e") if ez else "")
    return f"{d.text}\t{' '.join(out)}\t{d.layer}"


def _line_scopes(columns: list[str]) -> Collection[str]:
    """Of the columns after the phones: the layer, then maybe the scopes."""
    return json.loads(columns[1]) if len(columns) > 1 and columns[1].startswith("[") else ()


def _lines(path: Path) -> list[str]:
    return [x for x in path.read_text("utf-8").splitlines() if x and x[0] != "#"] if path.exists() else []


def _append(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_examples(path: Path) -> Iterable[dict]:
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


__all__ = ["LAYERS", "Calibrator", "Diagnosis", "read_examples"]
