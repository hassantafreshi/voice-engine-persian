"""Text in, decided pronunciation out.

    from pve.compiler import Compiler, Options
    c = Compiler.load()
    u = c.compile("علی سوار کشتی شد.")
    c.phones(u)                 # ?ali savAr-e kaSti Sod.
    print(c.explain(u))         # why each word is read as it is
    c.json(u, nbest=5)          # all candidates with probabilities, for an instrument or a user interface

The passes, in the order they run (every one but the first two and `search` can be switched off by name):

    text        normalise, tokenise, verbalise numbers                    pve.text
    lexicon     all candidate readings with their natural frequency       pve.lexicon
    pairs       fixed pairs with «و»: «رفت و آمد» is one noun             passes/pairs
    names       persons of other languages: «جف بزوس» jef bezos           passes/names
    word        context evidence for words seen in training               passes/linear
    shape       context evidence from the grammar of a reading            passes/linear
    structure   the learned encoder, when its weights are installed       pve.structure
                (reads lex, word and shape and writes its correction to them)
    ezafe       the ezafe tagger                                          passes/linear
    collocation what the surrounding words mean                           passes/collocation
    grammar     agreement, government, titles, numerals, light verbs      passes/grammar
    document    one sense per discourse                                   passes/document
    search      the decision                                              passes/search
    prosody     phrase breaks                                             passes/prosody
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import codegen
from .ir import Utterance
from .lexicon import Lexicon, Overrides
from .passes import document, names, pairs, prosody
from .passes.collocation import Collocation
from .passes.explain import explain
from .passes.grammar import Grammar
from .passes.linear import Linear
from .passes.postlex import Style
from .passes.search import Lattice, Weights, decide, posteriors
from .passes.view import View
from .text import TextOptions, parse

DATA = Path(__file__).resolve().parent / "data"
SWITCHES = ("pairs", "names", "structure", "word", "shape", "ezafe", "collocation", "grammar", "document", "prosody")


@dataclass(frozen=True, slots=True)
class Options:
    """What a request may choose. `off` names passes to leave out, for measurements."""
    style: Style = field(default_factory=Style)
    text: TextOptions = field(default_factory=TextOptions)
    off: frozenset[str] = frozenset()
    overrides: Overrides | None = None        # corrections of this request, above all others

    def __post_init__(self) -> None:
        if unknown := set(self.off) - set(SWITCHES):
            raise ValueError(f"unknown pass {sorted(unknown)}; the passes that can be switched off are {', '.join(SWITCHES)}")


class Compiler:
    """Holds the read-only models. One instance serves any number of requests and threads."""

    def __init__(self, lexicon: Lexicon, grammar: Grammar, linear: Linear | None, collocation: Collocation | None, structure=None,
                 weights: dict[str, Weights] | None = None, options: Options | None = None):
        self.lexicon, self.grammar, self.linear, self.collocation, self.structure = lexicon, grammar, linear, collocation, structure
        self.weights = weights or {"base": Weights(), "structure": Weights()}
        self.options = options or Options()

    @classmethod
    def load(cls, data: Path | str = DATA, *, overrides: Iterable[Path | str] = (), scopes: Iterable[str] | None = None,
             structure: Path | str | None = None, shards: Iterable[str] | None = None, options: Options | None = None) -> Compiler:
        """`structure`: directory with structure.onnx; default: $PVE_STRUCTURE, then data/structure; "": none.
        Without it the engine works with weights fitted for that case."""
        data = Path(data)
        lexicon = Lexicon(data, shards=shards, overrides=Overrides.load(*overrides, scopes=scopes))
        weights_file = data / "weights.json"
        linear = Linear(data / "scorers.npz") if (data / "scorers.npz").exists() else None
        senses = Collocation(data / "senses.npz") if (data / "senses.npz").exists() else None
        where = Path(structure or os.environ.get("PVE_STRUCTURE") or data / "structure") if structure != "" else None
        model = None
        if where and (where / "structure.onnx").exists():
            from .structure import StructuralModel
            model = StructuralModel(str(where))
        weights = {p: Weights.load(weights_file, p) for p in ("base", "structure")}
        if model and where:
            weights["structure"] = weights["structure"].with_model(json.loads((where / "meta.json").read_text("utf-8")))
        grammar = Grammar(data, weights["structure" if model else "base"].rules)
        return cls(lexicon, grammar, linear, senses, model, weights, options)

    # ------------------------------------------------------------------------------------- compile
    def compile(self, text: str, options: Options | None = None) -> Utterance:
        o = options or self.options
        on = lambda name: name not in o.off
        clock = _Clock()
        u = parse(text, options=o.text)
        clock("text")
        self.lexicon.annotate(u, o.overrides)
        clock("lexicon")
        views = [v for v in (View(s) for s in u.sentences) if v.tokens]
        if on("pairs"):
            views = [View(v.sentence) if pairs.annotate(v, self.grammar.data) else v for v in views]
        if on("names"):
            views = [View(v.sentence) if names.annotate(v, self.grammar.data) else v for v in views]
        clock("view")
        self._evidence(views, on, clock)
        weights = self._weights(u)
        lattices = [Lattice(v, self.grammar if on("grammar") else None, weights) for v in views]
        if on("document") and len(views) > 1 and document.annotate(views, [posteriors(x) for x in lattices], self.grammar.sets):
            lattices = [Lattice(v, self.grammar if on("grammar") else None, weights) for v in views]
        clock("document")
        for x in lattices:
            decide(x)
        clock("search")
        if on("prosody"):
            for v in views:
                prosody.annotate(v, self.grammar)
            clock("prosody")
        u.trace = clock.laps
        return u

    def _evidence(self, views: list[View], on, clock=lambda name: None) -> None:
        """All scores of a sentence. The structural model comes after the linear scorers: it takes theirs as input."""
        if self.linear is not None:
            for v in views:
                if on("word") or on("shape"):
                    self.linear.score_words(v, word=on("word"), shape=on("shape"))
                if on("ezafe"):
                    self.linear.score_ezafe(v)
            clock("linear")
        if self.structure is not None and on("structure"):
            for v in views:
                self.structure.annotate(v.sentence, v)
                _tree(v)
            clock("structure")
        speech = [self.grammar.is_casual(v) for v in views] if on("grammar") and len(views) > 1 else [False]
        for n, v in enumerate(views):
            if self.collocation is not None and on("collocation"):
                self.collocation.annotate(v)
            if on("grammar"):
                self.grammar.annotate(v, any(speech[max(0, n - 1) : n] + speech[n + 1 : n + 2]))
        clock("evidence")

    def _weights(self, u: Utterance) -> Weights:
        """The profile this text was scored with."""
        used = any("structure" in w.ezafe_logit or any("structure" in r.scores for r in w.readings) for w in u.words)
        return self.weights["structure" if used else "base"]

    # ------------------------------------------------------------------------------------- results
    def phones(self, u: Utterance, style: Style | None = None) -> str:
        return codegen.to_phones(u, style or self.options.style)

    def ipa(self, u: Utterance, style: Style | None = None) -> str:
        return codegen.to_ipa(u, style or self.options.style)

    def nbest(self, u: Utterance, n: int = 5) -> list[list[dict]]:
        """For each sentence its n most probable pronunciations: {"logp", "words": [{"word", "phones", "ezafe"}]}.
        "word" is the index in Sentence.words. Computed from the scores in the IR, so it may be asked for later."""
        weights = self._weights(u)
        out: list[list[dict]] = []
        for s in u.sentences:
            v = View(s)
            if not v.tokens:
                out.append([])
                continue
            entries = []
            for logp, path in Lattice(v, self.grammar, weights).nbest(n):
                words = []
                for t, (sound, ezafe) in zip(v.tokens, path):
                    readings = [t.word.readings[k] for x in t.sounds if x.key == sound for k in x.readings]
                    r = max(readings, key=lambda r: r.scores.get("posterior", -99.0))
                    words.append({"word": t.at, "phones": r.phones, "ezafe": ezafe})
                entries.append({"logp": round(logp, 4), "words": words})
            out.append(entries)
        return out

    def json(self, u: Utterance, *, style: Style | None = None, nbest: int = 0, candidates: int = 8) -> dict:
        contours = [prosody.contour(s, self.grammar) for s in u.sentences]
        return codegen.to_json(u, style or self.options.style, candidates=candidates, contours=contours, nbest=self.nbest(u, nbest) if nbest else ())

    def explain(self, u: Utterance, word: str | None = None) -> str:
        return explain(u, self.grammar, self._weights(u), word)


def _tree(view: View) -> None:
    """Word.ezafe_logit["tree"]: 1 where the model's tree lets the word govern what follows it, as an ezafe does."""
    words = view.sentence.words
    for t, n in zip(view.tokens, view.tokens[1:]):
        j, linked = n.at, False
        for _ in range(4):                                  # the next word, or the head of the phrase it opens
            up = words[j].head
            if up <= t.at:
                linked = up == t.at
                break
            j = up
        if "structure" in t.word.ezafe_logit:
            t.word.ezafe_logit["tree"] = float(linked)


class _Clock:
    def __init__(self) -> None:
        self.laps: list[tuple[str, float]] = []
        self.t = time.perf_counter()

    def __call__(self, name: str) -> None:
        now = time.perf_counter()
        self.laps.append((name, (now - self.t) * 1000))
        self.t = now


__all__ = ["SWITCHES", "Compiler", "Options"]
