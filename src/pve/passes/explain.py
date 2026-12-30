"""Why is this word read like this? The decision in words, from the scores that are still in the IR."""
from __future__ import annotations

import math

from ..ir import Ezafe, Reading, Utterance, Word
from .grammar import Grammar
from .search import Weights
from .view import Token, View, same_sound

NAMES = {
    "lex": "frequency in ordinary text", "word": "contexts this word was seen in", "shape": "grammar of the neighbours", "grammar": "grammar rules",
    "collocation": "meaning of the surrounding words", "document": "the rest of the text", "structure": "structural model", "linear": "ezafe tagger",
}


def _contributions(w: Word, a: Reading, b: Reading, weights: Weights) -> list[tuple[str, float]]:
    """What each pass added to the lead of a over b, in log-odds, the largest first."""
    keys = (a.scores.keys() | b.scores.keys()) - {"posterior"}
    out = [(k, weights.reading.get(k, 0.0) * (a.scores.get(k, 0.0) - b.scores.get(k, 0.0))) for k in keys]
    return sorted((x for x in out if abs(x[1]) >= 0.05), key=lambda x: -abs(x[1]))


def _rules(grammar: Grammar, tokens: list[Token], i: int, reading: int) -> list[str]:
    return sorted({rule for k, rule in grammar.reading_rules(tokens, i) if k == reading})


def explain(u: Utterance, grammar: Grammar, weights: Weights, word: str | None = None) -> str:
    """One block per spoken word, or only the words spelled `word`."""
    lines = []
    for s in u.sentences:
        v = View(s)
        for i, t in enumerate(v.tokens):
            w = t.word
            r = w.reading
            if r is None or word is not None and w.norm != word:
                continue
            said = r.phones + ("-" + w.ezafe.value if w.ezafe is not Ezafe.NONE else "")
            head = f"{w.norm}  {said}  p={w.p:.2f}"
            if r.sense or r.pos:
                head += "  (" + ", ".join(x for x in (r.pos, r.sense) if x) + ")"
            if w.flags:
                head += "  " + " ".join(w.flags)
            lines.append(head)
            if r.hard:
                lines.append("    fixed by " + ", ".join(r.sources))
            other = [x for x in w.readings if "posterior" in x.scores and not same_sound(t, x, r.phones)]
            if other:
                b = max(other, key=lambda x: x.scores["posterior"])
                lines.append(f"    before {b.phones} ({', '.join(x for x in (b.pos, b.sense) if x) or 'no gloss'}), p={math.exp(b.scores['posterior']):.2f}")
                for k, x in _contributions(w, r, b, weights)[:4]:
                    note = ""
                    if k == "grammar":
                        a_rules, b_rules = _rules(grammar, v.tokens, i, w.chosen), _rules(grammar, v.tokens, i, w.readings.index(b))
                        note = "  [" + "; ".join([*a_rules, *("against the other: " + x for x in b_rules)]) + "]"
                    lines.append(f"    {x:+.1f}  {'for' if x > 0 else 'against'}: {NAMES.get(k, k)}{note}")
            if w.ezafe_hard is not None:
                lines.append(f"    ezafe {'written' if w.ezafe is not Ezafe.NONE else 'excluded'} in the text")
            elif 0.02 < w.ezafe_p < 0.98:
                parts = sorted(((k, weights.ezafe.get(k, 0.0) * x) for k, x in w.ezafe_logit.items()), key=lambda x: -abs(x[1]))
                rules = list(grammar.ezafe_rules(v.tokens, i))
                lines.append(f"    ezafe p={w.ezafe_p:.2f}: " + ", ".join(f"{NAMES.get(k, k)} {x:+.1f}" for k, x in parts if abs(x) >= 0.05) + (f"  [{'; '.join(rules)}]" if rules else ""))
    return "\n".join(lines)
