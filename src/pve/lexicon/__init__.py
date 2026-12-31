"""Everything the engine knows about single words: dictionaries, morphology, corrections, guesses.

    from pve.lexicon import Lexicon, Overrides
    lex = Lexicon(overrides=Overrides.load("corrections.jsonl"))
    lex.annotate(utterance)          # every Word gets all its Readings, with priors in scores["lex"]
"""
from .guess import Guesser, NeuralGuesser, RuleGuesser
from .letters import LetterGuesser
from .lexicon import Lexicon, all_glossed
from .overrides import Override, OverrideError, Overrides
from .store import SHARDS

__all__ = ["SHARDS", "Guesser", "LetterGuesser", "Lexicon", "NeuralGuesser", "Override", "OverrideError", "Overrides", "RuleGuesser", "all_glossed"]
