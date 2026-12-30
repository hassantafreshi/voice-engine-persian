"""Glosses for inflected forms: the gloss of the lemma plus the grammar of the form.

  python tools/structure/inherit.py SENSES_DIR          # coverage over the forms with a choice in the prepared data

A reading inherits from the written sense (or the dictionary sense) of its lemma whose phones are the stem of the
reading's phones, so that koSti and kaSti inherit different glosses. A verb form inherits from its infinitive.
"""
from __future__ import annotations
import glob, json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/passes")]
fold = lambda p: re.sub(r"(.)\1", r"\1", p.replace("?", "").replace("ow", "o"))
GRAM = (("Number", "Plur", "plural"), ("Polarity", "Neg", "negative"), ("Tense", "Past", "past"), ("Tense", "Pres", "present"), ("Mood", "Imp", "imperative"), ("Mood", "Sub", "subjunctive"), ("VerbForm", "Part", "participle"), ("VerbForm", "Inf", "infinitive"))

def load(directory):
    """(word, folded phones) -> gloss text; variants point to the reading they are a variant of; unreal readings are left out"""
    S = {}
    for fn in sorted(glob.glob(directory + "/senses_*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            try: e = json.loads(line)
            except Exception: continue
            rs = [r for r in e.get("readings", []) if r.get("real", True)]
            for r in rs:
                if r.get("gloss_en"): S[(e["word"], fold(r["phones"]))] = "; ".join(x for x in (r.get("gloss_en"), r.get("gloss_fa"), r.get("domain")) if x)
            for r in rs:
                v = r.get("variant_of")
                if v and (e["word"], fold(v)) in S: S.setdefault((e["word"], fold(r["phones"])), S[(e["word"], fold(v))])
    return S

class Glosses:
    def __init__(self, directory, lexicon):
        self.S = load(directory) if directory else {}; self.lex = lexicon
        self.by_word = {}
        for (w, p), g in self.S.items(): self.by_word.setdefault(w, []).append((p, g))
        self.cache = {}

    def lemma_senses(self, lemma):
        if lemma not in self.cache:
            out = list(self.by_word.get(lemma, []))
            have = {p for p, _ in out}
            for r in self.lex.readings(lemma):               # the dictionary's own short sense, when nothing is written
                if r.sense and fold(r.phones) not in have and r.lemma in ("", lemma): out.append((fold(r.phones), r.sense)); have.add(fold(r.phones))
            self.cache[lemma] = out
        return self.cache[lemma]

    def gloss(self, form, key):
        """(text, how): how is 'written', 'dictionary', 'inherited' or ''"""
        k = fold(key); w = self.S.get((form, k))
        if w: return w, "written"
        best = None
        for r in self.lex.readings(form):
            if fold(r.phones) != k: continue
            if r.sense and best is None: best = (r.sense, "dictionary")
            lem = r.lemma
            if not lem or lem == form: continue
            ss = self.lemma_senses(lem)
            hit = [g for p, g in ss if p and p in k]
            if not hit and r.pos in ("VERB", "AUX"):        # a verb: the lemma is the infinitive, the stem changes; the infinitive tells the verbs apart
                hit = [g for _, g in ss][:1] if len({g for _, g in ss}) == 1 else []
                if not hit: hit = ["verb " + lem]
            if len(set(hit)) == 1 or (hit and r.pos in ("VERB", "AUX")):
                gram = [t for f, v, t in GRAM if r.feats.get(f) == v]
                if r.feats.get("Person"): gram.append("person " + r.feats["Person"])
                if r.feats.get("Clitic"): gram.append("with clitic " + r.feats["Clitic"])
                return hit[0] + (" [" + ", ".join(gram) + "]" if gram else ""), "inherited"
        return best or ("", "")

if __name__ == "__main__":
    import pickle, collections, numpy as np
    from public import public_lexicon
    D = pickle.load(open(os.environ["PVE_SCRATCH"] + "/work/structure/data.pkl", "rb")); H = D["hr"]
    G = Glosses(sys.argv[1], public_lexicon())
    run = H["g_kind"] == 1; cnt = collections.Counter(H["g_cset"][run].tolist())          # running-text tokens per candidate set
    stat = collections.Counter(); tok = collections.Counter(); missing = collections.Counter(); types = {}
    for c, rs in enumerate(D["csets"]):
        form = D["readings"][rs[0]][0]; hows = [G.gloss(form, D["readings"][r][1])[1] for r in rs]
        level = "written or dictionary" if all(h in ("written", "dictionary") for h in hows) else "complete with inheritance" if all(hows) else "incomplete"
        types[form] = level if form not in types or level == "incomplete" else types[form]; tok[level] += cnt.get(c, 0)
        if level == "incomplete":
            for r, h in zip(rs, hows):
                if not h:
                    lem = [x.lemma or form for x in G.lex.readings(form) if fold(x.phones) == fold(D["readings"][r][1])]
                    missing[(lem[0] if lem else form)] += max(1, cnt.get(c, 0))
    stat = collections.Counter(types.values()); n = len(types); nt = sum(tok.values())
    print("forms with a choice (candidate sets of the prepared HomoRich data):", n, {k: "%d (%.1f%%)" % (v, 100 * v / n) for k, v in stat.items()})
    print("their running-text tokens:", nt, {k: "%.1f%%" % (100 * v / nt) for k, v in tok.items()})
    json.dump([dict(lemma=k, tokens=v) for k, v in missing.most_common(400)], open(os.environ["PVE_SCRATCH"] + "/data/work/lemmas_without_sense.json", "w"), ensure_ascii=False, indent=0)
    print("most frequent lemmas still without a sense:", " ".join("%s:%d" % kv for kv in missing.most_common(60)))
