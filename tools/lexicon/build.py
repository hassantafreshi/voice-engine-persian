"""Compile the dictionary shards into src/pve/data/.

    python tools/lexicon/build.py --dicts DIR --homorich homorich.pkl --names NAMES.jsonl --own DIR
                                  [--shards cc0,wiktionary,...] [--with sokhan,aryanpour] [--out DIR]
    python tools/lexicon/build.py --sources-only                        write data/sources.json again

Rerunnable: give newer source files and the same command. One shard per licence; no shard looks at another.
Only the per-source records (DIR/src/*.jsonl) are read, never the merged lexicon.jsonl/homographs.jsonl:
those carry phones, labels and tiers that were decided with the GPL KaamelDict.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import own as own_words
from convert import (
    corpus_reading,
    dictionary_reading,
    latin_reading,
    marked_ow,
    regular,
)

from pve.lexicon import Lexicon
from pve.lexicon.pool import loose as pool_key
from pve.lexicon.spelling import ZWNJ, fold, well_formed
from pve.lexicon.store import SHARDS
from pve.lexicon.verbs import Verbs
from pve.phonemes import is_valid

PERSIAN = re.compile(f"^[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءئ{ZWNJ}]+$")
Table = dict[str, dict[str, list]]            # word -> loose key -> [phones Counter, pos Counter, weight, register, sense]


def loose(ph: str) -> str:
    """The shards file a word once for o/ow too, unless a source has two entries."""
    return pool_key(ph).replace("ow", "o")


def slot_of(ph: str, apart: str = "") -> str:
    return loose(ph.replace("+ye", "")) + ("+" if ph.endswith("+ye") else "") + apart


def add(t: Table, word: str, ph: str, pos: str, weight: float, register: str = "", sense: str = "", apart: str = "") -> None:
    ph = regular(word, ph)
    slot = t.setdefault(word, {}).setdefault(slot_of(ph, apart), [collections.Counter(), collections.Counter(), 0.0, register, ""])
    slot[0][ph] += weight
    if pos:
        slot[1][pos] += weight
    slot[2] += weight
    if slot[3] != register and (register == "" or slot[3] == ""):
        slot[3] = ""
    if sense and len(sense) > 1 and not slot[4]:
        slot[4] = sense


def write(t: Table, path: Path, digits: int = 2) -> tuple[int, int, int]:
    lines = []
    for word, slots in t.items():
        items = []
        for ph, pos, w, reg, sense in sorted(slots.values(), key=lambda s: -s[2]):
            f = [ph.most_common(1)[0][0], pos.most_common(1)[0][0] if pos else "", f"{round(w, digits):g}",
                 {"literary": "l", "colloquial": "c"}.get(reg, ""), sense]
            while f[-1] == "":
                f.pop()
            items.append("|".join(f))
        lines.append((word.encode() + b"\t", "\t".join(items).encode()))
    lines.sort()
    tmp = path.with_suffix(".new")                       # a running engine has the old file mapped: replace it, never truncate it
    tmp.write_bytes(b"".join(k + v + b"\n" for k, v in lines))
    tmp.replace(path)
    return len(lines), sum(len(s) for s in t.values()), path.stat().st_size


def words_of(data: Path, *names: str) -> set[str]:
    """The words that have a reading in these files."""
    files = (data / f"{n}.tsv" for n in names)
    return {line.partition("\t")[0].lstrip("=") for f in files if f.exists()
            for line in f.read_text("utf-8").splitlines() if line[:1] not in ("", "#", "~", "!")}


_NO_GLOSS = re.compile(r"\b(form|stem|spelling|plural|degree|participle|transliteration|name of the letter|singular|abbreviation|contraction|"
                       r"synonym|misspelling|infinitive) (of|in|for)\b|\b(first|second|third)-person\b|a transliteration")


_STEM = re.compile(r"\bpresent stem (form )?of\b")
_PLURAL = re.compile(r"\bplural of ([\u0600-\u06ff\u200c]+)")
LONG_GLOSS = 60


def gloss(*texts: str | None) -> str:
    """A short meaning from the senses of one or more entries: the first sense of each, then the second ones, while there is
    room. «نماز» is "regular, prescribed prayer", so a sense is cut at a comma only when it is long; "plural of X",
    "third-person singular" say what the grammar knows already."""
    senses: list[tuple[int, int, str]] = []
    for i, text in enumerate(texts):
        flat = re.sub(r"\([^()]*\)", "", re.sub(r"\([^()]*\)", "", text or ""))
        flat = re.sub(r"\([^()]*$|[\t\n|]+", " ", flat)       # a bracket that the source cut off
        for k, part in enumerate(re.split(r"[;:]", flat)):
            part = re.sub(r"\s+(?=[,.])|(?<=\s)\s+", "", part).strip(" .,|")
            if len(part) > LONG_GLOSS:
                part = part[:LONG_GLOSS].rsplit(",", 1)[0] if "," in part[:LONG_GLOSS] else part[:LONG_GLOSS].rsplit(" ", 1)[0]
            if len(part) > 1 and not _NO_GLOSS.search(part):
                senses.append((k, i, part))
            elif k == 0 and part:                            # "past stem of X: ..." explains a form, all of it
                break
    out: list[str] = []
    for _, _, part in sorted(senses):
        if part.lower() not in "; ".join(out).lower() and len("; ".join([*out, part])) <= LONG_GLOSS:
            out.append(part)
    return "; ".join(out)


# ------------------------------------------------------------------------------------------- sources
def corpus(path: Path, split: str) -> tuple[Table, collections.Counter]:
    """Natural frequency of every reading. A sentence written FOR a homograph does not count for that word
    and its inflected forms: those sentences are balanced on purpose, which is how به once became "beh"."""
    rows = [r for r in pickle.load(path.open("rb")) if split == "all" or r["split"] == split]
    raw: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    natural: collections.Counter = collections.Counter()     # words of the sentences not written for a homograph
    for r in rows:
        if not r["al"]:
            continue
        target = fold(r["hg"]).replace(ZWNJ, "") if r["hg"] else None
        if not target:
            natural.update(fold(w) for w in r["t"])
        marks = r["mw"] or [None] * len(r["t"])
        for w, p, m in zip(r["t"], r["pw"], marks):
            f = fold(w)
            if f and not (target and f.replace(ZWNJ, "").startswith(target)):
                raw[f][(p, bool(m and m.endswith("1")))] += 1
    out: Table = {}
    for word, c in raw.items():
        if not PERSIAN.match(word):
            continue
        good: collections.Counter = collections.Counter()
        for (p, ez), n in c.items():
            ph = corpus_reading(word, p, ez)
            if ph:
                good[ph] += n
        total = sum(good.values())
        for ph, n in good.items():
            if (n == 1 and total >= 4) or n / total < 0.02:
                continue
            add(out, word, ph, "", n if n > 1 else 0.5)
    return out, natural


W_WEIGHT = {("wiktionary_en", "iranian-modern"): (6.0, ""), ("wiktionary_en", "iranian-colloquial"): (1.0, "colloquial"),
            ("wiktionary_en", "unspecified"): (2.5, ""), ("wiktionary_en", "classical-converted"): (0.2, "literary"),
            ("wiktionary_fa", "iranian-modern"): (1.0, ""), ("wiktionary_fa", "dictionary-vocalised"): (0.4, ""),
            ("wikipedia_en", "iranian-modern"): (1.0, "")}
_POS = {"suffix": "PART", "phrase": "", "proverb": "", "prefix": "PART", "contraction": "", "postp": "PART",
        "particle": "PART", "root": "", "article": "DET"}


def records(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def wiktionary(src: Path) -> Table:
    out: Table = {}
    seen = set()
    senses: dict[tuple[str, str], list[tuple[bool, str]]] = collections.defaultdict(list)
    plurals: dict[tuple[str, str], str] = {}
    only_stem: set[tuple[str, str]] = set()
    # Readings that only differ in a doubled consonant or in o/ow are two words when no entry has both (seri/serri).
    entries: dict[tuple[str, str], dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for d in records(src / "wiktionary_en.jsonl"):
        ph = dictionary_reading(fold(d["word"]), d["ph"], d["ph_ow"])
        ph = regular(fold(d["word"]), ph or "")
        if ph and d["dialect"] in ("iranian-modern", "unspecified"):
            entries[fold(d["word"]), loose(ph)][ph.replace("?", "")].add(d["group"])
    apart = {k for k, v in entries.items() if len(v) > 1 and not set.intersection(*v.values())}
    for name in ("wiktionary_en", "wiktionary_fa", "wikipedia_en"):
        for d in records(src / f"{name}.jsonl"):
            word = fold(d["word"])
            ph = dictionary_reading(word, d["ph"], d["ph_ow"])
            w = W_WEIGHT.get((name, d["dialect"]))
            if not ph or not w or not PERSIAN.match(word):
                continue
            pos = _POS.get(d["pos"] or "", d["pos"] or "")
            ph = regular(word, ph)
            own = ph.replace("?", "") if (word, loose(ph)) in apart else ""
            if own and own not in entries[word, loose(ph)]:
                continue
            key = (name, word, loose(ph), own, pos)
            if name == "wiktionary_en" and d["gloss"]:
                if _STEM.search(d["gloss"]) and pos == "VERB":      # «تاب» is a noun, and only then a piece of تابیدن
                    pos, only_stem = "", {*only_stem, (word, slot_of(ph, own))}
                if m := _PLURAL.search(d["gloss"]):
                    plurals.setdefault((word, slot_of(ph, own)), fold(m[1]))
                minor = pos in ("PART", "classifier") or d["gloss"].startswith("classifier")
                senses[word, slot_of(ph, own)].append((minor, d["gloss"]))
            weight = w[0] if key not in seen else 0.0       # a second etymology with the same sound is no second witness
            seen.add(key)
            add(out, word, ph, pos if pos.isupper() else "", weight, w[1], "", own)
    for (word, slot), texts in senses.items():
        major = [t for minor, t in texts if not minor]       # a hand is no "classifier for a set"
        out[word][slot][4] = gloss(*(major or [t for _, t in texts]))
    for word, slot in only_stem:
        if not out[word][slot][1]:
            out[word][slot][1]["VERB"] = 1.0
    for (word, slot), single in plurals.items():
        mine = max(out.get(single, {}).values(), key=lambda s: s[2], default=None)
        if not out[word][slot][4] and mine and mine[4] and "(plural)" not in mine[4]:
            out[word][slot][4] = mine[4].split(";")[0] + " (plural)"
    return out


def classical(src: Path, name: str, weight: float) -> Table:
    out: Table = {}
    seen = set()
    for d in records(src / f"{name}.jsonl"):
        word = fold(d["word"])
        ph = dictionary_reading(word, marked_ow(word, d["ph"], d["rom"]), None)
        if not ph or not PERSIAN.match(word) or not well_formed(ph) or (word, loose(ph)) in seen:
            continue
        seen.add((word, loose(ph)))
        pos = d["pos"] or ""             # the merge reads «مص» (infinitive) as «ص» (adjective): ADJ says nothing there
        add(out, word, ph, {"VERB": "NOUN", "ADJ": ""}.get(pos, pos), weight)
    return out


def geonames(src: Path) -> Table:
    out: Table = {}
    for d in records(src / "geonames.jsonl"):
        word = fold(d["word"])
        ph = dictionary_reading(word, d["ph"], d["ph_ow"])
        if ph and PERSIAN.match(word) and well_formed(ph):
            ph = regular(word, ph)
            add(out, word, ph, "PROPN", 0.0)
            slot = out[word][loose(ph)]
            slot[2] = max(slot[2], 0.15 if d["confidence"] > 0.5 else 0.06)
    return out


def names(path: Path) -> Table:
    """The romanisations were written by a language model and never checked: half the trust of a dictionary."""
    out: Table = {}
    for d in records(path):
        latin = d.get("latin")
        if not latin or d.get("status") == "rejected" or " " in d["text"].strip():
            continue
        word = fold(d["text"])
        if not PERSIAN.match(word):
            continue
        ph = latin_reading(word, latin)
        if ph and is_valid(ph):
            by_ear = (d.get("evidence") or "").startswith("owner-ear")
            add(out, word, ph, "PROPN" if not by_ear else "", 1.0 if by_ear else 0.5)
    return out


def verb_table(counts: collections.Counter, data: Path) -> collections.Counter:
    """Lemma frequencies for verbs.tsv: every form with می that only one verb can produce votes for it.
    Forms without می are too often nouns or particles (در is not "tear!"); می-forms are about a third of all,
    and the sentences counted are about a third of the corpus."""
    text = (HERE / "src" / "verbs_src.tsv").read_text("utf-8")
    (data / "verbs.tsv").write_text(text, "utf-8")
    (data / "preverbs.tsv").write_text((HERE / "src" / "preverbs_src.tsv").read_text("utf-8"), "utf-8")
    verbs = Verbs(data)
    simple = {row[0] + "ن" for row in verbs.table}
    freq: collections.Counter = collections.Counter()
    for word, n in counts.items():
        if not word.startswith(("می", "نمی")):
            continue
        lemmas = {a.lemma for a in verbs.analyse(word) if a.lemma in simple and a.register != "literary"
                  and a.feats.get("VerbForm") == "Fin" and a.feats.get("Aspect") != "Perf"}
        if len(lemmas) == 1:
            freq[lemmas.pop()] += 9 * n
    out = []
    for line in text.splitlines():
        if line and line[0] != "#":
            f = (line.split("\t") + [""] * 5)[:5]
            if "n=" not in f[4]:
                f[4] = (f[4] + f" n={max(1.0, freq[f[0] + 'ن']):.0f}").strip()
            line = "\t".join(f)
        out.append(line)
    (data / "verbs.tsv").write_text("\n".join(out) + "\n", "utf-8")
    return freq


SHARE_ALIKE = "built with data under CC BY-SA 4.0"


def sources(data: Path, rows: str) -> dict[str, dict[str, object]]:
    """What data/sources.json says: origin, licence and attribution of every file the package ships."""
    by_model = "written entry by entry for this project by an AI model, not yet reviewed by a native speaker"
    rules = "written for this project by an AI model, not learned from data; no review by a native speaker is recorded"
    trained = "the training rows of HomoRich (CC0) and this project's own labelled sentences"
    words = "words and readings of wiktionary.tsv"
    # table -> origin, what of wiktionary.tsv went into it. The tools say the same: tools/passes/, tools/synth/calibrate.py
    tables = {
        "scorers.npz": (f"trained by tools/passes/train.py on {trained}, some labels corrected; the readings to choose from are those of the published word lists", words),
        "senses.npz": (f"trained by tools/passes/senses.py on {trained}, and on the meanings in the published word lists and in Persian Wiktionary", "words and meanings of Wiktionary"),
        "pairs.tsv": ("collected by tools/passes/pairs.py from HomoRich (CC0) and the published word lists", words),
        "compounds.tsv": ("collected by tools/passes/compounds.py from the training rows of HomoRich (CC0), curated.tsv and wiktionary.tsv", words),
        "letters.onnx": (("trained by tools/lexicon/train_letters.py on the published word lists (curated, own, wiktionary, cc0, geonames) and on words "
                          "of the page titles of Persian Wikipedia, which a larger model read beside their Latin spelling"),
                         "words and readings of wiktionary.tsv, page titles and language links of Persian Wikipedia"),
        "light_verbs.tsv": ("counted by tools/passes/light_verbs.py in the training rows of HomoRich (CC0), which were read with the published word lists", ""),
        "weights.json": (("fitted by tools/passes/fit.py on the development rows of HomoRich (CC0) and this project's own development sentences, "
                         "which were read with the published word lists; numbers only"), ""),
        "grammar.tsv": (rules, ""),
        "colloquial.tsv": (rules, ""),
        "variants.json": (("found by tools/synth/calibrate.py: ways of writing a word that a voice obeys, chosen by a phoneme recogniser "
                          "(ZIPA small, CC BY-NC-SA, not shipped) that listened to the voices"), ""),
        "voices.json": ("written for this project from the pages of the voices; the licence of each voice and model stands in the file", ""),
    }
    own = {
        "curated.tsv": (f"{by_model}; checked against corpus counts", "project licence"),
        "verbs.tsv": (f"{by_model}; n= counts taken from HomoRich (CC0)", "project licence"),
        "preverbs.tsv": (by_model, "project licence"),
        "latin.tsv": (f"{by_model}; the words are the frequent ones in Persian blog posts and Persian Wikipedia", "project licence"),
    }
    files: dict[str, dict[str, object]] = {n: {"origin": o, "licence": lic} for n, (o, lic) in own.items() if (data / n).exists()}
    files |= {n: {"origin": o, "licence": "project licence"} | ({"built_with": f"{SHARE_ALIKE}: {what}"} if what else {}) for n, (o, what) in tables.items() if (data / n).exists()}
    for s in SHARDS.values():
        path = data / f"{s.name}.tsv"
        if path.exists():
            files[path.name] = {"origin": s.origin, "licence": s.licence, "on_by_default": s.default,
                                "words": sum(1 for _ in path.open("rb"))} | ({"credit": s.credit} if s.credit else {})
    if (data / "people.tsv").exists():
        titles = SHARDS["titles"]
        files["people.tsv"] = {"origin": "made by tools/lexicon/people.py: first names and family names in the page titles of Persian Wikipedia; the sounds in it "
                                         "were written by an AI model, not checked by a native speaker",
                               "licence": titles.licence,
                               "credit": titles.credit.replace("single words with a pronunciation worked out by a model", "single words, sorted and counted")}
    if (data / "agents.tsv").exists():
        files["agents.tsv"] = {"origin": "made by tools/lexicon/agents.py: nouns that Persian Wikipedia, Persian blog posts (Msobhi/virgool_62k, Apache-2.0) and shop comments "
                                         "(aictsharif/persian-sentiment-comments, Apache-2.0) write as one word with a verb stem, counted; completed by an AI model",
                               "licence": SHARDS["titles"].licence,
                               "credit": "Persian Wikipedia contributors, https://fa.wikipedia.org, CC BY-SA 4.0; changed: words counted, sorted and selected"}
    note = "its train rows only" if rows == "train" else "all its rows"
    for name in ("cc0.tsv", "verbs.tsv"):
        if name in files:
            files[name]["counted"] = f"HomoRich, {note}"
    listed = data / "sources.json"
    if listed.exists():
        for name, entry in json.loads(listed.read_text("utf-8")).items():
            shard = SHARDS.get(name.removesuffix(".tsv"))
            if name.endswith("/"):                           # the structural model is built elsewhere
                files[name] = entry
            elif shard and name not in files:                # a word list that is not on this machine
                files[name] = entry | {"on_by_default": shard.default}
    return files


def write_sources(data: Path, rows: str) -> None:
    (data / "sources.json").write_text(json.dumps(sources(data, rows), ensure_ascii=False, indent=1) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicts", type=Path)
    ap.add_argument("--sources-only", action="store_true", help="write data/sources.json again and nothing else")
    ap.add_argument("--homorich", type=Path)
    ap.add_argument("--rows", choices=("train", "all"), default="train",
                    help="rows of HomoRich to count: train keeps its dev and test rows clean for measuring, all is for a product")
    ap.add_argument("--names", type=Path)
    ap.add_argument("--own", type=Path, help="directory with words_*.jsonl and senses_*.jsonl")
    ap.add_argument("--shards", default="own,cc0,wiktionary,moein,dehkhoda,geonames,names")
    ap.add_argument("--with", dest="extra", default="")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "src" / "pve" / "data")
    a = ap.parse_args()
    if a.sources_only:
        return write_sources(a.out, a.rows)
    if a.dicts is None:
        ap.error("--dicts is needed")
    src, want = a.dicts / "src", {x for x in (a.shards + "," + a.extra).split(",") if x}
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    if "cc0" in want:
        table, counts = corpus(a.homorich, a.rows)
        for d in records(src / "wikidata.jsonl"):
            ph = dictionary_reading(fold(d["word"]), d["ph"], d["ph_ow"])
            if ph:
                add(table, fold(d["word"]), ph, "PROPN", 1.0)
        report["cc0"] = write(table, a.out / "cc0.tsv")
        top = verb_table(counts, a.out)
        print("verbs", dict(top.most_common(12)), "never seen:", sum(1 for v in top.values() if v == 0))
    if "wiktionary" in want:
        report["wiktionary"] = write(wiktionary(src), a.out / "wiktionary.tsv")
    if "own" in want and a.own:                              # after the other two: it only adds the stems they do not have
        problems: list[str] = []
        others = Lexicon(a.out, shards=("cc0", "wiktionary"))
        listed = words_of(a.out, "curated", "cc0", "wiktionary")
        report["own"] = own_words.write(own_words.build(a.own, problems, listed, others.readings), a.out / "own.tsv")
        print(f"own: {len(problems)} entries whose spelling does not show the reading (kept)")
    if "moein" in want:
        report["moein"] = write(classical(src, "moein", 0.3), a.out / "moein.tsv")
    if "dehkhoda" in want:
        report["dehkhoda"] = write(classical(src, "dehkhoda", 0.1), a.out / "dehkhoda.tsv")
    if "geonames" in want:
        report["geonames"] = write(geonames(src), a.out / "geonames.tsv")
    if "names" in want and a.names:
        report["names"] = write(names(a.names), a.out / "names.tsv")
    for extra in ("sokhan", "aryanpour"):
        if extra in want:
            path = a.dicts / f"{extra}.jsonl"
            if not path.exists():
                print(f"{extra}: no data at {path}, shard not built")
                continue
            table = {}
            for d in records(path):
                ph = dictionary_reading(fold(d["word"]), d["ph"], d.get("ph_ow"))
                if ph:
                    add(table, fold(d["word"]), ph, d.get("pos") or "", 5.0, "", gloss(d.get("gloss")))
            report[extra] = write(table, a.out / f"{extra}.tsv")
    write_sources(a.out, a.rows)
    for name, (words, readings, size) in report.items():
        print(f"{name:11} {words:7} words {readings:7} readings {size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
