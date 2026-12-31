"""Build the training/evaluation tables of the structural model.

  python tools/structure/prep.py --passes-prep DIR --scorers DIR [--scratch DIR] [--jobs 2]

Every HomoRich row (CC0, with its fixed train/dev/test split) is read by the engine's own front end (pve.text.parse)
and its PUBLIC lexicon (the shards that stay local, tools/passes/public.py, are off), and the candidates of a word
are the sounds of pve.passes.view.View: the model trains on exactly what it meets at run time.
The reading samples (which word, which sound is right) are those of tools/passes/prep.py (--passes-prep), joined
by (row, word). Each is scored by the engine's own code (pve.passes.linear): a training row with the scorers that
never saw it (--scorers, tools/structure/oof_scorers.py), any other row with those of the engine.
UD_Persian-PerDT/Seraji (CC BY-SA 4.0, optional) give POS, dependencies and derived ezafe labels.
Writes DIR/work/structure/data.pkl. Never reads the challenge set, SentenceBench, KaamelDict or any test audio.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src")); sys.path.insert(0, str(HERE.parents[1] / "passes"))
sys.path.insert(0, str(HERE.parent))
from oof_scorers import part_of

from pve.structure import features as F

SRC = ["GPT-4o", "human", "GPTInformal", "ManaTTS", "CommonVoice"]
ZW = F.ZW


LINEAR: dict = {}                   # part -> scorers, loaded once per process; -1: those of the engine


def scorers(folder: str, part: int):
    from pve.passes.linear import Linear

    if part not in LINEAR:
        LINEAR[part] = Linear(HERE.parents[2] / "src/pve/data/scorers.npz" if part < 0 else Path(folder) / f"scorers_{part}.npz")
    return LINEAR[part]


def linear_scores(readings, sound) -> tuple[float, float]:
    """what the two scorers wrote for one sound of a word; nan where a scorer has nothing to say"""
    shape = [readings[j].scores["shape"] for j in sound.readings if "shape" in readings[j].scores]
    return readings[sound.readings[0]].scores.get("word", float("nan")), float(np.logaddexp.reduce(shape)) if shape else float("nan")


def work(job):
    """rows -> per engine sentence: (row, first word number in the row, tokens, ezafe labels, [(k, at, form, sounds)])"""
    rows, need, folder, n_parts = job
    from public import public_lexicon

    from pve.passes.view import View
    from pve.text import parse
    spec = importlib.util.spec_from_file_location("passes_prep", HERE.parents[1] / "passes" / "prep.py")
    PP = importlib.util.module_from_spec(spec); spec.loader.exec_module(PP)
    lex = public_lexicon()
    out = []; stat = collections.Counter()
    for r in rows:
        try: u = lex.annotate(parse(r["g"]))
        except Exception: stat["error"] += 1; continue  # noqa: BLE001 - one bad row must not stop the build
        views = [View(s) for s in u.sentences]
        n = sum(len(v) for v in views)
        aligned = n == len(r["pw"])
        flags = r["mw"] if r["mw"] and len(r["mw"]) == n else None
        want = need.get(r["id"], ())
        k = 0
        lin = scorers(folder, int(part_of(r["id"], n_parts)) if r["split"] == "train" else -1) if want else None
        for v in views:
            if lin is not None: lin.score_words(v)
            toks = F.stream(v.sentence); ez = [-1] * len(toks); groups = []
            for t in v.tokens:
                if aligned:
                    _g, e = PP.gold(t, r["pw"][k])
                    if e >= 0 and t.word.ezafe_hard is None and not (flags and flags[k].endswith("1") and e == 0): ez[t.at] = e
                if k in want:
                    rs = t.word.readings
                    has = F.sense_flags(rs, [s.readings for s in t.sounds])
                    groups.append((k, t.at, t.form, [(s.key, round(s.lex, 3), *F.describe([rs[j] for j in s.readings]), h) for s, h in zip(t.sounds, has)],
                                   [linear_scores(rs, s) for s in t.sounds]))
                k += 1
            if toks: out.append((r["id"], toks, ez, groups))
        stat["aligned" if aligned else "unaligned"] += 1
    return out, dict(stat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=os.environ["PVE_SCRATCH"])
    ap.add_argument("--passes-prep", required=True)
    ap.add_argument("--scorers", required=True)
    ap.add_argument("--vocab", type=int, default=40000)
    ap.add_argument("--max-ident", type=int, default=6000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    S = args.scratch; OUT = S + "/work/structure"; os.makedirs(OUT, exist_ok=True)

    types: dict[str, int] = {"<pad>": 0, "<mask>": 1}
    def tid(tok):
        i = types.get(tok)
        if i is None: i = types[tok] = len(types)
        return i

    # ---- reading samples of the passes (gold sound, curated or running) and the out-of-fold linear scores
    pp = Path(args.passes_prep); G0 = collections.defaultdict(list)
    for p in sorted(pp.glob("ho_*.npz"), key=lambda p: int(p.stem.split("_")[-1])):
        z = np.load(p)
        for k in ("row", "tok", "gold", "kind"): G0[k].append(z[k])
    G = {k: np.concatenate(v) for k, v in G0.items()}
    key = G["row"].astype(np.int64) << 12 | G["tok"]
    sample = {int(k): (int(g), int(kd)) for k, g, kd in zip(key, G["gold"], G["kind"])}
    print("reading samples", len(sample), flush=True)
    need = collections.defaultdict(set)
    for r_, t_ in zip(G["row"].tolist(), G["tok"].tolist()): need[r_].add(t_)

    rows = pickle.loads(Path(S + "/data/work/homorich.pkl").read_bytes())
    for i, r in enumerate(rows): r["id"] = i
    meta = [(r["split"], r["src"], r["hg"] or "") for r in rows]
    if args.limit: rows = rows[: args.limit]
    size = 4000
    parts = ([{k: r[k] for k in ("id", "g", "pw", "mw", "split")} for r in rows[a: a + size]] for a in range(0, len(rows), size))
    n_scorers = len(list(Path(args.scorers).glob("scorers_*.npz")))
    if not n_scorers: sys.exit(f"no scorers in {args.scorers}: run tools/structure/oof_scorers.py")
    jobs = ((j, {r["id"]: need[r["id"]] for r in j if r["id"] in need}, args.scorers, n_scorers) for j in parts)

    readings: list[tuple] = [("", "", (), "", "", {})]   # rid -> (form, sound key, pos, register, gloss, feats)
    r_sense: list[bool] = [False]                        # the sound has a gloss (features.sense_flags)
    r_lex: list[float] = [0.0]; rindex: dict[tuple[str, str], int] = {}
    csets: list[tuple] = []; cset_id: dict[tuple, int] = {}; cset_words: list[str] = []
    H = {"tok": [], "off": [0], "ez": [], "split": [], "src": [], "row": [], "g_sent": [], "g_tok": [], "g_cset": [], "g_gold": [], "g_kind": [], "g_hg": [], "g_off": [0], "g_word": [], "g_shape": []}
    hgs: dict[str, int] = {}; stat: collections.Counter = collections.Counter(); t0 = time.time()
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=8) as pool:
        for n_, (out, st) in enumerate(pool.imap(work, jobs)):
            stat.update(st)
            for row, toks, ez, groups in out:
                si = len(H["split"]); split, src, hg = meta[row]
                H["tok"].extend(tid(t) for t in toks); H["off"].append(len(H["tok"])); H["ez"].extend(ez)
                H["split"].append({"train": 0, "dev": 1, "test": 2}[split]); H["src"].append(SRC.index(src)); H["row"].append(row)
                for k, at, form, sounds, linear in groups:
                    gold, kind = sample[row << 12 | k]
                    if gold >= len(sounds): stat["sample lost"] += 1; continue
                    rids = []
                    for s in sounds:
                        q = (form, s[0])
                        if q not in rindex:
                            readings.append((form, s[0], tuple(s[2]), s[3], s[4], s[5])); r_lex.append(s[1]); r_sense.append(bool(s[6])); rindex[q] = len(readings) - 1
                        rids.append(rindex[q])
                    q = (form, tuple(rids)); cs = cset_id.get(q)
                    if cs is None: cs = cset_id[q] = len(csets); csets.append(tuple(rids)); cset_words.append(form)
                    H["g_sent"].append(si); H["g_tok"].append(at); H["g_cset"].append(cs); H["g_gold"].append(gold); H["g_kind"].append(0 if kind else 1)
                    H["g_hg"].append(hgs.setdefault(hg, len(hgs)) if kind else -1)
                    H["g_word"].extend(x[0] for x in linear); H["g_shape"].extend(x[1] for x in linear); H["g_off"].append(len(H["g_word"]))
                    stat["target" if kind else "running"] += 1
            if n_ % 10 == 0: print(n_ * size, "%.0fs" % (time.time() - t0), dict(stat), flush=True)
    print("homorich sentences", len(H["split"]), dict(stat), "candidate sets", len(csets), "readings", len(readings), flush=True)
    split = np.array(H["split"], np.int8); g_sent = np.array(H["g_sent"], np.int64); g_cset = np.array(H["g_cset"]); g_gold = np.array(H["g_gold"]); g_kind = np.array(H["g_kind"])
    gtrain = split[g_sent] == 0

    # the share of each sound among the curated (balanced) rows of a word: the offset of those rows in training
    cnt: collections.defaultdict = collections.defaultdict(collections.Counter)
    for cs, g in zip(g_cset[gtrain & (g_kind == 0)].tolist(), g_gold[gtrain & (g_kind == 0)].tolist()): cnt[cs][g] += 1
    cset_bal: list = [None] * len(csets)
    for cs, c in cnt.items():
        tot = sum(c.values()); cset_bal[cs] = np.log(np.array([(c[j] + 0.5) / (tot + 1.0) for j in range(len(csets[cs]))], np.float32))
    cur_words = sorted(w for w, i in hgs.items() if w)
    hg_names: list = [None] * len(hgs)
    for w, i in hgs.items(): hg_names[i] = w

    tcnt: collections.Counter = collections.Counter()
    tok = np.array(H["tok"], np.int32); off = np.array(H["off"], np.int64)
    for ts in np.flatnonzero(split == 0): tcnt.update(tok[off[ts]:off[ts + 1]].tolist())
    inv = {i: t for t, i in types.items()}
    vocab = ["<pad>", "<unk>", "<mask>"] + [inv[i] for i, _ in tcnt.most_common(args.vocab)]

    # identity ids: sounds of contested words that are frequent enough to learn by heart
    gold_rid = np.array([csets[c][g] for c, g in zip(g_cset[gtrain].tolist(), g_gold[gtrain].tolist())]); gold_cnt = collections.Counter(gold_rid.tolist())
    by_word = collections.defaultdict(list)
    for (w, c), i in rindex.items(): by_word[w].append(i)
    score = {}
    for w, ids in by_word.items():
        g = sorted((gold_cnt[i] for i in ids), reverse=True)
        if len(g) >= 2 and g[1] >= 8:
            for i in ids:
                if gold_cnt[i] >= 4: score[i] = g[1]
    ident_r = sorted(score, key=lambda i: -score[i])[: args.max_ident]
    r_ident = np.zeros(len(readings), np.int32); r_ident[ident_r] = np.arange(1, len(ident_r) + 1)
    print("identity readings", len(ident_r), "words", len({readings[i][0] for i in ident_r}), flush=True)

    # ------------------------------------------------------------------ UD
    NEVER_EZ_ADP = {"به", "از", "در", "با", "تا", "بر", "را", "چون", "جز", "الی", "مگر", "چو", "که", "و", "بی", "اندر", "ز"}
    ALWAYS_EZ_ADP = {"برای", "بدون", "مثل", "مانند", "توسط", "علیه", "درباره", "طبق", "ضد"}
    NO_EZ_DET = {"این", "آن", "هر", "چند", "هیچ", "چه", "همین", "همان", "چنین", "چنان", "یک", "چندین", "کدام"}
    EZ_DEP = {"amod", "nmod", "nmod:poss"}
    MASK_DEP = {"flat:name", "flat", "appos", "compound", "acl", "acl:relcl", "dep", "nummod", "flat:num", "obl", "obl:arg", "flat:foreign", "advmod", "xcomp"}
    CLIMB = {"det", "nummod", "amod", "advmod", "det:predet"}

    def read_conllu(path):
        sent = []; mwt = []
        for line in filter(None, Path(path).read_text("utf-8").split("\n")):
            line = line.rstrip("\n")
            if not line:
                if sent: yield sent, mwt
                sent = []; mwt = []; continue
            if line[0] == "#": continue
            c = line.split("\t")
            if "-" in c[0]:
                a, b = c[0].split("-"); mwt.append((int(a), int(b), c[1])); continue
            if "." in c[0]: continue
            sent.append((int(c[0]), c[1], c[3], int(c[6]), c[7]))
        if sent: yield sent, mwt

    def ud_sentence(sent, mwt):
        n = len(sent); span_of = {}
        for a, b, form in mwt:
            for k in range(a, b + 1): span_of[k] = (a, b, form)
        surf = []; node2s = {}; k = 1
        while k <= n:
            if k in span_of:
                a, b, form = span_of[k]
                rep = next((j for j in range(a, b + 1) if not (a <= sent[j - 1][3] <= b)), a)
                surf.append((form, rep, True, b))
                for j in range(a, b + 1): node2s[j] = len(surf) - 1
                k = b + 1
            else:
                surf.append((sent[k - 1][1], k, False, k)); node2s[k] = len(surf) - 1; k += 1
        toks = []; pos = []; head = []; rel = []
        for form, rep, is_mwt, last in surf:
            _, _, up, h, dr = sent[rep - 1]
            tt = F.tokenize(form); ws = [t for t, w in tt if w]
            t = ws[0] if ws else (tt[0][0] if tt else "*")
            if up == "PUNCT" and not ws: t = F.punct_class(F.clean(form))
            toks.append(t); pos.append(up); head.append(0 if h == 0 else node2s[h] + 1); rel.append(dr)
        m = len(surf)
        def in_subtree(i, h):
            seen = 0
            while i != -1 and seen < 200:
                if i == h: return True
                i = head[i] - 1; seen += 1
            return False
        ez = np.zeros(m, np.int8)
        for i in range(m):
            form, rep, is_mwt, last = surf[i]; up = pos[i]
            if up == "PUNCT": ez[i] = -1; continue
            if i + 1 >= m or pos[i + 1] == "PUNCT": continue
            if is_mwt and sent[last - 1][2] == "PRON": continue
            w = toks[i]
            if up in ("VERB", "AUX", "CCONJ", "SCONJ", "PART", "INTJ", "NUM", "SYM", "X"):
                if up == "X": ez[i] = -1
                continue
            if up == "ADP": ez[i] = 0 if w in NEVER_EZ_ADP else (1 if w in ALWAYS_EZ_ADP else -1); continue
            if up == "DET": ez[i] = 0 if w in NO_EZ_DET else -1; continue
            if up == "PRON": ez[i] = -1 if w in ("خود", "همه", "خویش", "خویشتن") else 0; continue
            if up == "ADV": ez[i] = -1 if rel[i + 1] in EZ_DEP and head[i + 1] - 1 == i else 0; continue
            top = i + 1; pp = False; steps = 0
            while head[top] - 1 > top and steps < 8:
                if rel[top] == "case": pp = True
                if rel[top] not in CLIMB and rel[top] != "case": break
                top = head[top] - 1; steps += 1
            hj = head[top] - 1; dj = rel[top]
            if pp: continue
            if 0 <= hj <= i and in_subtree(i, hj):
                if dj in EZ_DEP: ez[i] = 1
                elif dj in MASK_DEP: ez[i] = -1
        return toks, pos, head, rel, ez

    U = {"tok": [], "off": [0], "pos": [], "head": [], "rel": [], "ez": [], "split": [], "tb": []}
    relcnt: collections.Counter = collections.Counter(); ud_ok = True
    for tb in ("perdt", "seraji"):
        for sp in ("train", "dev", "test"):
            conllu = f"{S}/data/ud/fa_{tb}-ud-{sp}.conllu"
            if not os.path.exists(conllu): ud_ok = False; continue
            for sent, mwt in read_conllu(conllu):
                toks, pos, head, rel, ez = ud_sentence(sent, mwt)
                if len(toks) > 80 or len(toks) < 2: continue
                U["tok"].extend(tid(t) for t in toks); U["off"].append(len(U["tok"])); U["pos"].extend(F.UPOS_ID.get(x, F.UPOS_ID["X"]) for x in pos)
                U["head"].extend(head); U["rel"].extend(rel); U["ez"].extend(ez.tolist()); U["split"].append({"train": 0, "dev": 1, "test": 2}[sp]); U["tb"].append(tb == "seraji")
                if sp == "train": relcnt.update(rel)
    RELS = [r for r, c in relcnt.most_common() if c >= 20]; RID = {r: i for i, r in enumerate(RELS)}
    def relid(r):
        if r in RID: return RID[r]
        return RID.get(r.split(":")[0], RID.get("dep", 0))
    U["rel"] = [relid(r) for r in U["rel"]]
    ue = np.array(U["ez"]); print("UD sentences", len(U["split"]), "tokens", len(ue), f"ezafe derived: yes {(ue == 1).mean():.3f} no {(ue == 0).mean():.3f} masked {(ue == -1).mean():.3f}", flush=True)


    # ------------------------------------------------------------------ pack
    type_list = [""] * len(types)
    for t, i in types.items(): type_list[i] = t
    wid = {w: i for i, w in enumerate(vocab)}
    type_chars = np.stack([F.char_ids(t) for t in type_list]).astype(np.uint8)
    type_chars[0] = 0; type_chars[1] = 0; type_chars[1, :3] = F.MASK
    type_wid = np.array([wid.get(t, 1) for t in type_list], np.int32); type_wid[0] = 0; type_wid[1] = 2
    r_ph = np.stack([F.phone_ids(r[1]) for r in readings]).astype(np.uint8)
    r_feat = np.stack([F.reading_feats(list(r[2]), r[3], bool(r[4]), r[5]) for r in readings])
    r_gloss = np.stack([F.gloss_ids(r[4]) for r in readings]).astype(np.int32)
    FL = ("g_word", "g_shape"); I64 = ("off", "g_off", "g_sent")
    def arr(d):
        return {k: np.array(v, np.float32 if k in FL else np.int64 if k in I64 else np.int8 if k in ("ez", "split", "src", "tb", "g_kind") else np.int32) for k, v in d.items()}
    out = {"types": type_list, "vocab": vocab, "type_chars": type_chars, "type_wid": type_wid, "readings": readings, "r_ph": r_ph, "r_feat": r_feat, "r_gloss": r_gloss, "r_ident": r_ident, "r_sense": np.array(r_sense),
               "r_lex": np.array(r_lex, np.float32), "csets": [np.array(c, np.int32) for c in csets], "cset_words": cset_words, "cset_bal": cset_bal, "cur_words": cur_words, "hg_names": hg_names,
               "rels": RELS, "hr": arr(H), "ud": arr(U) if ud_ok else None, "src": SRC}
    Path(OUT + "/data.pkl.tmp").write_bytes(pickle.dumps(out, protocol=4)); os.replace(OUT + "/data.pkl.tmp", OUT + "/data.pkl")
    print("types", len(type_list), "readings", len(readings), "with gloss", int((r_gloss[:, 0] > 0).sum()))
    print("written", OUT + "/data.pkl", os.path.getsize(OUT + "/data.pkl") >> 20, "MB")
