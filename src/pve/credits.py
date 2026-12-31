"""Who made what the engine is built of: the data of the text side (data/sources.json) and the voices (data/voices.json).

`notices` are the sentences that the licences ask a product to show.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import MANIFEST, Registry

DATA = MANIFEST.parent


def credits(registry: Registry, data: Path = DATA) -> dict[str, Any]:
    """{"notices", "data", "voices", "models"}. Data that is not here or not in use by default is left out, and so are
    cloned voices, whose names are nobody's business: their base voice and the converter are listed."""
    files = [{"file": name} | entry for name, entry in json.loads((data / "sources.json").read_text("utf-8")).items()
             if (data / name).exists() and entry.get("on_by_default", True)]
    voices = [{"id": v.id, "licence": v.licence, "licence_status": v.licence_status, "attribution": v.attribution, "here": registry.ready(v.id)} for v in registry.voices.values()]
    models = [{"id": m.id, "licence": m.licence, "source": m.source, "here": not registry.missing(m.id)} for m in registry.models.values()]
    spoken = {m for v in registry.voices for m in registry.needs(v)}
    notices = [f["credit"] for f in files if "credit" in f] + [v["attribution"] for v in voices if v["here"]]
    notices += [f"{m['id']}: {m['source']}, {m['licence']}" for m in models if m["here"] and m["id"] not in spoken]      # the converter of cloning
    return {"notices": list(dict.fromkeys(notices)), "data": files, "voices": voices, "models": models}


def as_text(c: dict[str, Any]) -> str:
    lines = ["To be shown with a product (data in use, voices that are here):", *(f"  - {x}" for x in c["notices"]), "", "Data:"]
    for f in c["data"]:
        lines += [f"  {f['file']}: {f['licence']}{'; ' + f['built_with'] if 'built_with' in f else ''}", f"      {f['origin']}"]
    lines += ["", "Voices:"]
    for v in c["voices"]:
        lines += [f"  {v['id']}: {v['licence']}{'' if v['licence_status'] == 'clean' else ' (' + v['licence_status'] + ')'}{'' if v['here'] else ', not fetched'}", f"      {v['attribution']}"]
    return "\n".join([*lines, "", "Models:", *(f"  {m['id']}: {m['licence']}, {m['source']}{'' if m['here'] else ', not fetched'}" for m in c["models"])])


__all__ = ["as_text", "credits"]
