"""Generira isti redak teksta za svaku razinu personalizacije (za graf 4). @claude.
Pokretanje: PYTHONPATH=src data/ext/venv-text/bin/python scripts/gen_personalization_rows.py (treba lokalne bilješke i checkpointe)
Izlaz: outputs/progress/personalizacija-retci.json (lokalno, nije u gitu)."""
import json, sys
from pathlib import Path
import numpy as np
from deepcursive.textmodel import ScrawlerBackend, load_dataset, write_line

ROOT = Path.home() / "projekti" / "deepcursive"
OUT = ROOT / "outputs" / "kaggle" / "output-learn" / "out"
lines = load_dataset([ROOT / "data/tinf/retci.json"], [ROOT / "data/tinf/transkripcija.json"], prose_only=True, require_text=True)
ref = next(l for l in lines if l.id.endswith("p26-024"))
TEXT = "Sastanak je zakazan za ponedjeljak u deset sati."
levels = [
    ("zero", None),
    ("emb", OUT / "learn-emb-lr1e-4/ckpt_step00250.pt"),
    ("adapter", OUT / "learn-adapter-lr1e-4/ckpt_step00750.pt"),
    ("full", OUT / "learn-full-lr2e-5-early/ckpt_step01000.pt"),
]
res = {"text": TEXT, "ref_id": ref.id, "ref_text": ref.text,
       "ref_strokes": [np.asarray(s, dtype=float).tolist() for s in ref.strokes], "rows": {}}
for key, ck in levels:
    be = ScrawlerBackend(scrawler_dir=str(ROOT / "data/ext/Scrawler-open"), device="mps", checkpoint=str(ck) if ck else None)
    r = write_line(TEXT, ref, backend=be, attempts=4, seed=1, return_result=True)
    res["rows"][key] = {"strokes": [np.asarray(s, dtype=float).tolist() for s in r.strokes], "cer": r.cer, "cos": r.cos}
    print(key, r.cer, r.cos, flush=True)
(ROOT / "outputs/progress/personalizacija-retci.json").write_text(json.dumps(res))
