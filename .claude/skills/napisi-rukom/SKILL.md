---
name: napisi-rukom
description: Pretvori tekst, Markdown ili LaTeX u rukopisni PDF ili reMarkable .rmdoc pomoću DeepCursivea. Koristi kad korisnik kaže "napiši ovo rukom", "napiši rukopisom", "pretvori u rukopis", "dodaj moj rukopis" ili traži provjeru stanja DeepCursivea.
---

# Napiši rukom (DeepCursive)

Koristi ovaj skill kad korisnik u ovom repozitoriju traži da napiše bilješke ili formule rukopisom, doda svoj stil ili provjeri što je instalirano.

## 1. Ako je MCP poslužitelj `deepcursive` spojen (preferirano)

- **Pisanje bilješki:** pozovi MCP alat `napisi`:
  - ako je korisnik zalijepio tekst ili formule, proslijedi ga u `dokument` (nikad u `putanja`);
  - ako je korisnik naveo postojeću `.md`/`.tex` datoteku, proslijedi putanju u `putanja`;
  - proslijedi opcije ako ih korisnik traži: `stil` (npr. `"generic"`, `"zebornito"` ili vlastiti stil iz `popis_stilova`), `izgled` (`"airy"` ili `"compact"`), `sjeme`, `format` (`"pdf"` ili `"rmdoc"`), `formule` (`"mathtext"` ili `"model"`), `znakovi` (`"bank"` ili `"scrawler"`), `grid`.
  - korisniku pokaži putanju generiranog PDF-a, broj stranica, sva upozorenja/rezerve i sliku prve stranice koju alat vrati.
- **Provjera instalacije i stilova:** pozovi `stanje` (za dostupne modele, suca, Scrawler i naredbe koje nedostaju) ili `popis_stilova`.
- **Dodavanje vlastitog rukopisa:** pozovi `dodaj_stil` s `datoteka` (reMarkable PDF/`.rm`/`.rmdoc`, InkML, `.xopp`, `.npy`) i `ime`; napredak generiranja Scrawlerovih znakova prati alatom `stanje_stila`.

## 2. Ako MCP poslužitelj nije spojen (rezerva: lokalni CLI)

- Ako je tekst zadan izravno u razgovoru, spremi ga u `outputs/mcp/<naziv>.md` (ili `.tex`), zatim pokreni:
  ```bash
  .venv/bin/deepcursive render outputs/mcp/<naziv>.md -o outputs/mcp/<naziv>.pdf --verbose
  ```
- Za postojeću datoteku:
  ```bash
  .venv/bin/deepcursive render <ulaz.md> -o outputs/<izlaz>.pdf --verbose
  ```
- Za dodavanje stila iz bilješki:
  ```bash
  .venv/bin/deepcursive style add <biljeske.pdf> --name <ime>
  ```
- Ako korisnik želi trajno spojiti MCP u Claude Code, predloži:
  ```bash
  ./scripts/setup.sh --with-mcp
  .venv/bin/deepcursive mcp-config --client claude-code --write
  ```

## Pravila
- Sve ostaje lokalno; nikad ne šalji korisnikove bilješke ni mapu `data/` izvan računala i nikad ih ne commitaj u git.
- Ako nešto padne na rezervu (npr. nedostaju težine modela ili Scrawler), jasno prenesi korisniku poruku i točnu `./scripts/setup.sh ...` naredbu.
