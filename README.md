# DeepCursive

[![tests](https://github.com/matejban/deepcursive/actions/workflows/tests.yml/badge.svg)](https://github.com/matejban/deepcursive/actions/workflows/tests.yml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-deepcursive--formula--m-yellow)](https://huggingface.co/mbanban/deepcursive-formula-m)

Pretvara Markdown i LaTeX bilješke u rukom pisane bilješke s formulama — kao vektorski PDF (samo potezi olovke, bez fontova i slika) ili uredivu reMarkable `.rmdoc` bilježnicu. Isti ulaz i isto sjeme (`--seed`) uvijek daju bajt-identičan PDF.

**Web stranica s primjerima i vodičem za MCP:** https://deepcursive.vercel.app

| Vlasnikov rukopis (`zebornito`) | LaTeX tablica i `align` | Vezani tekst *(uskoro u `main`)* |
| :---: | :---: | :---: |
| ![Primjer u stilu zebornito](docs/gallery/primjer-zebornito-p1.png) | ![LaTeX zadaća, str. 3](docs/gallery/zadaca-tex-p3.png) | ![Vezani tekst, str. 2](docs/gallery/vezani-tekst-primjer-p2.png) |
| [PDF](docs/gallery/primjer-zebornito.pdf) | [PDF (14 str.)](docs/gallery/zadaca-tex.pdf) | [PDF (3 str.)](docs/gallery/vezani-tekst-primjer.pdf) |

### Tri naredbe za početak

```bash
git clone git@github.com:matejban/deepcursive.git && cd deepcursive
./scripts/setup.sh
.venv/bin/deepcursive render examples/primjer.md -o outputs/primjer.pdf --style zebornito --verbose
```

---

## Galerija primjera

Svi primjeri ispod (osim statičkih pregleda grane koja još nije u `main` i grafa treninga) ponovljivo se grade naredbom `.venv/bin/python scripts/make_gallery.py` iz tablice [docs/gallery/manifest.json](docs/gallery/manifest.json). Svaki primjer ima točnu naredbu, sliku i gotov PDF ili `.rmdoc`.

### a) Markdown i LaTeX → stranica rukopisa

Markdown s naslovima, listama, formulama i hrvatskim dijakriticima (`č ć š ž đ`) u zadanom generičkom rukopisu ([primjer-md.pdf](docs/gallery/primjer-md.pdf)):

```bash
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/primjer-md.pdf --seed 1 --verbose
```

![Markdown primjer u generičkom rukopisu](docs/gallery/primjer-md-p1.png)

Cijela LaTeX zadaća od 14 stranica — naslovni blok i fusnota (str. 1), ručno crtana tablica i `align` jednadžbe s brojevima (str. 3) te lomljenje dugih formula i korisnički makroi (str. 9) ([zadaca-tex.pdf](docs/gallery/zadaca-tex.pdf)):

```bash
.venv/bin/deepcursive render examples/zadaca.tex -o docs/gallery/zadaca-tex.pdf --seed 1 --verbose
```

| Str. 1: naslov i fusnota | Str. 3: tablica i `align` | Str. 9: duge formule i makroi |
| :---: | :---: | :---: |
| ![zadaca.tex str. 1](docs/gallery/zadaca-tex-p1.png) | ![zadaca.tex str. 3](docs/gallery/zadaca-tex-p3.png) | ![zadaca.tex str. 9](docs/gallery/zadaca-tex-p9.png) |

---

### b) Vlasnikov rukopis `zebornito` (interno `tinf`)

Ista prva stranica `examples/primjer.md` napisana osobnim rukopisom vlasnika `zebornito`, koji je uključen u osnovni `setup.sh` ([primjer-zebornito.pdf](docs/gallery/primjer-zebornito.pdf)):

```bash
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/primjer-zebornito.pdf --style zebornito --seed 1 --verbose
```

![primjer.md u stilu zebornito](docs/gallery/primjer-zebornito-p1.png)

---

### c) Izgled stranice i postavke (`airy`, `compact`, `--slant`, `--grid`)

Izgled stranice bira se zastavicama `--layout`, `--slant` i `--grid`. Nagib ulazi izravno u raspored teksta, pa prijelomi redaka i razmaci prate stvarnu širinu tinte.

```bash
# Prozračno (zadano, nagib 8,5°) + kockasti papir:
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/izgled-airy-grid.pdf --style zebornito --layout airy --grid --seed 1
# Zbijeno, uspravno (0°), bez mreže:
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/izgled-compact-uspravno.pdf --style zebornito --layout compact --slant 0 --seed 1
# Izraženiji nagib (15°) + kockasti papir:
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/izgled-nagib-grid.pdf --style zebornito --layout airy --slant 15 --grid --seed 1
```

| `airy` + `--grid` ([PDF](docs/gallery/izgled-airy-grid.pdf)) | `compact` + `--slant 0` ([PDF](docs/gallery/izgled-compact-uspravno.pdf)) | `airy` + `--slant 15` + `--grid` ([PDF](docs/gallery/izgled-nagib-grid.pdf)) |
| :---: | :---: | :---: |
| ![airy + grid](docs/gallery/izgled-airy-grid-p1.png) | ![compact + slant 0](docs/gallery/izgled-compact-uspravno-p1.png) | ![airy + slant 15 + grid](docs/gallery/izgled-nagib-grid-p1.png) |

---

### d) Pet generičkih rukopisa (`generic-1` … `generic-5`)

Isti ulomak i formula entropije iz `examples/primjer.md` u pet ugrađenih generičkih rukopisa različitog nagiba i širine poteza: [generic-1.pdf](docs/gallery/generic-1.pdf), [generic-2.pdf](docs/gallery/generic-2.pdf), [generic-3.pdf](docs/gallery/generic-3.pdf), [generic-4.pdf](docs/gallery/generic-4.pdf), [generic-5.pdf](docs/gallery/generic-5.pdf).

```bash
for i in 1 2 3 4 5; do
  .venv/bin/deepcursive render examples/primjer.md -o docs/gallery/generic-$i.pdf --style generic-$i --seed 1
done
```

![Pet generičkih rukopisa jedan uz drugi](docs/gallery/generic-1-5-usporedba.png)

---

### e) Formule u vlastitom rukopisu iz jednog retka uzorka (`--glyph-source scrawler`)

Isti niz šest formula iz `examples/formule.md`: lijevo s generičkim simbolima iz MathWritinga ([formule-genericki.pdf](docs/gallery/formule-genericki.pdf), [PNG](docs/gallery/formule-genericki-p1.png)), desno sa znakovima koje difuzijski model Scrawler generira iz samo jednog referentnog retka stila `zebornito`, uz provjeru svakog znaka prepoznavačem ([formule-scrawler.pdf](docs/gallery/formule-scrawler.pdf), [PNG](docs/gallery/formule-scrawler-p1.png)).

```bash
# Generički simboli (zadano):
.venv/bin/deepcursive render examples/formule.md -o docs/gallery/formule-genericki.pdf --seed 1
# Znakovi u rukopisu pisca iz jednog retka uzorka:
.venv/bin/deepcursive render examples/formule.md -o docs/gallery/formule-scrawler.pdf --glyph-source scrawler --scrawler-ref zebornito --seed 1
```

![Usporedba generičkih i Scrawlerovih znakova](docs/gallery/formule-usporedba-scrawler.png)

---

### f) Neuronski model formula (`--engine model`)

Istraživački smjer u kojem cijelu formulu piše neuronski model potez po potez, a svaku generiranu formulu provjerava prepoznavač TexTeller (ako nijedan od 8 uzoraka ne prođe provjeru, automatski preuzima `mathtext`). Svih šest formula u [formule-model.pdf](docs/gallery/formule-model.pdf) napisao je model.

Zadani model je **M bez sintetike** (27,4 mil. parametara, 60.000 koraka, samo ljudski rukopis iz MathWritinga): CER `0,029` na 1.000 formula u jednom pokušaju, što je bolje od ljudskog rukopisa kroz istog suca (`0,038`). Težine su javno na Hugging Faceu, [mbanban/deepcursive-formula-m](https://huggingface.co/mbanban/deepcursive-formula-m) (safetensors, CC BY-NC-SA 4.0); `download-models` ih skida s fiksne revizije i provjerava SHA-256:

```bash
.venv/bin/deepcursive download-models            # ~110 MB u data/models/formula-m-nosynth/
.venv/bin/deepcursive render examples/formule.md -o docs/gallery/formule-model.pdf --engine model --seed 1 --verbose
```

![Formule napisane neuronskim modelom](docs/gallery/formule-model-p1.png)

---

### g) Vezani tekst (`--text-engine model`)

Opcija `--text-engine model` (nije zadana; zadano ostaje `glyphs`) piše prozni tekst vezanim rukopisom preko Scrawlerovog modela uz provjeru velikih/malih slova, hrvatskih dijakritika i nezavisnog drugog čitača (`--second-reader {off,auto,vision,qwen}`, zadano `auto`):

```bash
.venv/bin/deepcursive render examples/primjer.md -o outputs/vezani-primjer.pdf --style zebornito --text-engine model --grid
```

| `examples/primjer.md`, str. 2 ([PDF](docs/gallery/vezani-tekst-primjer.pdf)) |
| :---: |
| ![Vezani tekst primjer str. 2](docs/gallery/vezani-tekst-primjer-p2.png) |

---

### h) Izvoz za reMarkable (`.rmdoc`, uredivi potezi)

Izravni izvoz u reMarkable v6 bilježnicu ([primjer-remarkable.rmdoc](docs/gallery/primjer-remarkable.rmdoc)) sprema prave vektorske poteze olovke *Fineliner* koji se na tabletu mogu brisati, pomicati i uređivati. Slika ispod nastala je čitanjem poteza natrag iz same `.rmdoc` arhive:

```bash
.venv/bin/deepcursive render examples/primjer.md -o docs/gallery/primjer-remarkable.rmdoc --style zebornito --grid --seed 1
```

![Stranica rekonstruirana iz .rmdoc arhive](docs/gallery/primjer-remarkable-p1.png)

---

### i) Tvoj rukopis u jednoj naredbi (i rad kroz Claude, MCP)

Imaš li svoje poteze olovke (reMarkable PDF, `.rm`, `.rmdoc`, InkML ili Xournal++ `.xopp`; jedna datoteka ili mapa), jedna naredba napravi stil, a render ga zatim koristi bez dodatnih opcija:

```bash
.venv/bin/deepcursive style add moje-biljeske.pdf --name ana --prepare-glyphs
.venv/bin/deepcursive render examples/zadaca.tex -o outputs/ana.pdf --style ana -v
```

`style add` reže retke, sprema stil teksta, izmjeri nagib, visinu malih slova i razmake riječi i redaka, odabere redak iz kojeg se uči rukopis za znakove formula i ispiše što stil ima, što nema i što se time dobiva. `render --style ana` sam bira izvor svakog znaka: tvoji pregledani simboli (ako ih ima) → znakovi koje Scrawler nacrta u tvom rukopisu (svaki provjeren sucem) → generički rukopis; nagib i veličinu slova uzima iz stila (osim ako zadaš `--slant` ili `--layout`). Uz `-v` ispiše koliko je znakova došlo iz kojeg izvora. `deepcursive style show ana` pokaže stanje stila.

- **Što treba instalirati:** osnovno (`./scripts/setup.sh`) za rezanje redaka, mjerenje i PDF; za znakove formula u tvom rukopisu još `./scripts/setup.sh --with-scrawler --with-model` (Scrawler i sudac TexTeller). Bez njih stil radi, a formule su generičkim rukopisom (to se ispiše, ništa se ne preskače tiho).
- **Koliko traje** (MacBook M4, MPS, uz druge procese; 34 stranice bilježaka, 783 retka): rezanje redaka i mjerenje oko 6 s; priprema 50 osnovnih znakova formula jednom 2,5–6,5 min (3–8 s po znaku, s `--prepare-glyphs` ili pri prvom renderu); prvi render dokumenta od 12 stranica još oko 6 min jer usput generira znakove kojih nema u osnovnom skupu; svaki sljedeći render iz predmemorije oko 5 s.
- **Licence:** Scrawlerove težine (i znakovi koje iz njih generiraš) smiju se koristiti samo za **nekomercijalno istraživanje**; ostaju u lokalnoj mapi `data/`. Vezani tekst (`feat/text-render`) uključit će se u isti `render --style ana` kad uđe u `main`.

Za potpunu banku svih 178 simbola bez neuronskog generatora postoji i predložak (`deepcursive template` + `deepcursive build-style`, opisano u [docs/reference.md](docs/reference.md#your-own-handwriting)).

Kroz **Claude Code** ili **Claude Desktop** (MCP) cijeli tijek ide razgovorom:

> **Korisnik:** Provjeri stanje DeepCursivea i koje stilove rukopisa imam.
> **Claude** *(poziva `stanje` i `popis_stilova`)*: Instalirana je generička banka simbola i stil `zebornito`; Scrawler i model formula dostupni su lokalno.
>
> **Korisnik:** Dodaj moj rukopis iz `biljeske.pdf` pod imenom `ana`, pa mi napiši ove bilješke u PDF na kockastom papiru i pokaži prvu stranicu.
> **Claude** *(poziva `dodaj_stil` pa `napisi`)*: Spremljen stil `ana` (izdvojeni referentni redci), generiran `outputs/mcp/biljeske.pdf` (2 str.) — prikazuje PNG pregled prve stranice izravno u razgovoru.

---

### j) Brojke, graf treninga i ograničenja

#### Čitljivost formula (isti sudac TexTeller, istih 1.000 formula iz MathWritinga) i benchmark izvan MathWritinga

| Sustav | CER na 1.000 formula (niže je bolje) | Benchmark izvan MathWritinga (više je bolje) |
| --- | ---: | ---: |
| Naš raspored + generički simboli | `0,021` | `71,8 %` |
| Naš raspored + znakovi u stilu pisca (iz jednog retka) | `0,024` | `74,4 %` |
| Neuronski model formula (M bez sintetike, zadani) | `0,029` | `49,6 %` |
| Neuronski model formula (S bez sintetike) | `0,038` | `47,7 %` |
| Ljudski rukopis (MathWriting) | `0,038` | — |

#### Napredak modela formula kroz generacije

Svi brojevi dolaze iz istih izvještaja: 1.000 formula iz MathWritinga, sudac TexTeller. Grafove je nacrtao `scripts/make_progress_charts.py` iz lokalnih izvještaja treninga i evaluacije, koji nisu u repou.

![Ista formula kroz generacije modela](docs/gallery/progress/05-isti-izraz-kroz-generacije.png)

*Ista formula s istim sjemenom kroz pet generacija modela. Sjeme je prvo od 0–9 za koje nijedan model nije dao raspadnut izlaz; ni zadnji model nije bez greške u svakom pokušaju, zato `--engine model` bira između više uzoraka.*

| Čitljivost po generaciji | Benchmark pokrivenosti |
| :---: | :---: |
| ![CER i ExpRate po generaciji modela](docs/gallery/progress/02-citljivost-po-modelu.png) | ![Benchmark pokrivenosti po sustavu](docs/gallery/progress/03-pokrivenost-benchmark.png) |
| M bez sintetike jedini je bolji od ljudskog rukopisa i po CER-u i po ExpRateu. | Raspored + znakovi u stilu pisca piše 74,4 % formula benchmarka; sami modeli 42–50 %. |

| Validacijski gubitak | Vezani tekst: čitljivost ili sličnost stila |
| :---: | :---: |
| ![Validacijski gubitak glavnih treninga](docs/gallery/progress/01-validacijski-gubitak.png) | ![Kompromis personalizacije teksta](docs/gallery/progress/04-personalizacija-teksta.png) |
| Gubici završe blizu (3,28–3,32), a CER se razlikuje i do 2,5 puta: gubitak sam ne govori koliko je rukopis čitljiv. | Što se model više dotrenira na rukopisu pisca, sličnost raste (56 % → 74 %), a čitljivost pada (99,5 % → 79 % točnih znakova). Zato je pisanje bez treniranja zadano. |

#### Graf probnih treninga neuronskog modela formula

![Krivulje gubitka i čitljivosti treninga modela formula](docs/gallery/trening-model-formula.png)

#### Ograničenja

- **Brzina:** osnovni renderer (`mathtext`) traje 1–2 s po dokumentu. `--engine model` (8 uzoraka + provjera sucem TexTeller) na CPU-u traje nekoliko sekundi po formuli, a ponovno pokretanje koristi predmemoriju u `data/cache/`. `--glyph-source scrawler` prvi put generira i sucem provjerava znakove za stil (~20–60 s), nakon čega se čitaju iz predmemorije.
- **Uređaji (CPU / MPS / CUDA):** `--engine model` zadano radi na CPU-u (`--device cpu|mps|cuda` ili `DEEPCURSIVE_FORMULA_DEVICE`); na Apple Silicon MPS-u i NVIDIA CUDA-i generiranje i Scrawler su znatno brži, dok sudac TexTeller u `.venv-eval` koristi ONNX Runtime.
- **Što još ne radi:** dugačke i složene formule u `--engine model` češće padaju na `mathtext` rezervu (najteža razina benchmarka ~22 %); slike iz `\includegraphics` crtaju se kao ručni prazni okviri s nazivom i opisom; PowerShell skripta `scripts/setup.ps1` još nije provjerena na Windows stroju.

---

## mcp-beta: Instalacija

Paket **mcp-beta** pokriva instalaciju, preuzimanje težina i stilova s Hugging Facea te lokalnu uporabu kroz Claude (MCP). Radi na macOS-u i Linuxu (Python ≥ 3.11); za Windows postoji eksperimentalna, neprovjerena skripta `scripts\setup.ps1`.

### Osnovna instalacija

```bash
git clone git@github.com:matejban/deepcursive.git && cd deepcursive
./scripts/setup.sh
.venv/bin/deepcursive render examples/primjer.md -o outputs/primjer.pdf --style zebornito --verbose
```

- Osnovni `./scripts/setup.sh` s Hugging Facea ([mbanban/deepcursive-assets](https://huggingface.co/mbanban/deepcursive-assets), fiksna revizija; bez prijave i bez `gh`) preuzima gotovu banku generičkih simbola (~1,1 MB, CC BY-NC-SA 4.0) i stil **`zebornito`** (~0,5 MB, isključuje se s `--no-zebornito`). Drugi izvor: `DEEPCURSIVE_RELEASE_URL` (mapa ili URL s arhivama).
- Svaka arhiva provjerava se prema `SHA256SUMS.txt` (bez valjanog potpisa preuzimanje staje, osim uz izričito `--no-verify`).
- Model formula (`--with-model`) skida se s Hugging Facea i treba samo pristup `huggingface.co` (bez `gh`); izvan mreže postavi `DEEPCURSIVE_HF_ENDPOINT` na mapu s `config.json` i `model.safetensors`.
- Ako `download-models` ne uspije (npr. nema pristupa `huggingface.co` ili SHA-256 ne odgovara), `setup.sh` ispiše razlog i stane — nikad tiho ne kreće skidati 2,9 GB MathWritinga. Izgradnja generičkih simbola iz javnog Google MathWritinga ide samo uz izričito `./scripts/setup.sh --from-mathwriting`.
- Skripta je idempotentna, ne traži `sudo` i ne briše postojeće datoteke u `data/`. Provjera bez izmjena: `./scripts/setup.sh --dry-run`.

### Dodatne komponente

```bash
# Neuronski model formula (M bez sintetike, ~110 MB s Hugging Facea) + sudac TexTeller (.venv-eval):
./scripts/setup.sh --with-model

# Znakovi formula u vlastitom rukopisu iz jednog retka (Scrawler-open, preuzima se s izvora):
./scripts/setup.sh --with-scrawler

# Izvoz u reMarkable .rmdoc (rmscene):
./scripts/setup.sh --with-remarkable

# Lokalni MCP poslužitelj za Claude:
./scripts/setup.sh --with-mcp
```

Sve zastavice mogu se kombinirati u jednom pozivu (npr. `./scripts/setup.sh --with-mcp --with-scrawler --with-model`).

### Prijava greške

Za prijavu problema otvori Issue pomoću predloška `.github/ISSUE_TEMPLATE/bug_report.yml` i priloži generirani PDF, cijeli ispis uz `--verbose`, OS/CPU/GPU, verziju Pythona i vrijeme izvođenja.

---

## S Claudeom (MCP)

DeepCursive radi lokalno kao MCP poslužitelj za **Claude Code** i **Claude Desktop** isključivo preko lokalnog `stdio` toka — ništa ne šalje na mrežu. Bez dodatnih modela i bez Scrawlera sve radi s generičkim rukopisom i stilom `zebornito`.

```bash
git clone git@github.com:matejban/deepcursive.git && cd deepcursive
./scripts/setup.sh --with-mcp

# Claude Code (upisuje .mcp.json u klon):
.venv/bin/deepcursive mcp-config --client claude-code --write

# Claude Desktop (spaja unos u claude_desktop_config.json uz sigurnosnu kopiju; potom ponovno pokreni Claude Desktop):
.venv/bin/deepcursive mcp-config --client claude-desktop --write
```

Bez `--write`, `deepcursive mcp-config` samo ispisuje gotovu konfiguraciju i putanju bez izmjena na disku. Na Windowsu koristi `.\scripts\setup.ps1 -WithMcp` (eksperimentalno).

Dostupni MCP alati su `napisi`, `popis_stilova`, `dodaj_stil`, `stanje_stila` i `stanje`. Potpuni opis argumenata, povratnih polja i sigurnosnog ograničenja putanja nalazi se u [docs/mcp.md](docs/mcp.md).

---

## Licence

- **Kod u ovom repozitoriju:** **MIT** ([LICENSE](LICENSE)).
- **Banka generičkih simbola i težine modela formula:** izvedene iz Google MathWritinga — **CC BY-NC-SA 4.0** (samo nekomercijalna uporaba uz navođenje izvora). Težine modela formula objavljene su na [Hugging Faceu](https://huggingface.co/mbanban/deepcursive-formula-m), ne u ovom repou.
- **Scrawler-open:** ne isporučuje se u ovom repou ni u Release arhivama; skida se s izvora naredbom `./scripts/setup.sh --with-scrawler` (kod Apache-2.0, dvojezične težine i BRUSH samo za **nekomercijalno istraživanje**).
- **Stil `zebornito`:** osobni rukopis autora (Matej Ban) s prijepisima, podijeljen uz izričito dopuštenje autora.
- **Primjeri u galeriji (`docs/gallery/`):** PDF-ovi, `.rmdoc` i slike nastali su navedenim modelima i skupovima podataka, pa i za njih vrijedi **nekomercijalna uporaba** (CC BY-NC-SA 4.0).

---

## Tehnička dokumentacija

Cijela tehnička referenca (sve CLI zastavice, tablica izgleda `airy`/`compact`, podržani Markdown i LaTeX konstrukti, predložak za vlastiti rukopis `template`/`build-style`, Python API i pokretanje testova) premještena je u [docs/reference.md](docs/reference.md).

Dodatna dokumentacija:
- [docs/mcp.md](docs/mcp.md) — MCP poslužitelj (`deepcursive mcp`, `mcp-config`, alati i sigurnost putanja)
- [docs/remarkable-format.md](docs/remarkable-format.md) — reMarkable v6 `.rm` / `.rmdoc` format
- [docs/ink-formats.md](docs/ink-formats.md) — podržani ulazni formati digitalne tinte
- [docs/eval-judges.md](docs/eval-judges.md) — prepoznavači formula i evaluacija čitljivosti
- [docs/v2-text.md](docs/v2-text.md) — vezani tekst (tehničke bilješke)
