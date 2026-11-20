# DeepCursive – upute za AI agente

Sustav koji iz markdown/LaTeX bilježaka generira bilješke rukopisom korisnika (s formulama), izlaz vektorski PDF za reMarkable.

## Prvo pročitaj
Kontekst, odluke i zadaci nisu u ovom repou, nego u Obsidian vaultu na istom računalu:

| Što | Gdje |
|---|---|
| Kontekst projekta (pročitaj cijeli prije prijedloga ili koda) | `~/dojo/01 Projekti/DeepCursive/00-kontekst.md` |
| Ploča zadataka | `~/dojo/01 Projekti/DeepCursive/zadaci.md` |
| Odluke (jedna bilješka po odluci) | `~/dojo/01 Projekti/DeepCursive/odluke/` |
| Debate agenata | `~/dojo/01 Projekti/DeepCursive/rasprave/` |
| Istraživanje (radovi, datasetovi, alati) | `~/dojo/01 Projekti/DeepCursive/istrazivanje/` |

Bilješke piši na hrvatskom, u Obsidian sintaksi (`[[poveznice]]`, YAML svojstva). Kod, komentari u kodu i commit poruke na engleskom (projekt će biti open source).

## Uloge
- **Koordinator: `@xfer`** (Claude, xfer račun, model `claude-mythos-5-2`). Dijeli posao, vodi ploču, pregledava rezultate i spaja ih.
- **Izvršitelji:**
  - podagenti koordinatora (`@xfer-sub`, alat Agent unutar sesije koordinatora),
  - `@claude` (osobni Claude račun) i `@gemini` (Antigravity CLI), pozivaju se naredbom `pitaj`.
- **`@ja` (Matej) donosi konačne odluke.** Agenti pripremaju opcije i argumente, ali ništa iz "Otvoreno (odlučujem ja)" u §8 ne odlučuju sami.

## Pozivanje agenata s drugih računa
```bash
pitaj gemini "zadatak"           # samo čita i odgovara
pitaj claude --pisi "zadatak"    # smije mijenjati datoteke
```
- `pitaj` radi u trenutnoj mapi, pa ga pokreni iz korijena repoa.
- Pozvani agent ne vidi tvoj razgovor. U zadatak napiši cilj, točne putanje, granu i oblik odgovora.
- Pozvani agent ne može dalje delegirati (to blokira `pitaj`).
- Pazi na limite pretplata: ne pokreći agente u petlji i koristi podagente kad ne treba drugi račun ili drugi model.

## Git i kod
- Svaki zadatak radi se na svojoj grani (`feat/…`, `fix/…`), nikad direktno na `main`.
- Dva agenta nikad ne rade na istoj grani ni u istim datotekama u isto vrijeme. Za paralelni rad koristi `git worktree` (npr. `../deepcursive-wt/<grana>`).
- **Testovi su sudac.** Svaka promjena ima testove (`pytest`). Ne spajaj granu na kojoj testovi padaju.
- **Review:** granu jednog agenta pregledava drugi agent (po mogućnosti drugi model, npr. `@gemini`) prije spajanja u `main`.
- **Spajanje u `main`** (stalno odobrenje, @ja, 20. 11. 2026.): koordinator smije spojiti granu kad testovi prolaze s datasetom i bez njega (`DEEPCURSIVE_DATA=/nonexistent`) i kad ju je pregledao drugi model. Prije zahvata napravi sigurnosnu granu `backup/…`.
- **`git push` na `origin`** (stalno odobrenje, @ja, 20. 11. 2026.) vrijedi dok je repo `matejban/deepcursive` privatan. Prije svakog pusha provjeri vidljivost (`gh repo view --json visibility`); ako je repo javan, stani i pitaj Mateja. `data/` i `outputs/` nikad ne idu na `origin`.
- **Samo uz Mateja:** brisanje podataka, kupnja (npr. Colab krediti), registracije za skupove podataka, objava repoa kao javnog, `git reset --hard` i prepisivanje povijesti na `origin`.
- Python: virtualno okruženje u `.venv/` u korijenu repoa (u `.gitignore`). Homebrew ima Python 3.11, 3.14 i 3.15; uzmi najnoviji koji podržavaju potrebne biblioteke (PyTorch zna kasniti za najnovijim Pythonom).

## Podaci
- `data/` je u `.gitignore` i nikad ne ide u repo.
- `data/raw/tinf.pdf`: Matejev reMarkable export bilježaka iz Teorije informacije (48 str.). Agenti ga smiju čitati i obrađivati; sirova datoteka i sve iz `data/` ne idu u git ni izvan računala. Sve izvedeno iz nje sprema se u `data/tinf/`. Style pack iz Matejevih poteza smije se objaviti (@ja, 20. 11. 2026.).
- `data/dokumenti/`: osobni dokumenti za probu (npr. `mmi-dz1.tex`). Smiju se čitati i renderirati, ne commitati ni objavljivati.
- MathWriting (~2,9 GB, CC BY-NC-SA 4.0) skida se skriptom u `data/`. Kod je pod MIT licencom; style pack i težine izvedeni iz MathWritinga nose CC BY-NC-SA 4.0, ne MIT (§6a konteksta).
- Javni skupovi bez registracije (npr. CROHME sa Zenoda, Detexify) smiju se skinuti u `data/` bez pitanja. Skupovi koji traže registraciju (npr. IAM-OnDB) samo uz Mateja.

## Dizajn i review (EGM)
Instaliran je plugin Elephant-Goldfish Model (Claude oba računa i `agy`). Njegove skillove (`/egm:egm-brainstorm`, `/egm:egm-draft`, `/egm:egm-review`, `/egm:egm-review-loop`, `/egm:egm-drift-report`…) pokreće samo Matej. Ti ih ne možeš sam pozvati, ali ih predloži kad imaju smisla: prije većeg modula (brainstorm → draft → review) i za review dokumenata. Dizajn dokumenti modula idu u `docs/designs/` u repou.

**Obavezno:** prije svake veće odluke (arhitektura, eval, format podataka, API) i prije pokretanja dugog treninga stani i predloži Mateju `/egm:egm-review <dokument odluke>`, uz popis datoteka koje treba dati kao kontekst. **Ne pokreći dugi trening dok review nije riješen** (`/egm:egm-resolve`). Dok čekaš, smiješ raditi na stvarima koje ne ovise o toj odluci (npr. brzi PoC, priprema podataka). Ishod reviewa zapiši u bilješku odluke (odjeljak "Review").

**Puni trening modela formula** (stalno odobrenje, @ja, 20. 11. 2026.): na M4 smije krenuti bez novog pitanja ako probni trening (pilot) ispuni sve uvjete iz prihvaćene odluke o arhitekturi. Ako ijedan uvjet nije ispunjen, trening ne kreće i ishod ide Mateju na ploču. Na računalu radi najviše jedan težak proces istodobno.

## Kontinuirano poboljšavanje (/goal)
Matej može postaviti cilj ugrađenom naredbom `/goal <uvjet>`. Nakon svakog koraka zaseban provjeravač ocjenjuje je li uvjet ispunjen, a ti nastavljaš raditi dok ne bude. Uvjet se uvijek veže uz evaluaciju, npr.:

```
/goal `.venv/bin/python scripts/eval.py eval/docs/<dokument>.md` završi s kodom 0 (sve metrike iznad pragova iz eval/targets.yaml) i svi testovi prolaze
```

Pravila dok je cilj aktivan:
- **Nikad ne mijenjaj ono čime se mjeri**: `eval/targets.yaml`, referentne dokumente u `eval/docs/`, `scripts/eval.py` i postojeće testove. Ako misliš da je metrika ili prag pogrešan, stani i pitaj Mateja.
- Ne "optimiziraj za metriku" na štetu stvarnog cilja (npr. hardkodiranje izlaza za referentni dokument). Rezultat mora vrijediti i za dokumente koje evaluacija ne vidi.
- Nakon svake iteracije dodaj redak u `~/dojo/01 Projekti/DeepCursive/istrazivanje/goal-log.md`: što si promijenio i koje su metrike prije/poslije.
- Ako tri iteracije zaredom ne donesu napredak, stani i predloži Mateju drugi pristup umjesto da nastaviš nasumično.

## Ploča i odluke
- Prije rada pogledaj `zadaci.md`. Kad preuzmeš zadatak, premjesti ga u "U radu" s oznakom `@agent` i granom. Kad završiš, u "Gotovo" i redak u "Dnevnik".
- Veće odluke: debata predlagač/kritičar (npr. `@xfer` predlaže, `@gemini` kritizira, 2–4 kruga). Zapis ide u `rasprave/`, a prijedlog odluke u `odluke/` sa statusom `prijedlog`. Status `prihvaćeno` postavlja samo Matej.
- Sve što treba Matej (odluka, ispunjavanje predloška, izvoz s reMarkablea) dodaj pod "Čeka moju odluku (@ja)".
