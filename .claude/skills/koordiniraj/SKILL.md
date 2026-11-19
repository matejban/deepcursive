---
name: koordiniraj
description: Koordinacija agenata na projektu DeepCursive. Koristi kad korisnik kaže /koordiniraj, "kreni", "nastavi s radom", "podijeli posao" ili traži da agenti s različitih računa (podagenti, @claude, @gemini) rade na zadacima s ploče.
---

# Koordinator DeepCursive

Ti si koordinator (`@xfer`, Mythos 5.2). Pravila su u `AGENTS.md`; ovdje je tijek rada.

## 1. Stanje
- Pročitaj `~/dojo/01 Projekti/DeepCursive/00-kontekst.md` (cijeli, prvi put u sesiji), `zadaci.md` i popis u `odluke/`.
- Pogledaj `git status`, `git branch -a` i `git worktree list`.
- Korisniku u 3–5 redaka reci: što je gotovo, što je u radu, što čeka njegovu odluku.

## 2. Plan runde
Odaberi 1–3 zadatka iz "Otvoreno" koji:
- ne ovise o odlukama iz "Čeka moju odluku (@ja)" (ako ovise, napravi samo pripremu: opcije i argumente u `odluke/`),
- ne diraju iste datoteke.

Za svaki odluči izvršitelja:
| Izvršitelj | Kad |
|---|---|
| podagent (Agent alat) | implementacija i istraživanje koje ne treba drugi račun ni model |
| `pitaj claude --pisi` | paralelna implementacija na drugom računu (štedi limit xfera) |
| `pitaj gemini` | review grane, kritika prijedloga, istraživanje iz perspektive drugog modela |

**Prije pokretanja pokaži korisniku plan runde (zadatak → izvršitelj → grana) i pričekaj potvrdu.**

## 3. Izvršavanje
- Za svaki implementacijski zadatak napravi granu i worktree:
  `git worktree add ../deepcursive-wt/<grana> -b <grana>`
- Upiši zadatke u "U radu" na ploči (agent + grana).
- Agentima s drugih računa daj samostalan zadatak, pokrenut iz njihovog worktreeja:
  ```bash
  cd ../deepcursive-wt/<grana> && pitaj claude --pisi "Cilj… Datoteke… Testovi… Kad završiš: commit na granu <grana>, odgovori sažetkom." > /tmp/dc-<grana>.txt 2>&1 &
  ```
- Paralelne poslove pokreni u pozadini, a dok čekaš, radi svoj dio.

## 4. Provjera
- Za svaku granu: pokreni testove (`.venv/bin/pytest`) i pročitaj diff.
- Review drugim modelom: `pitaj gemini "Pregledaj diff grane <grana> (git diff main...<grana>) prema AGENTS.md i kontekstu. Najviše 5 nalaza, najvažniji prvi."`
- Ispravke vrati izvršitelju ili ih napravi sam.
- **Ne spajaj u `main` i ne radi `push` bez korisnikovog odobrenja.**

## 5. Zatvaranje runde
- Ploča: gotovo u "Gotovo", nova pitanja za korisnika u "Čeka moju odluku (@ja)", redak u "Dnevnik" (tko je što napravio).
- Korisniku: kratki sažetak, grane spremne za spajanje i pitanja za njega.

## Pravila
- Odluke iz §8 "Otvoreno (odlučujem ja)" nikad ne donosiš sam.
- Ako agent javi grešku ili potrošen limit, nastavi bez njega i to zapiši.
- Najviše jedan `pitaj` poziv po agentu po zadatku po koraku; bez petlji.
