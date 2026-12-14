(() => {
  const I18N = {
    hr: {
      "nav.how": "Kako radi",
      "nav.gallery": "Primjeri",
      "nav.mcp": "MCP setup",
      "nav.tools": "MCP alati",
      "nav.custom": "Tvoj rukopis",
      "nav.licenses": "Licence",
      "common.copy": "Kopiraj",
      "common.copied": "Kopirano ✓",
      "hero.eyebrow": "Open-source vektorski rukopis · Lokalni MCP (stdio)",
      "hero.title": "Markdown i LaTeX u <em>tvoj rukopis</em> — izravno iz chata.",
      "hero.lead":
        "DeepCursive pretvara Markdown i LaTeX bilješke s matematičkim formulama, tablicama i skicama u čisti vektorski PDF (samo potezi olovke, bez fontova i slika) ili uredivu reMarkable <code>.rmdoc</code> bilježnicu. Spoji ga lokalno kao MCP na Claude Desktop ili Claude Code.",
      "hero.ctaMcp": "Postavi MCP za 2 minute ↓",
      "hero.ctaGithub": "GitHub repozitorij ↗",
      "hero.pill1": "Čisti vektorski potezi",
      "hero.pill2": "LaTeX formule + č ć š ž đ",
      "hero.pill3": "Bajt-identičan uz --seed",
      "hero.pill4": "100 % lokalno, bez clouda",
      "hero.quickLabel": "Brzi početak (macOS / Linux)",
      "hero.tabMmi": "MMI DZ2 (10 str.)",
      "hero.tabZebornito": "zebornito",
      "hero.tabZadaca": "Tablica & align",
      "hero.tabCursive": "Vezani tekst",
      "hero.tabGrid": "Kockice (--grid)",
      "hero.capMmi": "Prava FER zadaća (MMI DZ2, str. 4) — ručno crtani graf, formule i crvena tinta",
      "hero.capZebornito": "Vlasnikov rukopis zebornito — Markdown s formulama i dijakriticima",
      "hero.capZadaca": "LaTeX zadaća (str. 3) — ručno crtana tablica i align jednadžbe",
      "hero.capCursive": "Vezani tekst (--text-engine model) s formulama na istoj stranici",
      "hero.capGrid": "Prozračni izgled na reMarkable kockastom papiru (52 px)",
      "hero.openPdf": "Otvori PDF ↗",
      "how.kicker": "Modularna arhitektura",
      "how.title": "Nije font ni \"rukopisna slika\" — nego pravi potezi olovke",
      "how.lead":
        "Umjesto jedne nepredvidive mreže koja halucinira formule, DeepCursive spaja deterministički raspored stranice s osobnim simbolima, neuronskim modelom formula i modelom vezanog teksta.",
      "how.s1Title": "Markdown, LaTeX ili razgovor s AI-jem",
      "how.s1Body":
        "Upiši bilješke s naslovima, listama, fusnotama, <code>align</code>/<code>tabular</code> tablicama, <code>*.sketch.json</code> grafovima i hrvatskim dijakriticima — ili reci Claudeu da ih napiše i izravno pozove MCP alat <code>napisi</code>.",
      "how.s2Title": "Formule s provjerom + tvoj rukopis",
      "how.s2Body":
        "Formule se slažu deterministički s tvojim simbolima (ili generičkom bankom iz MathWritinga / Scrawlerom) uz opcijski neuronski model <code>M</code> i provjeru čitljivosti sucem, pa sadržajne greške ne prolaze tiho.",
      "how.s3Title": "Vektorski PDF i uredivi .rmdoc",
      "how.s3Body":
        "Izlaz su čiste vektorske krivulje poravnate na reMarkable kockice (52 px) s prirodnim nagibom i mikro-varijacijama. Isti ulaz i isto sjeme (<code>--seed</code>) uvijek daju bajt-identičan PDF.",
      "gallery.kicker": "Stvarni izlazi iz repozitorija",
      "gallery.title": "Pogledaj kako stranice izgledaju izbliza",
      "gallery.lead":
        "Klikni bilo koju stranicu za uvećanje ili otvori izvorni vektorski PDF / reMarkable bilježnicu.",
      "gallery.hwBadge": "Istaknuti primjer · Prava zadaća s FER-a",
      "gallery.hwTitle": "MMI — Druga domaća zadaća (10 stranica)",
      "gallery.hwDesc":
        "Cijela domaća zadaća iz Matematičkog modeliranja u inženjerstvu napisana autorovim rukopisom: asimptotski razvoj rubnih slojeva, 1D jednadžba topline, Newtonovo hlađenje, ručno crtani grafovi u crvenoj i crnoj tinti, uokvireni rezultati i ručno crtana tablica na kockastom papiru.",
      "gallery.hwOpen": "Otvori cijelu zadaću (10 str. PDF) ↗",
      "gallery.hwDownload": "Preuzmi PDF ↓",
      "gallery.hwP1": "1. zadatak i rubni sloj",
      "gallery.hwP4": "Ručno crtani graf + PDE",
      "gallery.hwP5": "Difuzija topline (graf)",
      "gallery.hwP8": "Tablica i parametri",
      "gallery.g1Title": "Osobni rukopis (zebornito)",
      "gallery.g1Body":
        "Uključen u osnovni setup.sh — radi odmah bez treniranja, uključujući č ć š ž đ i formule.",
      "gallery.g2Title": "LaTeX zadaća: tablice i align",
      "gallery.g2Body":
        "Cijela zadaća od 14 stranica s ručno crtanim tablicama, numeriranim jednadžbama, makroima i fusnotama.",
      "gallery.g3Title": "Vezani tekst (--text-engine model)",
      "gallery.g3Body":
        "Povezani kurziv iz jednog referentnog retka pisca uz strogu provjeru čitljivosti i automatsku rezervu.",
      "gallery.g4Title": "Prozračni izgled + kockice",
      "gallery.g4Body":
        "Poravnato na reMarkable mrežu (airy / compact, podesiv nagib --slant i --grid).",
      "gallery.g5Title": "Usporedba motora formula",
      "gallery.g5Body":
        "Generička banka, Scrawlerovi znakovi u stilu pisca iz jednog retka i neuronski model M.",
      "gallery.g6Title": "Uredivi reMarkable .rmdoc",
      "gallery.g6Body":
        "Izvezi izravno kao reMarkable bilježnicu u kojoj na tabletu možeš brisati, pomicati i dopisivati poteze.",
      "mcp.kicker": "Vodič korak po korak",
      "mcp.title": "Kako postaviti DeepCursive MCP poslužitelj",
      "mcp.lead":
        "Odaberi svoj operativni sustav, MCP klijent i željene dodatke — naredbe ispod ažuriraju se automatski. Osnovni paketi stilova (~1,6 MB podataka, plus Python .venv) rade odmah bez GPU-a i bez prijave na Hugging Face.",
      "mcp.osLabel": "1. Operativni sustav",
      "mcp.clientLabel": "2. MCP klijent",
      "mcp.addonsLabel": "3. Komponente za instalaciju",
      "mcp.addonBase": "Obavezno: MCP poslužitelj + generički stil + zebornito (~1,6 MB stilova)",
      "mcp.addonScrawler": "Vezani tekst + osobni znakovi formula iz jednog retka",
      "mcp.addonModel": "Neuronski model formula M (~110 MB) + sudac TexTeller",
      "mcp.addonRm": "Izvoz u uredivi reMarkable .rmdoc (rmscene)",
      "mcp.step1Title": "Kloniraj repozitorij i pokreni instalaciju",
      "mcp.step1Desc":
        "Skripta stvara lokalni .venv, instalira paket i preuzima provjerene stilove (SHA-256) bez potrebe za sudo ili prijavom. Zahtijeva Python 3.11+ i git.",
      "mcp.step2Title": "Spoji MCP u klijent",
      "mcp.step3Title": "Isprobaj odmah u chatu",
      "mcp.step3Desc":
        "Ponovno pokreni Claude Desktop (ili otvori novu sesiju u Claude Codeu) i zalijepi jedan od ovih upita. Claude će pozvati lokalni MCP i vratiti gotov PDF + pregled prve stranice u razgovoru.",
      "mcp.prompt1Tag": "Provjera instalacije",
      "mcp.prompt1Text": "„Provjeri stanje DeepCursive MCP-a i izlistaj dostupne stilove rukopisa.”",
      "mcp.prompt2Tag": "Prvi rukopisni PDF",
      "mcp.prompt2Text":
        "„Napiši kratki šalabahter iz Shannonove entropije s formulama i pretvori ga u PDF stilom zebornito na kockastom papiru.”",
      "tools.kicker": "Što AI dobiva na raspolaganje",
      "tools.title": "5 lokalnih MCP alata",
      "tools.lead":
        "Svi alati rade nad istim kodom kao CLI i vraćaju strukturirane sažetke, upozorenja i pregled prve stranice.",
      "tools.badgeMain": "Glavni alat · vraća PDF/.rmdoc + PNG pregled",
      "tools.badgeStyle": "Novi pisac",
      "tools.badgeRead": "Pregled",
      "tools.badgeDiag": "Dijagnostika",
      "tools.noArgs": "bez argumenata",
      "tools.t1Desc":
        "Pretvara Markdown ili LaTeX tekst (dokument) ili postojeću datoteku (putanja) u vektorski PDF ili reMarkable .rmdoc. U chat vraća sliku prve stranice, putanju do datoteke, broj poteza i sva --strict upozorenja.",
      "tools.t2Desc":
        "Stvara osobni profil rukopisa iz tvojih bilješki (reMarkable PDF, .rm, .rmdoc, InkML, Xournal++ .xopp) ili jednog uzornog retka.",
      "tools.t3Desc":
        "Izlistava sve instalirane stilove pod DEEPCURSIVE_DATA/styles/ (generičke, zebornito i tvoje osobne stilove s brojem simbola i redaka).",
      "tools.t4Desc":
        "Provjerava detalje konkretnog stila: banku simbola, izrezane retke i napredak pozadinskog generiranja Scrawlerovih znakova formula.",
      "tools.t5Desc":
        "Prikazuje verziju, putanju podataka, instalirane modele (model formula, sudac, Scrawler, reMarkable) i točnu setup.sh naredbu za sve što nedostaje.",
      "privacy.p1Title": "100 % lokalni stdio",
      "privacy.p1Body":
        "MCP ne otvara mrežne portove i nikad ne šalje tvoje bilješke, poteze ni PDF-ove izvan računala.",
      "privacy.p2Title": "Sandbox putanja",
      "privacy.p2Body":
        "Čita samo iz dopuštenih mapa (--allow-dir) i piše isključivo u outputs/mcp/; odbija .., simlinkove izvan korijena, .git i src/.",
      "privacy.p3Title": "Ugrađeni Claude Code skill",
      "privacy.p3Body":
        "Repozitorij uključuje skill /napisi-rukom koji automatski bira MCP alat ili lokalni CLI kad zatražiš rukopisne bilješke.",
      "custom.kicker": "Personalizacija",
      "custom.title": "Dodaj vlastiti rukopis u jednoj naredbi",
      "custom.lead":
        "Imaš već stare bilješke s tableta ili želiš ispuniti brzi predložak simbola? Oba puta stvaraju isti stil spreman za CLI i MCP.",
      "custom.m1Title": "A) Iz postojećih bilješki (preporučeno)",
      "custom.m1Body":
        "Podržava vektorski izvoz s reMarkablea (.pdf, .rm, .rmdoc), InkML (.inkml) i Xournal++ (.xopp). Ista stvar radi i iz chata preko MCP alata dodaj_stil.",
      "custom.m2Title": "B) Ispuni predložak simbola na tabletu",
      "custom.m2Body":
        "Generiraj prazni PDF predložak prilagođen reMarkable ekranu, ispuni ćelije svojim simbolima i izvezi PDF natrag — DeepCursive automatski izrezuje i normalizira sve varijante.",
      "lic.kicker": "Otvoreni kod i transparentne licence",
      "lic.title": "Što je pod kojom licencom",
      "lic.lead":
        "Kod repozitorija je MIT, dok modeli i generički simboli nasljeđuju nekomercijalne licence izvornih istraživačkih skupova podataka i preuzimaju se zasebno.",
      "lic.l1Title": "DeepCursive kod",
      "lic.l1Body": "Parseri, raspored, renderer, MCP poslužitelj, CLI, skice i testovi u repozitoriju.",
      "lic.l2Title": "Generički simboli, model M i galerija",
      "lic.l2Body": "Izvedeno iz Google MathWritinga (uključujući PDF/.rmdoc/PNG primjere u galeriji na ovoj stranici) — samo nekomercijalna uporaba. Težine na Hugging Faceu.",
      "lic.ncResearch": "Nekomercijalno istraživanje",
      "lic.l3Title": "Scrawler-open težine",
      "lic.l3Body": "Preuzima se s izvora uz --with-scrawler (kod Apache-2.0, težine/BRUSH nekomercijalno).",
      "lic.authorTag": "Dopuštenje autora",
      "lic.l4Title": "Stil zebornito",
      "lic.l4Body": "Osobni rukopis autora projekta, podijeljen uz izričito dopuštenje za korištenje.",
      "footer.by": "studentski projekt s FER-a",
    },
    en: {
      "nav.how": "How it works",
      "nav.gallery": "Examples",
      "nav.mcp": "MCP Setup",
      "nav.tools": "MCP Tools",
      "nav.custom": "Your handwriting",
      "nav.licenses": "Licenses",
      "common.copy": "Copy",
      "common.copied": "Copied ✓",
      "hero.eyebrow": "Open-source vector handwriting · Local MCP (stdio)",
      "hero.title": "Markdown & LaTeX in <em>your handwriting</em> — straight from chat.",
      "hero.lead":
        "DeepCursive turns Markdown and LaTeX notes with math formulas, tables, and plots into pure vector PDFs (pen strokes only, zero fonts or rasters) or editable reMarkable <code>.rmdoc</code> notebooks. Connect it locally via MCP to Claude Desktop or Claude Code.",
      "hero.ctaMcp": "Set up MCP in 2 minutes ↓",
      "hero.ctaGithub": "GitHub repository ↗",
      "hero.pill1": "Pure vector pen strokes",
      "hero.pill2": "LaTeX math + č ć š ž đ",
      "hero.pill3": "Byte-identical with --seed",
      "hero.pill4": "100% local, zero cloud",
      "hero.quickLabel": "Quick start (macOS / Linux)",
      "hero.tabMmi": "MMI HW2 (10 pp.)",
      "hero.tabZebornito": "zebornito",
      "hero.tabZadaca": "Tables & align",
      "hero.tabCursive": "Cursive text",
      "hero.tabGrid": "Grid (--grid)",
      "hero.capMmi": "Real FER university homework (MMI HW2, p. 4) — hand-drawn plot, PDEs & red ink",
      "hero.capZebornito": "Owner handwriting zebornito — Markdown with formulas and diacritics",
      "hero.capZadaca": "LaTeX homework (p. 3) — hand-drawn table and aligned equations",
      "hero.capCursive": "Connected cursive (--text-engine model) mixed with formulas",
      "hero.capGrid": "Airy layout aligned to the reMarkable 52 px squared grid",
      "hero.openPdf": "Open PDF ↗",
      "how.kicker": "Modular architecture",
      "how.title": "Not a font or raster image — real vector pen strokes",
      "how.lead":
        "Instead of a single brittle end-to-end model that hallucinates math, DeepCursive combines deterministic page layout with personal symbols, a neural formula model, and connected cursive text.",
      "how.s1Title": "Markdown, LaTeX, or AI chat",
      "how.s1Body":
        "Write notes with headings, lists, footnotes, <code>align</code>/<code>tabular</code> blocks, <code>*.sketch.json</code> plots, and Croatian diacritics — or ask Claude to draft them and call the <code>napisi</code> MCP tool directly.",
      "how.s2Title": "Judge-verified formulas + your style",
      "how.s2Body":
        "Formulas use deterministic layout with your own symbols (or the generic MathWriting bank / Scrawler) plus optional neural model <code>M</code> verified by a formula recognizer, preventing silent math errors.",
      "how.s3Title": "Vector PDF & editable .rmdoc",
      "how.s3Body":
        "Outputs crisp vector strokes aligned to reMarkable squares (52 px) with natural slant and micro-jitter. The same input and <code>--seed</code> always produce a byte-identical PDF.",
      "gallery.kicker": "Real outputs from the repo",
      "gallery.title": "Inspect rendered pages up close",
      "gallery.lead":
        "Click any page to zoom in, or open the original vector PDF / reMarkable notebook directly.",
      "gallery.hwBadge": "Featured example · Real FER university homework",
      "gallery.hwTitle": "MMI — Homework 2 (10 pages, full vector PDF)",
      "gallery.hwDesc":
        "A complete 10-page Mathematical Modeling in Engineering assignment rendered in the author's handwriting: matched asymptotic boundary layers, 1D heat equation, Newton's law of cooling, red-and-black hand-drawn plots, boxed results, and a hand-drawn table on squared paper.",
      "gallery.hwOpen": "Open full homework (10 pp. PDF) ↗",
      "gallery.hwDownload": "Download PDF ↓",
      "gallery.hwP1": "Problem 1 & boundary layer",
      "gallery.hwP4": "Hand-drawn plot + PDE",
      "gallery.hwP5": "Heat diffusion plot",
      "gallery.hwP8": "Table & parameters",
      "gallery.g1Title": "Personal style (zebornito)",
      "gallery.g1Body":
        "Bundled with default setup.sh — works immediately with no training, including č ć š ž đ and math.",
      "gallery.g2Title": "LaTeX homework: tables & align",
      "gallery.g2Body":
        "Full 14-page LaTeX assignment with hand-drawn tables, numbered equations, custom macros, and footnotes.",
      "gallery.g3Title": "Connected cursive (--text-engine model)",
      "gallery.g3Body":
        "Connected cursive conditioned on a single reference line with strict legibility verification and fallback.",
      "gallery.g4Title": "Airy layout + squared grid",
      "gallery.g4Body":
        "Aligned to the reMarkable grid (airy / compact presets, configurable --slant and --grid).",
      "gallery.g5Title": "Formula engine comparison",
      "gallery.g5Body":
        "Generic symbol bank, Scrawler one-line writer glyphs, and the neural formula model M.",
      "gallery.g6Title": "Editable reMarkable .rmdoc",
      "gallery.g6Body":
        "Export straight to a reMarkable notebook where every stroke can be erased, moved, or annotated on tablet.",
      "mcp.kicker": "Step-by-step guide",
      "mcp.title": "How to set up the DeepCursive MCP server",
      "mcp.lead":
        "Pick your OS, MCP client, and optional add-ons — all commands below update live. The default style packs (~1.6 MB data download, plus Python .venv) run immediately on CPU without GPU or Hugging Face login.",
      "mcp.osLabel": "1. Operating system",
      "mcp.clientLabel": "2. MCP client",
      "mcp.addonsLabel": "3. Optional components",
      "mcp.addonBase": "Included: MCP server + generic style + zebornito (~1.6 MB packs)",
      "mcp.addonScrawler": "Connected cursive + one-line personal formula glyphs",
      "mcp.addonModel": "Neural formula model M (~110 MB) + TexTeller judge",
      "mcp.addonRm": "Editable reMarkable .rmdoc export (rmscene)",
      "mcp.step1Title": "Clone the repository and run setup",
      "mcp.step1Desc":
        "Creates an isolated .venv, installs DeepCursive, and downloads SHA-256-verified style packs with no sudo or login required. Needs Python 3.11+ and git.",
      "mcp.step2Title": "Connect the MCP server to your client",
      "mcp.step3Title": "Try it right in chat",
      "mcp.step3Desc":
        "Restart Claude Desktop (or start a new Claude Code session) and paste either prompt. Claude calls the local MCP server and returns the PDF path plus a page-1 preview image right in chat.",
      "mcp.prompt1Tag": "Check installation",
      "mcp.prompt1Text": "“Check DeepCursive MCP status and list all available handwriting styles.”",
      "mcp.prompt2Tag": "First handwritten PDF",
      "mcp.prompt2Text":
        "“Write a short Shannon entropy cheat sheet with formulas and render it as a PDF in style zebornito on squared paper.”",
      "tools.kicker": "Exposed to your AI assistant",
      "tools.title": "5 local MCP tools",
      "tools.lead":
        "Every tool uses the exact same code path as the CLI and returns structured summaries, warnings, and page previews.",
      "tools.badgeMain": "Primary tool · returns PDF/.rmdoc + PNG preview",
      "tools.badgeStyle": "New writer",
      "tools.badgeRead": "Inspect",
      "tools.badgeDiag": "Diagnostics",
      "tools.noArgs": "no arguments",
      "tools.t1Desc":
        "Renders inline Markdown/LaTeX (dokument) or an existing file (putanja) into a vector PDF or reMarkable .rmdoc. Returns a page-1 PNG preview in chat, file path, stroke count, and any --strict warnings.",
      "tools.t2Desc":
        "Creates a personal handwriting profile from existing notes (reMarkable PDF, .rm, .rmdoc, InkML, Xournal++ .xopp) or a single sample line.",
      "tools.t3Desc":
        "Lists all installed handwriting styles under DEEPCURSIVE_DATA/styles/ (generic, zebornito, and your custom styles with symbol/line counts).",
      "tools.t4Desc":
        "Reports status for a specific style: symbol bank counts, cut lines, and background Scrawler glyph generation progress.",
      "tools.t5Desc":
        "Reports version, data directory, installed components (formula model, judge, Scrawler, reMarkable), and exact setup.sh commands for anything missing.",
      "privacy.p1Title": "100% local stdio",
      "privacy.p1Body":
        "The MCP server opens no network sockets and never sends your notes, strokes, or PDFs off your machine.",
      "privacy.p2Title": "Sandboxed paths",
      "privacy.p2Body":
        "Reads only from allowed directories (--allow-dir) and writes strictly inside outputs/mcp/; rejects .., escaping symlinks, .git, and src/.",
      "privacy.p3Title": "Built-in Claude Code skill",
      "privacy.p3Body":
        "The repo ships with the /napisi-rukom skill so Claude Code automatically invokes MCP or CLI whenever you ask for handwritten notes.",
      "custom.kicker": "Personalization",
      "custom.title": "Add your own handwriting in one command",
      "custom.lead":
        "Use existing tablet notes or fill out a symbol template — both produce the exact same style ready for CLI and MCP.",
      "custom.m1Title": "A) From existing notes (recommended)",
      "custom.m1Body":
        "Supports vector reMarkable exports (.pdf, .rm, .rmdoc), InkML (.inkml), and Xournal++ (.xopp). Works directly from chat too via the dodaj_stil MCP tool.",
      "custom.m2Title": "B) Fill out a symbol template on your tablet",
      "custom.m2Body":
        "Generate a blank PDF template sized for reMarkable, fill each cell naturally, and export back — DeepCursive extracts and normalizes all variants automatically.",
      "lic.kicker": "Open source & clear licensing",
      "lic.title": "Licensing breakdown",
      "lic.lead":
        "Repository code is MIT, while models and generic symbol packs inherit the non-commercial research licenses of their source datasets and download separately.",
      "lic.l1Title": "DeepCursive code",
      "lic.l1Body": "Parsers, layout engine, renderer, MCP server, CLI, hand sketches, and tests in this repo.",
      "lic.l2Title": "Generic symbols, model M & gallery",
      "lic.l2Body": "Derived from Google MathWriting (including the PDF/.rmdoc/PNG gallery samples served on this page) — non-commercial use only. Weights on Hugging Face.",
      "lic.ncResearch": "Non-commercial research",
      "lic.l3Title": "Scrawler-open weights",
      "lic.l3Body": "Fetched from upstream via --with-scrawler (code Apache-2.0, weights/BRUSH non-commercial).",
      "lic.authorTag": "Author permission",
      "lic.l4Title": "zebornito style",
      "lic.l4Body": "Personal handwriting of the project author, shared with explicit permission.",
      "footer.by": "a student project from FER (Zagreb)",
    },
  };

  const PREVIEWS = {
    "mmi-dz2": {
      img: "/showcase/mmi-dz2-p4.png",
      pdf: "/showcase/mmi-dz2.pdf",
      capKey: "hero.capMmi",
    },
    zebornito: {
      img: "/gallery/primjer-zebornito-p1.png",
      pdf: "/gallery/primjer-zebornito.pdf",
      capKey: "hero.capZebornito",
    },
    zadaca: {
      img: "/gallery/zadaca-tex-p3.png",
      pdf: "/gallery/zadaca-tex.pdf",
      capKey: "hero.capZadaca",
    },
    cursive: {
      img: "/gallery/vezani-tekst-primjer-p2.png",
      pdf: "/gallery/vezani-tekst-primjer.pdf",
      capKey: "hero.capCursive",
    },
    grid: {
      img: "/gallery/izgled-airy-grid-p1.png",
      pdf: "/gallery/izgled-airy-grid.pdf",
      capKey: "hero.capGrid",
    },
  };

  const state = {
    lang: (typeof localStorage !== "undefined" && localStorage.getItem("dc_lang")) || "hr",
    os: "unix",
    client: "claude-desktop",
    preview: "mmi-dz2",
  };
  if (!I18N[state.lang]) state.lang = "hr";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.hr[key] || key;
  }

  function applyLanguage() {
    document.documentElement.lang = state.lang;
    $$("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    $$("[data-i18n-html]").forEach((el) => {
      const key = el.getAttribute("data-i18n-html");
      if (key) el.innerHTML = t(key);
    });
    $$(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === state.lang);
    });
    updatePreview();
    updateSetup();
  }

  function updatePreview() {
    const item = PREVIEWS[state.preview] || PREVIEWS.zebornito;
    const img = $("#hero-img");
    const cap = $("#hero-caption");
    const pdf = $("#hero-pdf");
    if (img) {
      img.src = item.img;
      img.alt = t(item.capKey);
    }
    if (cap) cap.textContent = t(item.capKey);
    if (pdf) pdf.href = item.pdf;
    $$(".preview-tab").forEach((tab) => {
      const on = tab.dataset.preview === state.preview;
      tab.classList.toggle("active", on);
      tab.setAttribute("aria-selected", on ? "true" : "false");
    });
  }

  function updateSetup() {
    const isWin = state.os === "windows";
    const withScrawler = $("#opt-scrawler")?.checked || false;
    const withModel = $("#opt-model")?.checked || false;
    const withRm = $("#opt-remarkable")?.checked || false;

    const step1Shell = $("#step1-shell");
    const step1Code = $("#step1-code");
    const step1Note = $("#step1-note");

    if (isWin) {
      const flags = ["-WithMcp"];
      if (withScrawler) flags.push("-WithScrawler");
      if (withModel) flags.push("-WithModel");
      if (withRm) flags.push("-WithRemarkable");
      step1Shell.textContent = "PowerShell (Windows)";
      step1Code.textContent =
        `git clone https://github.com/matejban/deepcursive.git\n` +
        `cd deepcursive\n` +
        `.\\scripts\\setup.ps1 ${flags.join(" ")}`;
      step1Note.textContent =
        state.lang === "hr"
          ? "Napomena: setup.ps1 je eksperimentalan (napisan bez testiranja na Windows stroju). Provjera bez izmjena: .\\scripts\\setup.ps1 -WithMcp -DryRun."
          : "Note: setup.ps1 is experimental (not yet tested on a native Windows host). Dry-run preview: .\\scripts\\setup.ps1 -WithMcp -DryRun.";
    } else {
      const flags = ["--with-mcp"];
      if (withScrawler) flags.push("--with-scrawler");
      if (withModel) flags.push("--with-model");
      if (withRm) flags.push("--with-remarkable");
      step1Shell.textContent = "bash / zsh (macOS / Linux)";
      step1Code.textContent =
        `git clone https://github.com/matejban/deepcursive.git && cd deepcursive\n` +
        `./scripts/setup.sh ${flags.join(" ")}`;
      step1Note.textContent =
        state.lang === "hr"
          ? "Savjet: dodaj --dry-run za pregled što će se skinuti prije instalacije. Skripta je idempotentna i možeš kasnije dodati nove zastavice."
          : "Tip: pass --dry-run to preview downloads first. The script is idempotent so you can add optional flags anytime later.";
    }

    const bin = isWin ? ".venv\\Scripts\\deepcursive.exe" : ".venv/bin/deepcursive";
    const step2Title = $("#step2-title");
    const step2Desc = $("#step2-desc");
    const step2Label = $("#step2-label");
    const step2Code = $("#step2-code");
    const step2Note = $("#step2-note");

    if (state.client === "claude-desktop") {
      step2Title.textContent =
        state.lang === "hr"
          ? "Spoji u Claude Desktop (automatski, uz sigurnosnu kopiju)"
          : "Register in Claude Desktop (automatic, with backup)";
      step2Desc.textContent =
        state.lang === "hr"
          ? "Naredba spaja samo unos mcpServers.deepcursive u claude_desktop_config.json i čuva sve postojeće MCP poslužitelje. Bez --write samo ispisuje JSON."
          : "Merges only mcpServers.deepcursive into claude_desktop_config.json while preserving all other servers. Omit --write to preview without modifying disk.";
      step2Label.textContent = isWin ? "PowerShell" : "bash / zsh";
      step2Code.textContent =
        `# ${state.lang === "hr" ? "Pregled bez izmjena:" : "Preview only (no edits):"}\n` +
        `${bin} mcp-config --client claude-desktop\n\n` +
        `# ${state.lang === "hr" ? "Upis u konfiguraciju (prvo stvara .bak kopiju):" : "Write config (creates a timestamped .bak first):"}\n` +
        `${bin} mcp-config --client claude-desktop --write`;
      step2Note.textContent = isWin
        ? state.lang === "hr"
          ? "Lokacija na Windowsu: %APPDATA%\\Claude\\claude_desktop_config.json. Nakon upisa ponovno pokreni Claude Desktop."
          : "Windows path: %APPDATA%\\Claude\\claude_desktop_config.json. Restart Claude Desktop afterwards."
        : state.lang === "hr"
          ? "Lokacija: ~/Library/Application Support/Claude/claude_desktop_config.json (macOS) ili ~/.config/Claude/claude_desktop_config.json (Linux). Potom ponovno pokreni Claude Desktop."
          : "Path: ~/Library/Application Support/Claude/claude_desktop_config.json (macOS) or ~/.config/Claude/claude_desktop_config.json (Linux). Restart Claude Desktop afterwards.";
    } else if (state.client === "claude-code") {
      step2Title.textContent =
        state.lang === "hr"
          ? "Spoji u Claude Code (.mcp.json + ugrađeni /napisi-rukom skill)"
          : "Register in Claude Code (.mcp.json + built-in /napisi-rukom skill)";
      step2Desc.textContent =
        state.lang === "hr"
          ? "Upisuje .mcp.json u korijen klona s točnim apsolutnim putanjama (ili ispisuje claude mcp add naredbu bez --write). U repou je već uključen skill /napisi-rukom."
          : "Writes .mcp.json in the clone root with exact absolute paths (or prints a claude mcp add command without --write). The /napisi-rukom skill is already bundled.";
      step2Label.textContent = isWin ? "PowerShell" : "bash / zsh";
      step2Code.textContent =
        `# ${state.lang === "hr" ? "Upis u .mcp.json (dodaj --allow-dir za dodatne mape s bilješkama):" : "Write .mcp.json (pass --allow-dir for extra note folders):"}\n` +
        `${bin} mcp-config --client claude-code --write\n\n` +
        `# ${state.lang === "hr" ? "Ili ručni pregled + claude mcp add naredba:" : "Or preview + copy claude mcp add command:"}\n` +
        `${bin} mcp-config --client claude-code`;
      step2Note.textContent =
        state.lang === "hr"
          ? "Želiš da MCP čita tvoje bilješke iz npr. ~/Documents/faks? Dodaj --allow-dir ~/Documents/faks u gornju naredbu."
          : "Want MCP to read notes from another folder (e.g. ~/Documents/notes)? Append --allow-dir ~/Documents/notes to the command above.";
    } else {
      step2Title.textContent =
        state.lang === "hr"
          ? "Spoji u Cursor ili bilo koji MCP klijent (stdio JSON)"
          : "Connect to Cursor or any stdio MCP client (JSON)";
      step2Desc.textContent =
        state.lang === "hr"
          ? "Pokreni mcp-config bez --write da dobiješ gotov JSON s točnim apsolutnim putanjama, pa ga zalijepi u ~/.cursor/mcp.json ili postavke svog klijenta."
          : "Run mcp-config without --write to print this exact snippet with your real absolute paths, then paste it into ~/.cursor/mcp.json or your client config.";
      step2Label.textContent = "mcp.json (stdio)";
      const cmdPath = isWin
        ? "C:\\\\path\\\\to\\\\deepcursive\\\\.venv\\\\Scripts\\\\deepcursive.exe"
        : "/path/to/deepcursive/.venv/bin/deepcursive";
      const outPath = isWin
        ? "C:\\\\path\\\\to\\\\deepcursive\\\\outputs\\\\mcp"
        : "/path/to/deepcursive/outputs/mcp";
      const dataPath = isWin
        ? "C:\\\\path\\\\to\\\\deepcursive\\\\data"
        : "/path/to/deepcursive/data";
      step2Code.textContent = `{
  "mcpServers": {
    "deepcursive": {
      "command": "${cmdPath}",
      "args": ["mcp", "--output-dir", "${outPath}"],
      "env": {
        "DEEPCURSIVE_DATA": "${dataPath}"
      }
    }
  }
}`;
      step2Note.textContent =
        state.lang === "hr"
          ? "Zamijeni /path/to/deepcursive stvarnom putanjom klona — ili pokreni deepcursive mcp-config --client claude-desktop da ti ispiše gotov JSON."
          : "Replace /path/to/deepcursive with your real clone path — or run deepcursive mcp-config --client claude-desktop to print it pre-filled.";
    }
  }

  let lastFocused = null;

  function openLightbox(src, title) {
    const lb = $("#lightbox");
    const lbImg = $("#lightbox-img");
    const lbTitle = $("#lightbox-title");
    if (!lb || !lbImg) return;
    lastFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    lbImg.src = src;
    lbImg.alt = title || "";
    if (lbTitle) lbTitle.textContent = title || "";
    lb.classList.add("open");
    document.body.style.overflow = "hidden";
    $("#lightbox-close")?.focus();
  }

  function closeLightbox() {
    const lb = $("#lightbox");
    if (!lb || !lb.classList.contains("open")) return;
    lb.classList.remove("open");
    document.body.style.overflow = "";
    if (lastFocused) {
      lastFocused.focus();
      lastFocused = null;
    }
  }

  async function copyText(text, btn) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    const prev = btn.textContent;
    btn.textContent = t("common.copied");
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = t("common.copy") || prev;
      btn.classList.remove("copied");
    }, 1600);
  }

  // Event wiring
  $$(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.lang;
      if (next && I18N[next]) {
        state.lang = next;
        try {
          localStorage.setItem("dc_lang", next);
        } catch {
          // ignore storage restrictions
        }
        applyLanguage();
      }
    });
  });

  $$(".preview-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (tab.dataset.preview && PREVIEWS[tab.dataset.preview]) {
        state.preview = tab.dataset.preview;
        updatePreview();
      }
    });
  });

  const heroScreen = $("#hero-screen");
  if (heroScreen) {
    const zoomHero = () => {
      const item = PREVIEWS[state.preview] || PREVIEWS.zebornito;
      openLightbox(item.img, t(item.capKey));
    };
    heroScreen.addEventListener("click", zoomHero);
    heroScreen.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        zoomHero();
      }
    });
  }

  $$("[data-lightbox-src]").forEach((el) => {
    el.addEventListener("click", () => {
      openLightbox(el.getAttribute("data-lightbox-src"), el.getAttribute("data-lightbox-title"));
    });
  });

  $("#lightbox-close")?.addEventListener("click", closeLightbox);
  $("#lightbox")?.addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  $$("[data-os]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.os = btn.dataset.os || "unix";
      $$("[data-os]").forEach((b) => b.classList.toggle("active", b.dataset.os === state.os));
      updateSetup();
    });
  });

  $$("[data-client]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.client = btn.dataset.client || "claude-desktop";
      $$("[data-client]").forEach((b) => b.classList.toggle("active", b.dataset.client === state.client));
      updateSetup();
    });
  });

  ["#opt-scrawler", "#opt-model", "#opt-remarkable"].forEach((id) => {
    $(id)?.addEventListener("change", updateSetup);
  });

  $$("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-copy-target");
      const target = targetId ? document.getElementById(targetId) : null;
      if (target) copyText(target.textContent || "", btn);
    });
  });

  applyLanguage();
})();
