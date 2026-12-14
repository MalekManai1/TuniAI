"""
Données de transport en Tunisie, collectées sur quatre sources publiques :

1. destination-tunis.fr, rubrique « Se déplacer » : louage, taxi, train, métro, TGM, ferry,
   aéroport, bac Sfax-Kerkennah. Articles découpés en sections, prêts pour le RAG.
2. transport.tn (ministère du Transport) : tarifs officiels du louage, un PDF par gouvernorat.
   Les PDF sont en arabe ; certaines ligatures y sont mal encodées : les noms qui restent
   douteux après correction sont marqués a_verifier=True. Les noms sont traduits en français
   (colonnes depart_fr / arrivee_fr) grâce aux lieux de data/osm/tunisia-latest.osm.pbf,
   aux gares SNCFT et à un petit dictionnaire ; la colonne traduction en donne la fiabilité.
3. sncft.com.tn : liste des gares (id, nom FR/AR), téléphones des gares, et horaires
   « Grandes Lignes » entre les grandes villes pour une date donnée.
4. transtu.tn et sncft.com.tn : horaires bus/métro/TGM et banlieue, publiés uniquement
   en images. Le script en fait l'index (et les télécharge avec --images) ; pas d'OCR.

Wikivoyage (section « Circuler ») est déjà couvert par 02_collect_wikivoyage.py.

Usage :
    pip install requests beautifulsoup4 pdfplumber pandas
    python 08_scrape_transport.py                  # tout
    python 08_scrape_transport.py --date 2026-12-15 # date des horaires SNCFT
    python 08_scrape_transport.py --seulement louage sncft
    python 08_scrape_transport.py --images         # télécharge aussi les images d'horaires
Sorties (data/transport/) :
    articles_transport.jsonl   sections d'articles (chunks RAG)
    louage_tarifs.csv          gouvernorat, départ, arrivée, tarif (DT)
    sncft_gares.csv            id, nom_fr, nom_ar, telephone
    sncft_horaires.csv         départ, arrivée, date, heures, durée
    horaires_images.csv        index des fiches horaires en image
    pdf_louage/, images_horaires/   fichiers sources téléchargés
"""
import argparse
import difflib
import io
import json
import re
import time
from datetime import date, datetime, timedelta
from itertools import permutations
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote

import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "transport"
HEADERS = {"User-Agent": "TunisiaTourismRAG/0.1 (projet etudiant; collecte de donnees transport)"}
PAUSE = 1.0  # secondes entre deux requêtes vers un même site

DT_RUBRIQUE = "https://destination-tunis.fr/se-deplacer/"
DT_DEPART = "https://destination-tunis.fr/se-deplacer/principe-fonctionnement-louage-tunisie/"
TARIFS_PAGE = ("https://www.transport.tn/fr/article/110/"
               "tarif-du-transport-non-regulier-des-personnes-par-les-voitures-louage")
SNCFT = "https://www.sncft.com.tn"
SNCFT_AJAX = SNCFT + "/wp-admin/admin-ajax.php"
TRANSTU = "https://www.transtu.tn"

# Gares retenues pour les horaires Grandes Lignes (toutes les paires orientées sont demandées).
GRANDES_GARES = ["TUNIS", "BIZERTE", "BEJA", "JENDOUBA", "LE KEF", "NABEUL", "HAMMAMET",
                 "SOUSSE", "MONASTIR", "MAHDIA", "EL JEM", "SFAX", "GABES", "GAFSA",
                 "METLAOUI", "TOZEUR"]

session = requests.Session()
session.headers.update(HEADERS)


# ----------------------------------------------------------------------------- utilitaires

def get(url: str, **kw) -> requests.Response:
    """GET avec trois essais ; lève l'exception au dernier échec."""
    for essai in range(3):
        try:
            r = session.get(url, timeout=40, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if essai == 2:
                raise
            print(f"   nouvel essai ({e.__class__.__name__}) : {url}")
            time.sleep(3 * (essai + 1))


def soupe(url: str) -> BeautifulSoup:
    r = get(url)
    r.encoding = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else "utf-8"
    return BeautifulSoup(r.text, "html.parser")


def propre(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("’", "'")).strip()


# ----------------------------------------------------------------- 1. destination-tunis.fr

def liens_rubrique() -> list[str]:
    """Articles de la rubrique « Se déplacer », la page de départ en tête."""
    s = soupe(DT_RUBRIQUE)
    urls = [DT_DEPART]
    for a in s.find_all("a", href=True):
        u = a["href"].split("#")[0].rstrip("/") + "/"
        if (u.startswith(DT_RUBRIQUE) and u != DT_RUBRIQUE and "coronavirus" not in u
                and "/page/" not in u and u not in urls):
            urls.append(u)
    return urls


def article(url: str) -> dict:
    """Titre, date et sections (h2/h3 + paragraphes et listes) d'un article WordPress."""
    s = soupe(url)
    corps = s.select_one(".entry-content") or s.select_one("article")
    titre = propre((s.select_one("h1") or s.title).get_text())
    publie = s.find("meta", property="article:modified_time") or s.find("time")
    publie = (publie.get("content") or publie.get("datetime") or "") if publie else ""
    for x in corps.select("script, style, .sharedaddy, .jp-relatedposts, #comments, form"):
        x.decompose()

    sections, courante = [], {"titre": titre, "texte": []}
    for el in corps.find_all(["h2", "h3", "h4", "p", "li", "table"]):
        if el.find_parent(["li", "table"]):  # déjà compté via le parent
            continue
        if el.name in ("h2", "h3", "h4"):
            if courante["texte"]:
                sections.append(courante)
            courante = {"titre": propre(el.get_text()), "texte": []}
        elif el.name == "table":
            for tr in el.find_all("tr"):
                cells = [propre(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    courante["texte"].append(" | ".join(cells))
        else:
            t = propre(el.get_text(" "))
            if t:
                courante["texte"].append(("- " if el.name == "li" else "") + t)
    if courante["texte"]:
        sections.append(courante)

    liens = sorted({urljoin(url, a["href"]) for a in corps.find_all("a", href=True)
                    if urlparse(urljoin(url, a["href"])).netloc not in ("destination-tunis.fr", "")})
    return {"url": url, "titre": titre, "date_maj": publie, "sections": sections,
            "liens_externes": liens}


def collecter_articles() -> None:
    print("[1/4] destination-tunis.fr - rubrique Se déplacer")
    lignes = []
    for i, url in enumerate(liens_rubrique(), 1):
        try:
            art = article(url)
        except Exception as e:  # un article en panne ne bloque pas les autres
            print(f"   ! {url} : {e}")
            continue
        slug = urlparse(url).path.strip("/").split("/")[-1]
        for j, sec in enumerate(art["sections"], 1):
            texte = "\n".join(sec["texte"])
            if len(texte) < 40:
                continue
            lignes.append({
                "id": f"TRANS-{slug}-{j:02d}",
                "texte": f"{art['titre']} - {sec['titre']}.\n{texte}",
                "metadata": {"source": "destination-tunis.fr", "url": url,
                             "article": art["titre"], "section": sec["titre"],
                             "date_maj": art["date_maj"], "categorie": "transport"},
            })
        print(f"   {i:2d}. {art['titre']} ({len(art['sections'])} sections)")
        time.sleep(PAUSE)
    with open(OUT / "articles_transport.jsonl", "w", encoding="utf-8") as f:
        for l in lignes:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(f"   -> {len(lignes)} chunks dans articles_transport.jsonl")


# ------------------------------------------------------- 2. transport.tn : tarifs louage

# Ligatures que les polices des PDF encodent mal (ordre visuel droite-gauche déjà rétabli).
# L = une lettre arabe. Les règles s'appliquent dans l'ordre, sur départ et arrivée séparément.
L = "[ء-ي]"
CORRECTIONS_AR = [
    (r" ّ ", " "),                         # قب ّ يل -> قب يل (chadda isolée)
    (rf"({L}) ّ({L})", "\\1\\2ّ"),  # ج ّمال -> جمّال (chadda détachée)
    (r"ب رئ", "بئر"),                # ب رئ ع يل -> بئر علي
    (r"ق ر[بيئ]?[بي]?وان", "قيروان"),  # ق ريوان, الق ربوان -> القيروان
    (rf"({L}) رئ", r"\1بر"),          # ع رئ -> عبر, ط رئقة -> طبرقة
    (r" ?ز ز[بني]", "نز"),            # ب ز زبرت -> بنزرت, م ز زبل / م ز زيل -> منزل
    (r" ?ر [نز]ي", "ين"),             # مدن ر ني, مدن ر زي -> مدنين
    (r" ?ر نئ", "يز"),                # مل ر نئ -> مليز
    (r"ن نئ", "نز"),                  # م ن نئل -> منزل
    (rf"(?<={L}) [نز]ي(?=\s|$)", "ين"),  # مدن ني, الماتل زي -> مدنين, الماتلين
    (rf"({L}) يل", r"\1لي"),          # ع يل -> علي, قب يل -> قبلي
    (rf"({L}) ر({L})", r"\1\2ر"),     # ق رشاردة, ع رب -> ...، عبر
]
ISOLEE = re.compile(r"(?:^|\s)[؀-ۿ](?=\s|$)")  # lettre arabe seule = suspect
SEPARATEUR = re.compile(r"\s*[-ـ–]+\s*")  # "-", "ـ" (tatouil) ou "–", avec ou sans espaces
CHIFFRES = re.compile(r"^\d+$")


def texte_cellule(page, bbox) -> str:
    """Texte d'une cellule reconstruit depuis les caractères : arabe trié de droite à gauche,
    nombres de gauche à droite (l'extraction brute de pdfplumber inverse l'arabe)."""
    x0, top, x1, bottom = bbox
    chars = [c for c in page.chars
             if x0 <= (c["x0"] + c["x1"]) / 2 <= x1 and top <= (c["top"] + c["bottom"]) / 2 <= bottom
             and c["text"].strip()]
    if not chars:
        return ""
    if all(c["text"].isdigit() for c in chars):
        return "".join(c["text"] for c in sorted(chars, key=lambda c: c["x0"]))
    chars.sort(key=lambda c: -c["x0"])
    out, prec = "", None
    for c in chars:
        if prec is not None and prec - c["x1"] > 1.5:
            out += " "
        out += c["text"]
        prec = c["x0"]
    return propre(out)


def corriger_ar(t: str) -> str:
    for motif, repl in CORRECTIONS_AR:
        t = re.sub(motif, repl, t)
    return propre(t)


def tarifs_pdf(contenu: bytes, gouvernorat: str, url: str) -> list[dict]:
    lignes = []
    with pdfplumber.open(io.BytesIO(contenu)) as pdf:
        for page in pdf.pages:
            for table in page.find_tables():
                for row in table.rows:
                    cells = [texte_cellule(page, c) if c else "" for c in row.cells]
                    # Colonnes par paires (tarif en millimes, ligne), souvent 2 paires par rangée.
                    for k in range(0, len(cells) - 1, 2):
                        prix, ligne = cells[k], cells[k + 1]
                        if not CHIFFRES.match(prix) or not ligne:
                            continue
                        parties = SEPARATEUR.split(ligne, maxsplit=1)
                        dep = corriger_ar(parties[0])
                        arr = corriger_ar(parties[1]) if len(parties) > 1 else ""
                        lignes.append({
                            "gouvernorat": gouvernorat, "depart": dep, "arrivee": arr,
                            "tarif_millimes": int(prix), "tarif_dt": int(prix) / 1000,
                            "a_verifier": bool(ISOLEE.search(f"{dep} {arr}")) or not arr or not dep,
                            "ligne_brute": ligne, "page": page.page_number, "source": url,
                        })
    return lignes


# ------------------------------------------- noms arabes -> français (pour le louage)

PBF = ROOT / "data" / "osm" / "tunisia-latest.osm.pbf"
CACHE_NOMS = OUT / "noms_ar_fr.json"
RANG_LIEU = {"city": 0, "town": 1, "village": 2, "suburb": 3, "quarter": 4,
             "neighbourhood": 5, "hamlet": 6, "locality": 7, "isolated_dwelling": 8}
# Absents d'OSM ou mal orthographiés dans les PDF. Clés en arabe, normalisées à l'usage.
NOMS_MANUELS = {
    "جربة": "Djerba", "براكة الساحل": "Baraket Essahel", "السوايس": "Souassi",
    "بوحجلة": "Bouhajla", "الصخيرة": "Skhira", "الصخبرة": "Skhira", "حامة قابس": "El Hamma",
    "رأس جدير": "Ras Jedir", "رأس الجدير": "Ras Jedir", "مطماطة": "Matmata",
    "القلعة الخصباء": "Kalaat Khasba", "بئر علي": "Bir Ali Ben Khalifa",
    "بئر علي بن خليفة": "Bir Ali Ben Khalifa", "العلا": "El Ala", "المكناسي": "Meknassy",
    "زهرة مدين": "Zahret Medien", "زهانة": "Zahana", "بني خلاد": "Beni Khalled",
    "الدهماني": "Dahmani", "بن عون": "Ben Aoun", "بئر الحفي": "Bir El Hafey",
    "هبيرة": "Hbira", "بنزرت": "Bizerte", "أوتيك": "Utique", "أم العرايس": "Om Larayes",
    "حمام سوسة": "Hammam Sousse", "منزل شاكر": "Menzel Chaker", "بني مطير": "Beni Mtir",
    "منزل بورقيبة": "Menzel Bourguiba", "م بورقيبة": "Menzel Bourguiba",
    "تبرسق": "Téboursouk", "المنستير": "Monastir", "القيروان": "Kairouan", "مدنين": "Médenine",
    "طبرقة": "Tabarka", "سيدي ناصر": "Sidi Naceur",
    # Formes abîmées par les PDF qu'une correspondance approchée traduirait mal.
    "جلولة": "Jeloula", "المكنايس": "Meknassy", "سيدي عمر بن سالم": "Sidi Amor Ben Salem",
    "القئوان": "Kairouan", "القبوان": "Kairouan", "مكثر": "Makthar", "مكبر": "Makthar",
    "مكير": "Makthar", "زرقين": "Zerkine", "بورويس": "Bou Rouis",
}
VIA = re.compile(r"\s+(?:عبر|عثر|عير|عنر|عئر|عئ|عرب)\s+")  # « via », souvent mal encodé
ABREVIATIONS = [  # (motif sur le texte arabe, traduction)
    (r"^ط\.?\s*س\.?$", "autoroute"),
    (r"^ط\.?\s*ج\.?\s*(\d+)$", r"RR\1"),     # route régionale
    (r"^(\d+)\s*PG$", r"GP\1"),               # route nationale (GP = grand parcours),
    (r"^PG\s*(\d+)$", r"GP\1"),               # écrite à l'envers dans certains PDF
]


def cle_ar(t: str) -> str:
    """Clé de comparaison : sans voyelles ni hamza, ة=ه, ى=ي, sans article ni espaces."""
    t = re.sub(r"[ً-ْـ]", "", t)
    t = re.sub("[أإآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^ء-ي ]", " ", t)
    return "".join(re.sub(r"^ال", "", w) for w in t.split())


def noms_osm() -> list[list[str]]:
    """(arabe, français, type) des lieux habités de l'extrait OSM local, mis en cache."""
    if CACHE_NOMS.exists():
        return json.loads(CACHE_NOMS.read_text(encoding="utf-8"))
    if not PBF.exists():
        print(f"   (pas de {PBF.name} : traduction limitée aux gares SNCFT et au dictionnaire)")
        return []
    import osmium  # facultatif : seulement si l'extrait OSM est présent

    latin = re.compile(r"[A-Za-z]")

    class Lieux(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.res = []

        def node(self, n):
            t = n.tags
            if t.get("place") not in RANG_LIEU:
                return
            nom = t.get("name", "")
            ar = t.get("name:ar") or (nom if nom and not latin.search(nom) else None)
            fr = t.get("name:fr") or (nom if latin.search(nom) else None) or t.get("name:en")
            if ar and fr:
                self.res.append([ar, fr, t.get("place")])

    print("   lecture des noms de lieux OSM (une seule fois, ~1 min)...")
    h = Lieux()
    h.apply_file(str(PBF))
    CACHE_NOMS.write_text(json.dumps(h.res, ensure_ascii=False), encoding="utf-8")
    return h.res


class Traducteur:
    """Traduit « تونس عبر صفاقس و قابس » en « Tunis via Sfax et Gabès »."""

    def __init__(self, gares: list[dict]):
        self.d: dict[str, tuple[str, str]] = {}
        for ar, fr in NOMS_MANUELS.items():
            self.d[cle_ar(ar)] = (fr, "manuel")
        for ar, fr, _ in sorted(noms_osm(), key=lambda x: RANG_LIEU[x[2]]):
            self.d.setdefault(cle_ar(ar), (fr, "osm"))
        for g in gares:
            self.d.setdefault(cle_ar(g["ar"]), (g["fr"].title(), "sncft"))
        self.cles = list(self.d)

    def morceau(self, t: str) -> tuple[str, str]:
        t = t.strip(" .")
        for motif, repl in ABREVIATIONS:
            if re.match(motif, t):
                return re.sub(motif, repl, t), "manuel"
        extra = ""
        if m := re.match(r"^(.*?)\s*\((.+)\)$", t):  # « زهرة مدين (عمدون) », « تونس (حدود الولاية) »
            t, dedans = m.group(1), m.group(2)
            extra = " (limite du gouvernorat)" if "حدود" in dedans else ""
            if not extra:
                fr, _ = self.morceau(dedans)
                extra = f" ({fr})" if re.search("[A-Za-z]", fr) else ""
        k = cle_ar(t)
        if k in self.d:
            fr, src = self.d[k]
            return fr + extra, src
        if len(k) >= 4:  # nom abîmé par le PDF : correspondance approchée
            proche = difflib.get_close_matches(k, self.cles, n=1, cutoff=0.8)
            if proche:
                return self.d[proche[0]][0] + extra, "approchee"
        return t, "aucune"

    def __call__(self, nom: str) -> tuple[str, str]:
        if not nom:
            return "", "aucune"
        principal, *via = VIA.split(nom, maxsplit=1)
        parties = [self.morceau(principal)]
        etapes = [self.morceau(p) for p in re.split(r"\s+و\s*|\s*،\s*", via[0]) if p.strip()] if via else []
        parties += etapes
        texte = parties[0][0] + (" via " + " et ".join(fr for fr, _ in etapes) if etapes else "")
        sources = {s for _, s in parties}
        qualite = ("aucune" if sources == {"aucune"} else "partielle" if "aucune" in sources
                   else "approchee" if "approchee" in sources else "exacte")
        return texte, qualite


def collecter_tarifs_louage() -> None:
    print("[2/4] transport.tn - tarifs officiels du louage")
    s = soupe(TARIFS_PAGE)
    dossier = OUT / "pdf_louage"
    dossier.mkdir(exist_ok=True)
    pdfs = [(propre(a.get_text()).replace("Gouvernorat de ", ""), urljoin(TARIFS_PAGE, a["href"]))
            for a in s.find_all("a", href=True) if a["href"].lower().endswith(".pdf")]
    toutes = []
    for gouv, url in pdfs:
        url = url.replace("http://", "https://")
        fichier = dossier / Path(urlparse(url).path).name
        try:
            contenu = fichier.read_bytes() if fichier.exists() else get(url).content
            fichier.write_bytes(contenu)
            lignes = tarifs_pdf(contenu, gouv, url)
        except Exception as e:
            print(f"   ! {gouv} : {e}")
            continue
        douteuses = sum(l["a_verifier"] for l in lignes)
        print(f"   {gouv:<12} {len(lignes):4d} lignes ({douteuses} à vérifier)")
        toutes += lignes
        time.sleep(PAUSE)
    df = pd.DataFrame(toutes)

    # Noms en français : OSM local + gares SNCFT + dictionnaire manuel.
    try:
        gares = gares_sncft()
    except Exception as e:
        print(f"   ! gares SNCFT indisponibles pour la traduction : {e}")
        gares = []
    trad = Traducteur(gares)
    qualites = {}
    for col in ("depart", "arrivee"):
        res = df[col].fillna("").map(trad)
        df[f"{col}_fr"] = res.str[0]
        qualites[col] = res.str[1]
    # Qualité de la ligne = la moins bonne des deux extrémités.
    ordre = ["exacte", "approchee", "partielle", "aucune"]
    df["traduction"] = [max(a, b, key=ordre.index) for a, b in zip(qualites["depart"], qualites["arrivee"])]
    colonnes = ["gouvernorat", "depart", "arrivee", "depart_fr", "arrivee_fr", "tarif_millimes",
                "tarif_dt", "traduction", "a_verifier", "ligne_brute", "page", "source"]
    df = df[colonnes]
    df.to_csv(OUT / "louage_tarifs.csv", index=False, encoding="utf-8-sig")
    stats = df["traduction"].value_counts().reindex(ordre, fill_value=0)
    print(f"   -> {len(df)} tarifs dans louage_tarifs.csv (tarifs du 1er juillet 2018)")
    print("      traduction FR : " + ", ".join(f"{k} {v}" for k, v in stats.items()))


# --------------------------------------------------------------------------- 3. SNCFT

def gares_sncft() -> list[dict]:
    """Liste des gares injectée par le site dans window.sncft_ajax."""
    html = get(SNCFT + "/voyageurs/horaires/").text
    m = re.search(r"window\.sncft_ajax\s*=\s*(\{.*?\});", html, re.S)
    if not m:
        raise RuntimeError("liste des gares introuvable (structure du site modifiée ?)")
    return json.loads(m.group(1))["gares"]


def telephones_gares() -> dict[str, str]:
    s = soupe(SNCFT + "/la-sncft/gares/")
    tel = {}
    for tr in s.select("table tr"):
        cells = [propre(td.get_text(" ")) for td in tr.find_all("td")]
        if len(cells) >= 2 and cells[0] and cells[0].upper() != "GARE":
            tel[cells[0].upper().replace("-", " ")] = cells[1]
    return tel


def horaires(dep_id: int, arr_id: int, jour: str) -> list[tuple[str, str]]:
    r = session.post(SNCFT_AJAX, data={"action": "sncft_search", "dep": dep_id,
                                       "arr": arr_id, "date": jour}, timeout=40)
    r.raise_for_status()
    s = BeautifulSoup(r.text, "html.parser")
    res = []
    for card in s.select(".card"):
        heures = [x for x in (propre(sp.get_text()) for sp in card.find_all("span"))
                  if re.match(r"^\d{1,2}:\d{2}$", x)]
        if len(heures) >= 2:
            res.append((heures[0], heures[1]))
    return res


def duree(h1: str, h2: str) -> int:
    a, b = datetime.strptime(h1, "%H:%M"), datetime.strptime(h2, "%H:%M")
    return int(((b - a) % timedelta(days=1)).total_seconds() // 60)


def collecter_sncft(jour: str) -> None:
    print(f"[3/4] sncft.com.tn - gares et horaires Grandes Lignes du {jour}")
    gares = gares_sncft()
    tel = telephones_gares()
    pd.DataFrame([{"id": g["id"], "nom_fr": g["fr"], "nom_ar": g["ar"],
                   "telephone": tel.get(g["fr"].replace("-", " "), "")} for g in gares]
                 ).sort_values("nom_fr").to_csv(OUT / "sncft_gares.csv", index=False,
                                                encoding="utf-8-sig")
    print(f"   {len(gares)} gares, {sum(1 for g in gares if g['fr'] in tel)} avec téléphone")

    ids = {g["fr"]: g["id"] for g in gares}
    retenues = [g for g in GRANDES_GARES if g in ids]
    lignes, paires = [], list(permutations(retenues, 2))
    for n, (a, b) in enumerate(paires, 1):
        try:
            for h_dep, h_arr in horaires(ids[a], ids[b], jour):
                lignes.append({"depart": a, "arrivee": b, "date": jour, "heure_depart": h_dep,
                               "heure_arrivee": h_arr, "duree_min": duree(h_dep, h_arr)})
        except requests.RequestException as e:
            print(f"   ! {a} -> {b} : {e}")
        if n % 40 == 0:
            print(f"   {n}/{len(paires)} paires interrogées")
        time.sleep(PAUSE)
    pd.DataFrame(lignes, columns=["depart", "arrivee", "date", "heure_depart",
                                  "heure_arrivee", "duree_min"]
                 ).to_csv(OUT / "sncft_horaires.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(lignes)} trains sur {len({(l['depart'], l['arrivee']) for l in lignes})}"
          f" liaisons dans sncft_horaires.csv")


# ------------------------------------------------- 4. fiches horaires en image (index)

def images_page(url: str, operateur: str, reseau: str, filtre) -> list[dict]:
    s = soupe(url)
    res, vus = [], set()
    for tag in s.find_all(["a", "img"]):
        u = tag.get("href") or tag.get("src") or ""
        u = urljoin(url, u)
        if not filtre(u) or u in vus:
            continue
        vus.add(u)
        libelle = propre(tag.get_text(" ") or tag.get("alt") or "") or unquote(Path(u).stem)
        res.append({"operateur": operateur, "reseau": reseau, "libelle": libelle,
                    "url": u, "page": url})
    return res


def page_horaires_transtu() -> str:
    """Page « Marche horaire » la plus récente hors ramadan, lue dans le menu du site."""
    s = soupe(TRANSTU + "/fr/")
    pages = [urljoin(TRANSTU, a["href"]) for a in s.find_all("a", href=True)
             if "marche-horaire" in a["href"] and "ramadan" not in a["href"]]
    if not pages:
        raise RuntimeError("aucune page d'horaires Transtu trouvée")
    return max(set(pages), key=lambda u: int(re.search(r"/fr/(\d+)-", u).group(1)))


def collecter_images(telecharger: bool) -> None:
    print("[4/4] fiches horaires en image (Transtu, SNCFT banlieue)")
    est_image = lambda u: re.search(r"\.(jpe?g|png|webp|pdf)$", u, re.I) and "/uploads/" in u
    lignes = []
    sources = [(SNCFT + "/voyageurs/banlieue-tunis/", "SNCFT", "banlieue Tunis"),
               (SNCFT + "/voyageurs/banlieue-sahel/", "SNCFT", "banlieue Sahel"),
               (TRANSTU + "/fr/0067-tarifs-ticket-bus-et-metro.html", "Transtu", "tarifs bus/métro"),
               (TRANSTU + "/fr/0068-tarifs-ticket-tgm.html", "Transtu", "tarifs TGM")]
    try:
        sources.insert(0, (page_horaires_transtu(), "Transtu", "bus/métro/TGM"))
    except Exception as e:
        print(f"   ! Transtu : {e}")
    for url, op, reseau in sources:
        try:
            trouvees = images_page(url, op, reseau, est_image)
        except Exception as e:
            print(f"   ! {url} : {e}")
            continue
        print(f"   {op} {reseau:<16} {len(trouvees)} fiches")
        lignes += trouvees
        time.sleep(PAUSE)

    if telecharger:
        dossier = OUT / "images_horaires"
        dossier.mkdir(exist_ok=True)
        for l in lignes:
            nom = f"{l['operateur']}_{unquote(Path(urlparse(l['url']).path).name)}"
            fichier = dossier / re.sub(r"[^\w.\-]", "_", nom)
            if not fichier.exists():
                try:
                    fichier.write_bytes(get(l["url"]).content)
                    time.sleep(PAUSE)
                except requests.RequestException as e:
                    print(f"   ! {l['url']} : {e}")
                    continue
            l["fichier"] = str(fichier.relative_to(ROOT))
    pd.DataFrame(lignes).to_csv(OUT / "horaires_images.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(lignes)} fiches dans horaires_images.csv"
          + (" (téléchargées)" if telecharger else " (ajouter --images pour les télécharger)"))


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", default=(date.today() + timedelta(days=1)).isoformat(),
                    help="date des horaires SNCFT, AAAA-MM-JJ (défaut : demain)")
    ap.add_argument("--seulement", nargs="+", choices=["articles", "louage", "sncft", "images"],
                    help="ne lancer que certaines sources")
    ap.add_argument("--images", action="store_true", help="télécharger les fiches horaires")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    choix = set(args.seulement or ["articles", "louage", "sncft", "images"])
    etapes = [("articles", collecter_articles),
              ("louage", collecter_tarifs_louage),
              ("sncft", lambda: collecter_sncft(args.date)),
              ("images", lambda: collecter_images(args.images))]
    for nom, f in etapes:
        if nom in choix:
            try:
                f()
            except Exception as e:  # une source en panne n'empêche pas les autres
                print(f"   ! source {nom} abandonnée : {e}")
    print(f"Terminé. Fichiers dans {OUT}")


if __name__ == "__main__":
    main()
