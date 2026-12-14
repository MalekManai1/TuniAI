"""Base de données de transport : louages, trains SNCFT et fiches pratiques.

Les fichiers viennent du dossier data/transport du dataset (récupérés sur les sites officiels) :
- louage_tarifs.csv : tarifs officiels des louages par gouvernorat (transport.tn, PDF), en millimes.
  Les prix sont lus tels quels, jamais calculés. Les lignes marquées « à vérifier » ou dont le nom
  n'a pas pu être traduit sont écartées.
- sncft_horaires.csv / sncft_gares.csv : horaires des grandes lignes SNCFT relevés pour une date.
- articles_transport.jsonl : fiches pratiques (louage, train, TGM, métro, ferry, aéroport, taxis).
- horaires_images.csv : liens vers les grilles horaires officielles (Transtu, banlieue SNCFT).
- noms_ar_fr.json : noms de lieux arabe -> français, pour comprendre un nom écrit en arabe.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import rag
from rag import normaliser

DOSSIER = rag.DATA_DIR / "transport"
SEUIL_INFOS = 0.12  # en dessous, la fiche ne parle pas vraiment de la question


def _csv(nom: str) -> list[dict]:
    with open(DOSSIER / nom, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _arabe(texte: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", texte))


# Noms arabes -> français (« سوسة » -> « Sousse »).
AR_FR: dict[str, str] = {}
for _ar, _fr, _ in json.loads((DOSSIER / "noms_ar_fr.json").read_text(encoding="utf-8")):
    AR_FR.setdefault(_ar.replace("‎", "").strip(), _fr)


def _cle(texte: str) -> str:
    """Nom comparable : arabe traduit si connu, minuscules sans accents, tirets et articles retirés."""
    texte = str(texte).replace("‎", "").strip()
    texte = AR_FR.get(texte, texte)
    t = normaliser(texte).replace("-", " ").replace("'", " ")
    t = re.sub(r"^(?:la|le|les|l|el)\s+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _base(nom: str) -> str:
    """« Tunis via Kairouan et Enfidha » -> « Tunis »."""
    return re.split(r"\s+via\s+", nom)[0].strip()


def _trouver(texte: str, noms: dict[str, str]) -> str | None:
    """Nom de `noms` (clé -> nom affiché) désigné par le texte : égalité, mot contenu, puis faute de frappe."""
    if not texte:
        return None
    t = _cle(texte)
    if t in noms:
        return noms[t]
    contenus = [c for c in noms if re.search(r"\b" + re.escape(c) + r"\b", t)]
    if contenus:
        return noms[max(contenus, key=len)]
    proche = difflib.get_close_matches(t, list(noms), n=1, cutoff=0.88)
    return noms[proche[0]] if proche else None


# --------------------------------------------------------------------------- louages
LOUAGES: list[dict] = []
for _r in _csv("louage_tarifs.csv"):
    if _r["a_verifier"] == "True" or _r["traduction"] == "aucune" or not _r["tarif_millimes"]:
        continue
    if _arabe(_r["depart_fr"]) or _arabe(_base(_r["arrivee_fr"])):
        continue
    LOUAGES.append({"gouvernorat": _r["gouvernorat"], "de": _r["depart_fr"], "vers": _r["arrivee_fr"],
                    "millimes": int(_r["tarif_millimes"]), "source": _r["source"]})

_PAR_TRAJET: dict[tuple[str, str], list[dict]] = defaultdict(list)
VILLES_LOUAGE: dict[str, str] = {}
for _l in LOUAGES:
    _a, _b = _base(_l["de"]), _base(_l["vers"])
    _PAR_TRAJET[(_cle(_a), _cle(_b))].append(_l)
    VILLES_LOUAGE.setdefault(_cle(_a), _a)
    VILLES_LOUAGE.setdefault(_cle(_b), _b)


# Station de louage d'une destination touristique qui n'en a pas sous son nom.
ALIAS_LOUAGE = {"djerba": ["Houmet Souk"], "sidi bou said": ["Tunis"], "carthage": ["Tunis"],
                "port el kantaoui": ["Sousse"], "kantaoui": ["Sousse"], "yasmine hammamet": ["Hammamet"]}


def _tarifs(a: str, b: str) -> list[dict]:
    """Tarifs publiés de a vers b, un par variante d'itinéraire (« via … ») et par prix."""
    vus, tarifs = set(), []
    for l in sorted(_PAR_TRAJET.get((_cle(a), _cle(b)), []), key=lambda l: (l["vers"] != _base(l["vers"]), l["millimes"])):
        cle = (l["vers"], l["millimes"])
        if cle not in vus:
            vus.add(cle)
            tarifs.append({"de": l["de"], "vers": l["vers"], "prix_place_dt": l["millimes"] / 1000,
                           "gouvernorat": l["gouvernorat"], "source": l["source"]})
    return tarifs


def _ville_louage(texte: str) -> str | None:
    t = _cle(texte or "")
    alias = next((v[0] for k, v in ALIAS_LOUAGE.items() if re.search(r"\b" + k + r"\b", t)), None)
    return alias or _trouver(texte, VILLES_LOUAGE)


def tarif_louage(depart: str, arrivee: str) -> dict:
    """Prix officiel d'une place en louage entre deux villes (tarifs publiés, jamais calculés)."""
    a, b = _ville_louage(depart), _ville_louage(arrivee)
    manquants = [t for t, v in ((depart, a), (arrivee, b)) if not v]
    if manquants:
        raise ValueError(f"Ville sans station de louage connue : {', '.join(map(repr, manquants))}. "
                         "Utilise le nom de la ville (ex. Tunis, Sousse, Kairouan, Djerba = Houmet Souk).")
    if a == b:
        raise ValueError(f"Départ et arrivée désignent la même ville ({a}).")
    tarifs, sens = [], "direct"
    for x in [a, *ALIAS_LOUAGE.get(_cle(a), [])]:
        for y in [b, *ALIAS_LOUAGE.get(_cle(b), [])]:
            tarifs = tarifs or _tarifs(x, y)
    if not tarifs:
        sens = "inverse"
        for x in [a, *ALIAS_LOUAGE.get(_cle(a), [])]:
            for y in [b, *ALIAS_LOUAGE.get(_cle(b), [])]:
                tarifs = tarifs or _tarifs(y, x)
    if not tarifs:
        depuis = sorted({_base(l["vers"]) for (x, _), ls in _PAR_TRAJET.items() if x == _cle(a) for l in ls})
        return {"depart": a, "arrivee": b, "trouve": False,
                "message": f"Aucun tarif de louage publié entre {a} et {b} (aucune estimation n'est faite).",
                "destinations_depuis_depart": depuis[:25]}
    resultat = {"depart": a, "arrivee": b, "trouve": True, "tarifs": tarifs[:6],
                "source": "Tarifs officiels des louages, ministère du Transport (transport.tn)"}
    if sens == "inverse":
        resultat["remarque"] = f"Tarif publié dans le sens {b} → {a} ; le prix est en général le même au retour."
    if len({t["prix_place_dt"] for t in tarifs if t["vers"] == _base(t["vers"])}) > 1:
        resultat["remarque_prix"] = "Les documents officiels de deux gouvernorats donnent des prix différents."
    return resultat


def louage_pour_taxi(a: str, b: str) -> dict | None:
    """Tarif de louage au format attendu par le simulateur de taxi, ou None."""
    try:
        r = tarif_louage(a, b)
    except ValueError:
        return None
    if not r["trouve"]:
        return None
    t = r["tarifs"][0]
    return {"de": t["de"], "vers": t["vers"], "prix_place_dt": t["prix_place_dt"], "climatise": None,
            "source": "tarif officiel transport.tn", "date": None}


# --------------------------------------------------------------------------- trains
# Une ligne vide du relevé (00:00 -> 00:00, 0 min) est écartée.
HORAIRES = [h for h in _csv("sncft_horaires.csv") if int(h["duree_min"] or 0) > 0]
GARES = _csv("sncft_gares.csv")
DATE_HORAIRES = max(h["date"] for h in HORAIRES)
_NOMS_GARES = {h[c] for h in HORAIRES for c in ("depart", "arrivee")} | {g["nom_fr"] for g in GARES}
GARES_HORAIRES: dict[str, str] = {_cle(n): n for n in _NOMS_GARES}
for _g in GARES:
    if _g["nom_ar"]:
        GARES_HORAIRES.setdefault(_g["nom_ar"].strip(), _g["nom_fr"])


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def horaires_train(depart: str, arrivee: str, apres: str | None = None) -> dict:
    """Trains SNCFT directs entre deux gares, triés par heure de départ."""
    a = _trouver(depart, GARES_HORAIRES) or (GARES_HORAIRES.get(depart.strip()) if depart else None)
    b = _trouver(arrivee, GARES_HORAIRES) or (GARES_HORAIRES.get(arrivee.strip()) if arrivee else None)
    manquants = [t for t, v in ((depart, a), (arrivee, b)) if not v]
    if manquants:
        raise ValueError(f"Gare inconnue : {', '.join(map(repr, manquants))}. Gares des grandes lignes : "
                         + ", ".join(sorted({h['depart'].title() for h in HORAIRES})) + ".")
    trains = [h for h in HORAIRES if h["depart"] == a and h["arrivee"] == b]
    seuil = None
    if apres:
        m = re.match(r"\s*(\d{1,2})\s*(?:h|:)?\s*(\d{2})?", str(apres))
        if m:
            seuil = int(m.group(1)) * 60 + int(m.group(2) or 0)
    vus, liste = set(), []
    for h in sorted(trains, key=lambda h: h["heure_depart"]):
        if (h["heure_depart"], h["heure_arrivee"]) in vus or (seuil is not None and _minutes(h["heure_depart"]) < seuil):
            continue
        vus.add((h["heure_depart"], h["heure_arrivee"]))
        liste.append({"depart": h["heure_depart"], "arrivee": h["heure_arrivee"], "duree_min": int(h["duree_min"])})
    resultat = {"gare_depart": a.title(), "gare_arrivee": b.title(), "date_releve": DATE_HORAIRES,
                "trains": liste[:12], "nombre": len(liste),
                "source": "SNCFT (sncft.com.tn), horaires relevés pour la date indiquée : à vérifier en gare."}
    if not liste:
        resultat["message"] = (f"Aucun train direct {a.title()} → {b.title()} dans les horaires relevés"
                               + (f" après {apres}" if seuil is not None else "") + ".")
        resultat["destinations_depuis_depart"] = sorted({h["arrivee"].title() for h in HORAIRES if h["depart"] == a})
    return resultat


# --------------------------------------------------------------------------- fiches pratiques
FICHES: list[dict] = []
with open(DOSSIER / "articles_transport.jsonl", encoding="utf-8") as _f:
    for _ligne in _f:
        _a = json.loads(_ligne)
        FICHES.append({"titre": _a["metadata"]["article"], "section": _a["metadata"].get("section"),
                       "texte": _a["texte"], "url": _a["metadata"]["url"], "source": _a["metadata"]["source"]})
for _h in _csv("horaires_images.csv"):
    if "logo" in _h["url"]:
        continue
    FICHES.append({"titre": f"Grille horaire officielle {_h['operateur']} ({_h['reseau']}) : {_h['libelle']}",
                   "section": "horaires hiver 2026-2027", "url": _h["url"], "source": _h["operateur"],
                   "texte": f"Horaires {_h['operateur']} {_h['reseau']} {_h['libelle']} : grille horaire officielle "
                            f"(image) à consulter au lien indiqué."})

def _corps(f: dict) -> str:
    """Section et contenu, sans le titre de l'article répété en tête de chaque extrait."""
    texte = f["texte"]
    if texte.startswith(f["titre"]):
        texte = texte[len(f["titre"]):].lstrip(" -")
    return normaliser(texte)


# Deux index : le contenu (ce qui répond) et le titre (de quoi parle l'article). Le titre seul ferait
# remonter les extraits les plus courts (« Contacts »), le contenu seul raterait le sujet.
_VECTORISEUR = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
_VECTORISEUR.fit([normaliser(f["titre"]) + " " + _corps(f) for f in FICHES])
_MATRICE = _VECTORISEUR.transform([_corps(f) for f in FICHES])
_MATRICE_TITRES = _VECTORISEUR.transform([normaliser(f["titre"]) for f in FICHES])


_PRIX = re.compile(r"\d+(?:[.,]\d+)?\s*(?:dinars?|dt|tnd|€|euros?|millimes?)\b", re.IGNORECASE)


def _sans_prix(texte: str) -> str:
    """Retire les phrases qui citent un prix : les fiches datent, seuls les tarifs officiels font foi."""
    phrases = re.split(r"(?<=[.!?\n])\s+", texte)
    return " ".join(p for p in phrases if not _PRIX.search(p)).strip()


def rechercher_infos_transport(question: str, k: int = 3) -> list[dict]:
    """Fiches pratiques les plus proches de la question (louage, train, TGM, métro, ferry, aéroport, taxi)."""
    q = _VECTORISEUR.transform([normaliser(question)])
    sims = 0.6 * linear_kernel(q, _MATRICE)[0] + 0.4 * linear_kernel(q, _MATRICE_TITRES)[0]
    meilleurs = sorted(range(len(FICHES)), key=lambda i: -sims[i])[:max(1, min(int(k), 6))]
    return [{"titre": FICHES[i]["titre"], "section": FICHES[i]["section"], "extrait": _sans_prix(FICHES[i]["texte"])[:700],
             "url": FICHES[i]["url"], "pertinence": round(float(sims[i]), 3)}
            for i in meilleurs if sims[i] >= SEUIL_INFOS]


# --------------------------------------------------------------------------- outils
rag.enregistrer_outils([
    {
        "name": "tarif_louage",
        "description": (
            "Prix officiel d'une place en louage (taxi collectif interurbain) entre deux villes de Tunisie, "
            f"d'après les tarifs publiés par le ministère du Transport ({len(_PAR_TRAJET)} trajets). "
            "À appeler pour toute question de prix de louage. Le prix n'est jamais estimé : sans tarif "
            "publié, dis-le."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"depart": {"type": "string", "description": "Ville de départ (ex. Tunis)."},
                           "arrivee": {"type": "string", "description": "Ville d'arrivée (ex. Sousse)."}},
            "required": ["depart", "arrivee"],
        },
    },
    {
        "name": "horaires_train",
        "description": (
            "Horaires des trains SNCFT des grandes lignes entre deux gares (Tunis, Sousse, Sfax, Gabès, "
            "Monastir, Mahdia, El Jem, Nabeul, Hammamet, Béja, Jendouba, Le Kef, Gafsa, Metlaoui, Tozeur…), "
            "relevés pour une date donnée. À appeler pour toute question d'horaire ou de durée en train "
            "entre deux villes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"depart": {"type": "string"}, "arrivee": {"type": "string"},
                           "apres": {"type": "string", "description": "Heure minimale de départ, ex. « 14:00 »."}},
            "required": ["depart", "arrivee"],
        },
    },
    {
        "name": "rechercher_infos_transport",
        "description": (
            "Fiches pratiques sur les transports en Tunisie : fonctionnement du louage, train, TGM, métro "
            "et tramway de Tunis, ferry, bac Sfax-Kerkennah, aéroport de Tunis-Carthage, taxis jaunes, et "
            "liens vers les grilles horaires officielles (Transtu, banlieue SNCFT). À appeler pour une "
            "question pratique sur un moyen de transport ; cite la source (lien)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"question": {"type": "string"},
                           "k": {"type": "integer", "description": "Nombre de fiches (défaut 3)."}},
            "required": ["question"],
        },
    },
], {"tarif_louage": tarif_louage, "horaires_train": horaires_train,
    "rechercher_infos_transport": rechercher_infos_transport})
