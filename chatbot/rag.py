"""Couche RAG : chargement du dataset, index de recherche et outils exposés à l'agent.

Aucun appel réseau ici : tout tourne en local sur les fichiers du dossier data/.
La recherche utilise un TF-IDF sur n-grammes de caractères (robuste aux accents,
pluriels et fautes de frappe). Pour passer à des embeddings, il suffit de
remplacer `IndexLieux`.
"""
from __future__ import annotations

import json
import math
import os
import unicodedata
from itertools import pairwise
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_DIR = Path(
    os.environ.get(
        "TOURISME_DATA_DIR",
        Path(__file__).resolve().parent.parent
        / "dataset_tourisme_tunisie1" / "dataset_tourisme_tunisie" / "data",
    )
)

ORDRE_BUDGET = ["gratuit", "faible", "moyen", "eleve"]
GAMMES_PRIX = ["economique", "moyen", "confort", "haut_de_gamme"]
# En dessous, la similarité ne reflète que des n-grammes communs par hasard (« bonjour » ~ 0,09).
SEUIL_PERTINENCE = 0.1


def normaliser(texte: str) -> str:
    """Minuscules sans accents, pour comparer « Kélibia » et « kelibia »."""
    sans_accents = unicodedata.normalize("NFKD", str(texte))
    return "".join(c for c in sans_accents if not unicodedata.combining(c)).lower().strip()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def _propre(valeur):
    """NaN pandas -> None, pour un JSON lisible par le modèle."""
    return None if pd.isna(valeur) else valeur


# --------------------------------------------------------------------------
# Chargement des données
# --------------------------------------------------------------------------

LIEUX: dict[str, dict] = {
    lieu["id"]: lieu
    for lieu in json.loads((DATA_DIR / "lieux_tunisie.json").read_text(encoding="utf-8"))
}

CHUNKS: dict[str, str] = {}
with open(DATA_DIR / "lieux_chunks.jsonl", encoding="utf-8") as f:
    for ligne in f:
        chunk = json.loads(ligne)
        CHUNKS[chunk["id"]] = chunk["texte"]

# Matrice des distances : une seule ligne par paire, on la rend symétrique.
TRAJETS: dict[tuple[str, str], tuple[float, int]] = {}
for t in pd.read_csv(DATA_DIR / "matrice_distances.csv").itertuples():
    TRAJETS[(t.depart_id, t.arrivee_id)] = (t.distance_km, int(t.duree_min))
    TRAJETS[(t.arrivee_id, t.depart_id)] = (t.distance_km, int(t.duree_min))

HOTELS = pd.read_csv(DATA_DIR / "hotels_fusionnes.csv")
# Les coordonnées ne sont fiables que pour les rapprochements automatiques avec OSM.
HOTELS.loc[HOTELS["statut_rapprochement"] != "auto", ["lat", "lon"]] = None
HEBERGEMENTS_OSM = pd.read_csv(DATA_DIR / "hebergements_tunisie.csv")
RESTAURANTS = pd.read_csv(DATA_DIR / "restaurants_tunisie.csv")

REGIONS = sorted({l["region"] for l in LIEUX.values()})
CATEGORIES = sorted({c for l in LIEUX.values() for c in l["categories"]})
PUBLICS = sorted({p for l in LIEUX.values() for p in l["public"]})
DESTINATIONS_HOTELS = sorted(HOTELS["destination"].unique())


class IndexLieux:
    """Index TF-IDF des fiches de lieux."""

    def __init__(self) -> None:
        self.ids = list(LIEUX)
        corpus = [
            normaliser(" ".join([
                CHUNKS.get(i, LIEUX[i]["description"]),
                LIEUX[i]["nom"],
                " ".join(LIEUX[i]["categories"]),
                " ".join(LIEUX[i]["tags"]).replace("_", " "),
            ]))
            for i in self.ids
        ]
        self.vectoriseur = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
        self.matrice = self.vectoriseur.fit_transform(corpus)

    def scores(self, requete: str) -> dict[str, float]:
        sims = linear_kernel(self.vectoriseur.transform([normaliser(requete)]), self.matrice)[0]
        return dict(zip(self.ids, sims))


INDEX = IndexLieux()


def _lieu(lieu_id: str) -> dict:
    if lieu_id not in LIEUX:
        raise ValueError(
            f"Identifiant de lieu inconnu : {lieu_id!r}. "
            "Utilise rechercher_lieux pour obtenir des identifiants valides (format TUN-001)."
        )
    return LIEUX[lieu_id]


def _trajet(a: str, b: str) -> tuple[float, int]:
    return (0.0, 0) if a == b else TRAJETS[(a, b)]


# --------------------------------------------------------------------------
# Outils de l'agent
# --------------------------------------------------------------------------

def rechercher_lieux(requete: str, region: str | None = None, categorie: str | None = None,
                     budget_max: str | None = None, saison: str | None = None,
                     public: str | None = None, k: int = 6) -> list[dict]:
    scores = INDEX.scores(requete)
    filtre_actif = any([region, categorie, budget_max, saison, public])
    resultats = []
    for lieu_id, lieu in LIEUX.items():
        if region and normaliser(lieu["region"]) != normaliser(region):
            continue
        if categorie and normaliser(categorie) not in map(normaliser, lieu["categories"]):
            continue
        if budget_max and ORDRE_BUDGET.index(lieu["budget"]) > ORDRE_BUDGET.index(budget_max):
            continue
        saisons = [normaliser(s) for s in lieu["meilleure_saison"]]
        if saison and normaliser(saison) not in saisons and "toute l'annee" not in saisons:
            continue
        if public and normaliser(public) not in map(normaliser, lieu["public"]):
            continue
        # Sans filtre, on écarte les fiches sans aucun rapport avec la requête.
        if scores[lieu_id] < SEUIL_PERTINENCE and not filtre_actif:
            continue
        resultats.append({
            "id": lieu_id,
            "nom": lieu["nom"],
            "ville": lieu["ville"],
            "region": lieu["region"],
            "categories": lieu["categories"],
            "description": lieu["description"],
            "duree_visite_h": lieu["duree_visite_h"],
            "meilleure_saison": lieu["meilleure_saison"],
            "budget": lieu["budget"],
            "public": lieu["public"],
            "unesco": lieu["unesco"],
            "pertinence": round(float(scores[lieu_id]), 3),
        })
    resultats.sort(key=lambda r: r["pertinence"], reverse=True)
    return resultats[:k]


def calculer_trajet(depart_id: str, arrivee_id: str) -> dict:
    depart, arrivee = _lieu(depart_id), _lieu(arrivee_id)
    km, minutes = _trajet(depart_id, arrivee_id)
    return {"depart": depart["nom"], "arrivee": arrivee["nom"],
            "distance_km": km, "duree_min": minutes, "methode": "estimation"}


def _longueur(ordre: list[str]) -> int:
    return sum(_trajet(a, b)[1] for a, b in pairwise(ordre))


def _ordonner(ids: list[str]) -> list[str]:
    """Plus proche voisin depuis le premier lieu, puis amélioration 2-opt (départ fixe)."""
    ordre, restants = [ids[0]], set(ids[1:])
    while restants:
        suivant = min(restants, key=lambda i: _trajet(ordre[-1], i)[1])
        ordre.append(suivant)
        restants.remove(suivant)
    ameliore = True
    while ameliore:
        ameliore = False
        for i in range(1, len(ordre) - 1):
            for j in range(i + 1, len(ordre)):
                candidat = ordre[:i] + ordre[i:j + 1][::-1] + ordre[j + 1:]
                if _longueur(candidat) < _longueur(ordre):
                    ordre, ameliore = candidat, True
    return ordre


def planifier_itineraire(lieu_ids: list[str], nb_jours: int, depart_id: str | None = None,
                         heures_max_par_jour: float = 8) -> dict:
    ids = list(dict.fromkeys(lieu_ids))  # dédoublonne en gardant l'ordre
    for i in ids:
        _lieu(i)
    if not ids:
        raise ValueError("lieu_ids est vide : fournis au moins un lieu.")
    if depart_id:
        _lieu(depart_id)
        ids = [depart_id] + [i for i in ids if i != depart_id]
    ordre = _ordonner(ids)

    # Découpage glouton : on remplit chaque journée jusqu'à heures_max_par_jour.
    jours: list[dict] = []
    precedent = None
    for lieu_id in ordre:
        lieu = LIEUX[lieu_id]
        km, minutes = _trajet(precedent, lieu_id) if precedent else (0.0, 0)
        cout = minutes / 60 + lieu["duree_visite_h"]
        if not jours or (jours[-1]["etapes"] and jours[-1]["total_h"] + cout > heures_max_par_jour):
            jours.append({"jour": len(jours) + 1, "etapes": [], "total_h": 0.0, "route_km": 0.0})
        jour = jours[-1]
        jour["etapes"].append({
            "id": lieu_id, "nom": lieu["nom"], "ville": lieu["ville"],
            "trajet_depuis_precedent_km": km, "trajet_depuis_precedent_min": minutes,
            "duree_visite_h": lieu["duree_visite_h"],
        })
        jour["total_h"] = round(jour["total_h"] + cout, 1)
        jour["route_km"] = round(jour["route_km"] + km, 1)
        precedent = lieu_id

    resultat = {
        "nb_jours_demandes": nb_jours,
        "nb_jours_necessaires": len(jours),
        "distance_totale_km": round(sum(j["route_km"] for j in jours), 1),
        "jours": jours,
        "note": "Distances et durées de route estimées (pas du routier réel).",
    }
    if len(jours) > nb_jours:
        resultat["avertissement"] = (
            f"Le programme demande {len(jours)} jours à {heures_max_par_jour} h/jour, "
            f"contre {nb_jours} demandés : retire des lieux ou allonge les journées."
        )
    elif len(jours) < nb_jours:
        resultat["avertissement"] = (
            f"Le programme tient en {len(jours)} jours : il reste "
            f"{nb_jours - len(jours)} jour(s) libres pour ajouter des lieux ou du repos."
        )
    return resultat


def _avec_distance(df: pd.DataFrame, lieu: dict, rayon_km: float) -> pd.DataFrame:
    df = df.dropna(subset=["lat", "lon"]).copy()
    df["distance_km"] = [
        round(haversine_km(lieu["lat"], lieu["lon"], lat, lon), 1)
        for lat, lon in zip(df["lat"], df["lon"])
    ]
    return df[df["distance_km"] <= rayon_km].sort_values("distance_km")


def rechercher_hotels(destination: str | None = None, pres_de_lieu_id: str | None = None,
                      rayon_km: float = 30, gamme_prix: str | None = None,
                      prix_max_tnd: float | None = None, k: int = 5) -> dict:
    if not destination and not pres_de_lieu_id:
        raise ValueError("Fournis destination ou pres_de_lieu_id.")
    df = HOTELS
    if destination:
        df = df[df["destination"].map(normaliser) == normaliser(destination)]
        if df.empty and not pres_de_lieu_id:
            raise ValueError(
                f"Aucun hôtel avec prix pour {destination!r}. Destinations couvertes : "
                f"{', '.join(DESTINATIONS_HOTELS)}. Sinon, utilise pres_de_lieu_id."
            )
    if gamme_prix:
        df = df[df["gamme_prix"] == gamme_prix]
    if prix_max_tnd is not None:
        df = df[df["prix_tnd"] <= prix_max_tnd]
    if pres_de_lieu_id:
        df = _avec_distance(df, _lieu(pres_de_lieu_id), rayon_km)
    else:
        df = df.sort_values(["note_tb", "prix_tnd"], ascending=[False, True])

    hotels = [{
        "nom": h.nom, "destination": h.destination,
        "prix_tnd_nuit": _propre(h.prix_tnd), "gamme_prix": h.gamme_prix,
        "note_indicative": _propre(h.note_tb), "promotion": h.promotion,
        "etoiles": _propre(h.etoiles), "telephone": _propre(h.telephone),
        "site_web": _propre(h.site_web),
        "distance_km": _propre(getattr(h, "distance_km", None)),
        "lat": _propre(h.lat), "lon": _propre(h.lon),  # pour la carte
        "source": "TunisieBooking (avril 2025)",
    } for h in df.head(k).itertuples()]

    # Complément OpenStreetMap (sans prix) quand TunisieBooking ne couvre pas la zone.
    if pres_de_lieu_id and len(hotels) < k and not gamme_prix and prix_max_tnd is None:
        osm = _avec_distance(HEBERGEMENTS_OSM, _lieu(pres_de_lieu_id), rayon_km)
        deja = {normaliser(h["nom"]) for h in hotels}
        osm = osm[~osm["nom"].map(normaliser).isin(deja)]
        hotels += [{
            "nom": h.nom, "type": h.type, "ville": _propre(h.ville),
            "prix_tnd_nuit": None, "etoiles": _propre(h.etoiles),
            "telephone": _propre(h.telephone), "site_web": _propre(h.site_web),
            "distance_km": h.distance_km, "lat": _propre(h.lat), "lon": _propre(h.lon),
            "source": "OpenStreetMap (prix inconnu)",
        } for h in osm.head(k - len(hotels)).itertuples()]

    return {"nb_resultats": len(hotels), "hotels": hotels}


def rechercher_restaurants(pres_de_lieu_id: str, rayon_km: float = 5,
                           cuisine: str | None = None, k: int = 5) -> dict:
    df = _avec_distance(RESTAURANTS, _lieu(pres_de_lieu_id), rayon_km)
    if cuisine:
        df = df[df["cuisine"].fillna("").map(normaliser).str.contains(normaliser(cuisine), regex=False)]
    restaurants = [{
        "nom": r.nom, "cuisine": _propre(r.cuisine), "distance_km": r.distance_km,
        "adresse": _propre(r.adresse), "telephone": _propre(r.telephone),
        "site_web": _propre(r.site_web), "horaires": _propre(r.horaires),
    } for r in df.head(k).itertuples()]
    return {"nb_resultats": len(restaurants), "restaurants": restaurants,
            "source": "OpenStreetMap"}


# --------------------------------------------------------------------------
# Schémas présentés au modèle
# --------------------------------------------------------------------------

_ID_LIEU = {"type": "string", "description": "Identifiant de lieu, ex. TUN-012."}

TOOLS = [
    {
        "name": "rechercher_lieux",
        "description": (
            "Recherche dans la base des 48 sites touristiques de Tunisie (description, durée de "
            "visite, saison, budget, public). À appeler dès qu'il faut trouver ou vérifier des "
            "lieux : ne propose jamais un lieu sans l'avoir retrouvé ici. La recherche est "
            "lexicale : utilise des mots-clés concrets (« plage », « ruines romaines », "
            "« désert dunes ») et relance avec d'autres formulations ou filtres si le résultat "
            "est pauvre. Renvoie les identifiants nécessaires aux autres outils."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "requete": {"type": "string", "description": "Mots-clés décrivant ce qui est cherché."},
                "region": {"type": "string", "enum": REGIONS},
                "categorie": {"type": "string", "enum": CATEGORIES},
                "budget_max": {"type": "string", "enum": ORDRE_BUDGET,
                               "description": "Budget maximal de la visite."},
                "saison": {"type": "string", "enum": ["printemps", "ete", "automne", "hiver"]},
                "public": {"type": "string", "enum": PUBLICS},
                "k": {"type": "integer", "description": "Nombre de résultats (défaut 6)."},
            },
            "required": ["requete"],
        },
    },
    {
        "name": "calculer_trajet",
        "description": "Distance et durée de route estimées entre deux lieux de la base.",
        "input_schema": {
            "type": "object",
            "properties": {"depart_id": _ID_LIEU, "arrivee_id": _ID_LIEU},
            "required": ["depart_id", "arrivee_id"],
        },
    },
    {
        "name": "planifier_itineraire",
        "description": (
            "Construit un itinéraire jour par jour à partir d'une liste de lieux : ordonne les "
            "étapes pour limiter la route, puis les répartit en journées selon les durées de "
            "visite et de trajet. À appeler pour toute demande de circuit ou de programme, une "
            "fois les lieux choisis avec rechercher_lieux. Signale si le programme ne tient pas "
            "dans le nombre de jours demandé : dans ce cas, ajuste la liste et relance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "lieu_ids": {"type": "array", "items": {"type": "string"},
                             "description": "Identifiants des lieux à visiter."},
                "nb_jours": {"type": "integer", "description": "Durée du séjour en jours."},
                "depart_id": {**_ID_LIEU, "description": "Lieu de départ imposé (optionnel)."},
                "heures_max_par_jour": {
                    "type": "number",
                    "description": "Heures de visite + route par jour (défaut 8 ; 5-6 pour un rythme tranquille).",
                },
            },
            "required": ["lieu_ids", "nb_jours"],
        },
    },
    {
        "name": "rechercher_hotels",
        "description": (
            "Hébergements près d'un lieu (pres_de_lieu_id) ou dans une destination. Les hôtels "
            "TunisieBooking ont un prix par nuit en TND relevé en avril 2025 ; ils couvrent "
            f"{', '.join(DESTINATIONS_HOTELS)}. Ailleurs, passe par pres_de_lieu_id : le "
            "résultat est complété par OpenStreetMap, sans prix."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "destination": {"type": "string", "enum": DESTINATIONS_HOTELS},
                "pres_de_lieu_id": _ID_LIEU,
                "rayon_km": {"type": "number", "description": "Rayon autour du lieu (défaut 30)."},
                "gamme_prix": {"type": "string", "enum": GAMMES_PRIX},
                "prix_max_tnd": {"type": "number", "description": "Prix maximal par nuit en TND."},
                "k": {"type": "integer", "description": "Nombre de résultats (défaut 5)."},
            },
        },
    },
    {
        "name": "rechercher_restaurants",
        "description": (
            "Restaurants OpenStreetMap autour d'un lieu, triés par distance. Le champ cuisine "
            "n'est renseigné que pour une partie d'entre eux (regional, seafood, pizza, "
            "italian…) : sans résultat avec un filtre cuisine, relance sans filtre."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pres_de_lieu_id": _ID_LIEU,
                "rayon_km": {"type": "number", "description": "Rayon de recherche (défaut 5)."},
                "cuisine": {"type": "string", "description": "Type de cuisine, en anglais comme dans OSM."},
                "k": {"type": "integer", "description": "Nombre de résultats (défaut 5)."},
            },
            "required": ["pres_de_lieu_id"],
        },
    },
]

_FONCTIONS = {
    "rechercher_lieux": rechercher_lieux,
    "calculer_trajet": calculer_trajet,
    "planifier_itineraire": planifier_itineraire,
    "rechercher_hotels": rechercher_hotels,
    "rechercher_restaurants": rechercher_restaurants,
}


def enregistrer_outils(schemas: list[dict], fonctions: dict) -> None:
    """Ajoute des outils définis dans un autre module (voir transport.py)."""
    TOOLS.extend(s for s in schemas if s["name"] not in _FONCTIONS)
    _FONCTIONS.update(fonctions)


def executer_outil(nom: str, arguments: dict) -> tuple[str, bool]:
    """Exécute un outil et renvoie (résultat JSON, est_une_erreur).

    Les erreurs sont renvoyées au modèle plutôt que levées : il peut ainsi
    corriger ses arguments et réessayer.
    """
    # Certains modèles envoient les entiers sous forme de flottants (k = 6.0).
    arguments = {cle: int(v) if isinstance(v, float) and v.is_integer() else v
                 for cle, v in arguments.items()}
    try:
        resultat = _FONCTIONS[nom](**arguments)
    except (ValueError, TypeError, KeyError) as e:
        return f"Erreur : {e}", True
    return json.dumps(resultat, ensure_ascii=False), False
