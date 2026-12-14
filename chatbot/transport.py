"""Trajets en transport en commun dans le Grand Tunis : métro léger, TGM et RFR.

Le réseau vient d'OpenStreetMap (voir extraire_transport.py). Il ne contient pas les
horaires : les durées sont estimées à partir des distances et d'une vitesse moyenne par
mode, avec un temps d'attente forfaitaire. Les bus ne sont pas couverts.
"""
from __future__ import annotations

import difflib
import heapq
import json
import re
from pathlib import Path

import rag
from rag import LIEUX, haversine_km, normaliser

FICHIER = Path(__file__).with_name("transport_tunis.json")

VITESSE_KMH = {"metro": 20, "tgm": 35, "rfr": 40}
LIBELLE_MODE = {"metro": "métro léger", "tgm": "train TGM", "rfr": "train RFR"}
COULEURS = {"Métro 1": "#2E7D32", "Métro 2": "#C62828", "Métro 3": "#EF6C00", "Métro 4": "#1565C0",
            "Métro 5": "#6A1B9A", "Métro 6": "#00838F", "TGM": "#AD1457", "RFR E": "#455A64"}
ARRET_MIN = 0.5              # temps perdu à chaque arrêt
ATTENTE_MIN = 5              # attente estimée à chaque montée (pas d'horaires disponibles)
MARCHE_KMH = 4.5
DETOUR_MARCHE = 1.3          # un trajet à pied est plus long que la ligne droite
MARCHE_MAX_KM = 1.5          # distance maximale à pied jusqu'à une station
CORRESPONDANCE_MAX_KM = 0.4  # deux arrêts plus proches que cela sont en correspondance

_donnees = json.loads(FICHIER.read_text(encoding="utf-8"))
STATIONS: dict[str, dict] = _donnees["stations"]
LIGNES: list[dict] = _donnees["lignes"]


def _marche_min(km: float) -> float:
    return km * DETOUR_MARCHE / MARCHE_KMH * 60


def _distance(a: dict, b: dict) -> float:
    return haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])


# Graphe : un nœud par (arrêt, ligne) ; arêtes le long des lignes et entre arrêts en correspondance.
Noeud = tuple[str, int]
GRAPHE: dict[Noeud, list[tuple[Noeud, float]]] = {}
for _i, _ligne in enumerate(LIGNES):
    for _a, _b in zip(_ligne["arrets"], _ligne["arrets"][1:]):
        _t = _distance(STATIONS[_a], STATIONS[_b]) / VITESSE_KMH[_ligne["mode"]] * 60 + ARRET_MIN
        GRAPHE.setdefault((_a, _i), []).append(((_b, _i), _t))
        GRAPHE.setdefault((_b, _i), []).append(((_a, _i), _t))
for _n1 in list(GRAPHE):
    for _n2 in list(GRAPHE):
        if _n1[1] != _n2[1]:
            _d = _distance(STATIONS[_n1[0]], STATIONS[_n2[0]])
            if _d <= CORRESPONDANCE_MAX_KM:
                GRAPHE[_n1].append((_n2, _marche_min(_d) + ATTENTE_MIN))

NOMS_STATIONS = sorted({s["nom"] for s in STATIONS.values()})


MOTS_VIDES = {"de", "du", "des", "la", "le", "les", "l", "d", "a", "au", "aux", "el", "en",
              "station", "gare", "arret", "metro", "tgm"}


def _mots(texte: str) -> list[str]:
    return [m for m in re.findall(r"[a-z0-9؀-ۿ]+", normaliser(texte)) if m not in MOTS_VIDES]


def _contient(mots: list[str], candidat: list[str], flou: bool) -> bool:
    """Vrai si chaque mot demandé figure dans le candidat (à une faute de frappe près si `flou`)."""
    def present(mot: str) -> bool:
        if mot in candidat:
            return True
        return flou and not mot.isdigit() and any(
            difflib.SequenceMatcher(None, mot, c).ratio() >= 0.8 for c in candidat)
    return all(present(m) for m in mots)


def _resoudre(texte: str) -> dict:
    """Interprète un point de départ ou d'arrivée : identifiant de lieu, station ou nom de lieu."""
    cle = normaliser(texte)
    if re.fullmatch(r"tun-\d{3}", cle):
        lieu = LIEUX.get(cle.upper())
        if not lieu:
            raise ValueError(f"Identifiant de lieu inconnu : {texte!r}.")
        return {"nom": lieu["nom"], "lat": lieu["lat"], "lon": lieu["lon"], "stations": None}
    mots = _mots(texte)
    if not mots:
        raise ValueError("Point de départ ou d'arrivée vide.")

    # Plusieurs arrêts (un par ligne) peuvent porter le même nom : on les regroupe.
    stations: dict[tuple, list[str]] = {}
    for sid, s in STATIONS.items():
        for nom in (s["nom"], s["nom_ar"]):
            stations.setdefault(tuple(_mots(nom)), []).append(sid)

    def station(cle_mots: tuple) -> dict:
        s = STATIONS[stations[cle_mots][0]]
        return {"nom": "Station " + s["nom"], "lat": s["lat"], "lon": s["lon"], "stations": set(stations[cle_mots])}

    def lieu(flou: bool) -> dict | None:
        trouves = [l for l in LIEUX.values() if _contient(mots, _mots(l["nom"] + " " + l["ville"]), flou)]
        if not trouves:
            return None
        l = min(trouves, key=lambda l: len(_mots(l["nom"])))
        return {"nom": l["nom"], "lat": l["lat"], "lon": l["lon"], "stations": None}

    if tuple(mots) in stations:
        return station(tuple(mots))
    if trouve := lieu(flou=False):
        return trouve
    for flou in (False, True):
        candidates = sorted((c for c in stations if _contient(mots, list(c), flou)), key=len)
        # Une seule station correspond, ou une correspond nettement mieux que les autres.
        if candidates and (len(candidates) == 1 or len(candidates[0]) < len(candidates[1])):
            return station(candidates[0])
        if candidates:
            break
    if not candidates and (trouve := lieu(flou=True)):
        return trouve
    suggestions = sorted({STATIONS[stations[c][0]]["nom"] for c in candidates}
                         or difflib.get_close_matches(texte, NOMS_STATIONS, n=5, cutoff=0.5))[:8]
    raise ValueError(
        f"Lieu ou station introuvable ou ambigu : {texte!r}. "
        + (f"Stations possibles : {', '.join(suggestions)}. " if suggestions else "")
        + "Donne un nom de station exact (voir lignes_transport) ou un identifiant de lieu (TUN-001)."
    )


def _acces(point: dict) -> list[tuple[Noeud, float, float]]:
    """Nœuds du graphe accessibles depuis un point : (nœud, minutes de marche, km)."""
    if point["stations"]:
        return [(n, 0.0, 0.0) for n in GRAPHE if n[0] in point["stations"]]
    acces = [(n, _marche_min(d), d) for n in GRAPHE
             if (d := _distance(point, STATIONS[n[0]])) <= MARCHE_MAX_KM]
    if not acces:
        d, n = min((_distance(point, STATIONS[n[0]]), n) for n in GRAPHE)
        raise ValueError(
            f"{point['nom']} est hors de la zone desservie : la station la plus proche "
            f"({STATIONS[n[0]]['nom']}) est à {d:.0f} km. Le réseau couvre seulement le Grand Tunis "
            "(métro léger, TGM, RFR E)."
        )
    return acces


def _plus_court(departs: list, arrivees: list) -> tuple[float, list[Noeud], float, float]:
    """Dijkstra. Renvoie (minutes, nœuds parcourus, km de marche au départ, km de marche à l'arrivée)."""
    cout: dict[Noeud, float] = {}
    precedent: dict[Noeud, Noeud | None] = {}
    file = []
    marche_depart = {n: km for n, _, km in departs}
    for n, minutes, _ in departs:
        cout[n], precedent[n] = minutes + ATTENTE_MIN, None
        heapq.heappush(file, (cout[n], n))
    sorties = {n: (minutes, km) for n, minutes, km in arrivees}
    meilleur: tuple[float, Noeud] | None = None
    while file:
        c, n = heapq.heappop(file)
        if c > cout[n]:
            continue
        if meilleur and c >= meilleur[0]:
            break
        if n in sorties and (not meilleur or c + sorties[n][0] < meilleur[0]):
            meilleur = (c + sorties[n][0], n)
        for voisin, t in GRAPHE[n]:
            if c + t < cout.get(voisin, float("inf")):
                cout[voisin], precedent[voisin] = c + t, n
                heapq.heappush(file, (c + t, voisin))
    if not meilleur:
        raise ValueError("Aucun trajet trouvé entre ces deux points sur le réseau.")
    chemin, n = [], meilleur[1]
    while n is not None:
        chemin.append(n)
        n = precedent[n]
    chemin.reverse()
    return meilleur[0], chemin, marche_depart[chemin[0]], sorties[meilleur[1]][1]


def _etape_marche(de: str, a: str, km: float, coords: list) -> dict:
    return {"type": "marche", "de": de, "a": a, "distance_m": round(km * DETOUR_MARCHE * 1000, -1),
            "duree_min": max(1, round(_marche_min(km))), "coords": coords, "couleur": "#47566B"}


def trajet_transport_commun(depart: str, arrivee: str, avec_trace: bool = False) -> dict:
    origine, destination = _resoudre(depart), _resoudre(arrivee)
    ici, la = [origine["lat"], origine["lon"]], [destination["lat"], destination["lon"]]
    direct_km = _distance(origine, destination)
    note = ("Durées estimées : le réseau vient d'OpenStreetMap, sans horaires ni fréquences réelles "
            f"(attente comptée {ATTENTE_MIN} min par montée). Bus non couverts.")

    etapes: list[dict] = []
    total = _marche_min(direct_km)
    if direct_km > 0.05:
        try:
            minutes, chemin, km_depart, km_arrivee = _plus_court(_acces(origine), _acces(destination))
        except ValueError:
            if direct_km > MARCHE_MAX_KM:
                raise
            minutes = float("inf")
        if minutes < total:
            total = minutes
            if km_depart > 0.03:
                s = STATIONS[chemin[0][0]]
                etapes.append(_etape_marche(origine["nom"], "Station " + s["nom"], km_depart, [ici, [s["lat"], s["lon"]]]))
            debut = 0
            for i in range(1, len(chemin) + 1):
                if i < len(chemin) and chemin[i][1] == chemin[debut][1]:
                    continue
                ligne = LIGNES[chemin[debut][1]]
                arrets = [STATIONS[sid] for sid, _ in chemin[debut:i]]
                if len(arrets) > 1:
                    sens = ligne["arrets"].index(chemin[i - 1][0]) > ligne["arrets"].index(chemin[debut][0])
                    terminus = STATIONS[ligne["arrets"][-1 if sens else 0]]["nom"]
                    duree = sum(t for a, b in zip(chemin[debut:i], chemin[debut + 1:i])
                                for v, t in GRAPHE[a] if v == b)
                    etapes.append({
                        "type": "transport", "ligne": ligne["nom"], "mode": LIBELLE_MODE[ligne["mode"]],
                        "direction": terminus, "de": arrets[0]["nom"], "a": arrets[-1]["nom"],
                        "nb_arrets": len(arrets) - 1, "duree_min": max(1, round(duree)),
                        "arrets_intermediaires": [s["nom"] for s in arrets[1:-1]],
                        "coords": [[s["lat"], s["lon"]] for s in arrets], "couleur": COULEURS.get(ligne["nom"], "#10233F"),
                    })
                if i < len(chemin):
                    a, b = STATIONS[chemin[i - 1][0]], STATIONS[chemin[i][0]]
                    km = _distance(a, b)
                    etapes.append({
                        "type": "correspondance", "de": a["nom"], "a": b["nom"],
                        "vers_ligne": LIGNES[chemin[i][1]]["nom"], "distance_m": round(km * DETOUR_MARCHE * 1000, -1),
                        "duree_min": round(_marche_min(km) + ATTENTE_MIN),
                        "coords": [[a["lat"], a["lon"]], [b["lat"], b["lon"]]], "couleur": "#47566B",
                    })
                debut = i
            if km_arrivee > 0.03:
                s = STATIONS[chemin[-1][0]]
                etapes.append(_etape_marche("Station " + s["nom"], destination["nom"], km_arrivee, [[s["lat"], s["lon"]], la]))
    if not etapes:
        etapes = [_etape_marche(origine["nom"], destination["nom"], direct_km, [ici, la])]
        note = "Les deux points sont assez proches pour y aller à pied."

    if not avec_trace:
        etapes = [{k: v for k, v in e.items() if k not in ("coords", "couleur")} for e in etapes]
    return {
        "depart": origine["nom"], "arrivee": destination["nom"],
        "duree_totale_min": max(1, round(total)),
        "nb_correspondances": sum(e["type"] == "correspondance" for e in etapes),
        "etapes": etapes, "note": note,
    }


def lignes_transport(station: str | None = None) -> dict:
    lignes = []
    for ligne in LIGNES:
        noms = [STATIONS[a]["nom"] for a in ligne["arrets"]]
        if station and not any(normaliser(station) in normaliser(n) for n in noms):
            continue
        lignes.append({"ligne": ligne["nom"], "mode": LIBELLE_MODE[ligne["mode"]],
                       "terminus": [noms[0], noms[-1]], "stations": noms})
    if station and not lignes:
        proches = difflib.get_close_matches(station, NOMS_STATIONS, n=5, cutoff=0.6)
        raise ValueError(f"Aucune station ne contient {station!r}."
                         + (f" Noms proches : {', '.join(proches)}." if proches else ""))
    return {"lignes": lignes, "note": "Réseau ferré du Grand Tunis d'après OpenStreetMap. Bus non couverts."}


rag.enregistrer_outils([
    {
        "name": "trajet_transport_commun",
        "description": (
            "Calcule un trajet en transport en commun dans le Grand Tunis (métro léger lignes 1 à 6, "
            "TGM vers La Goulette, Carthage, Sidi Bou Saïd et La Marsa, RFR ligne E) : marche jusqu'à "
            "la station, ligne et direction à prendre, nombre d'arrêts, correspondances, durée estimée. "
            "À appeler pour toute question « comment aller de A à B » en métro, TGM, train ou sans "
            "voiture à Tunis. Départ et arrivée acceptent un nom de station, un nom de lieu de la base "
            "ou un identifiant de lieu. Hors du Grand Tunis, l'outil renvoie une erreur : utilise alors "
            "calculer_trajet (route)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "depart": {"type": "string", "description": "Station, lieu ou identifiant (ex. « Place de Barcelone », « TUN-002 »)."},
                "arrivee": {"type": "string", "description": "Station, lieu ou identifiant (ex. « Sidi Bou Saïd »)."},
            },
            "required": ["depart", "arrivee"],
        },
    },
    {
        "name": "lignes_transport",
        "description": (
            "Liste les lignes de métro léger, TGM et RFR du Grand Tunis avec leurs terminus et toutes "
            "leurs stations dans l'ordre. Avec le paramètre station, ne renvoie que les lignes qui "
            "desservent une station dont le nom contient ce texte."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"station": {"type": "string", "description": "Nom ou partie du nom d'une station."}},
        },
    },
], {"trajet_transport_commun": trajet_transport_commun, "lignes_transport": lignes_transport})
