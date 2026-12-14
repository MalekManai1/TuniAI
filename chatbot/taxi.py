"""Simulateur de taxi : prix au compteur d'après le barème tunisien, durée, alerte contre les abus.

Barème communiqué par l'auteur du projet (date à confirmer), en millimes (1 DT = 1 000 millimes) :
taxi individuel, taxi touristique, taxi collectif et transport rural. Les louages ne sont pas
calculés : leurs prix exacts viennent des tarifs officiels (donnees_transport.py, transport.tn).
Route : OSRM (OpenStreetMap, gratuit, sans clé) ; bouchons estimés selon l'heure (pas de trafic en
direct). Lieux : base du projet, aéroports, stations du Grand Tunis, puis Nominatim (OpenStreetMap).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

import rag
import reservation
import transport
from rag import haversine_km, normaliser

SOURCE_BAREME = "barème officiel des taxis communiqué pour le projet (date à confirmer)"
# Compteurs : prise en charge, un pas de prix_pas millimes tous les pas_m mètres ou pas_s secondes d'attente.
COMPTEURS = {
    "individuel": {"nom": "Taxi individuel (jaune)", "prise": 900, "prise_aeroport": 4500, "supplement_aeroport": 0,
                   "pas_m": 79, "pas_s": 18, "prix_pas": 46, "clim": 0},
    "touristique": {"nom": "Taxi touristique", "prise": 1350, "prise_aeroport": 1350, "supplement_aeroport": 4500,
                    "pas_m": 70, "pas_s": 23, "prix_pas": 70, "clim": 10},
}
NUIT = (21, 5)           # majoration de 50 % de 21 h à 5 h
MAJORATION_NUIT = 50
BAGAGE = 1000            # par bagage de plus de 10 kg
# Prix par place : (distance maximale en km, prix en millimes) puis prix au km au-delà de la dernière tranche.
COLLECTIF = ([(5, 750), (9, 850), (12, 1150), (15, 1250), (19, 1650), (22, 2150), (27, 2300)], 86)
RURAL = ([(5, 750), (10, 850)], 86)
LOUAGES = Path(__file__).with_name("louages.json")

OSRM = "https://router.project-osrm.org/route/v1/driving/"
NOMINATIM = "https://nominatim.openstreetmap.org/search?"
AGENT = {"User-Agent": "chatbot-tourisme-tunisie (prototype)"}
RAYON_AEROPORT_KM = 1    # un départ plus proche que cela d'un aéroport part de sa station de taxis
# Temps perdu dans la circulation (feux, bouchons) en plus du temps de route d'OSRM : (bas, typique, haut).
CIRCULATION = {"pointe": (0.3, 0.7, 1.2), "jour": (0.15, 0.4, 0.7), "nuit": (0.0, 0.1, 0.25)}
MARGE_ABUS = 0.2         # au-delà de la fourchette haute + 20 % : abus probable

_cache_lieux: dict[str, dict] = {}
_dernier_nominatim = 0.0


def _json(url: str) -> dict | list:
    """GET JSON. Isolé dans une fonction pour être remplacé dans les tests."""
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=20) as reponse:
        return json.load(reponse)


# ------------------------------------------------------------------ prix
def nuit(heure: int) -> bool:
    return heure >= NUIT[0] or heure < NUIT[1]


def compteur(type_taxi: str, metres: float, attente_s: float, heure: int = 12, aeroport: bool = False,
             bagages: int = 0, clim: bool = False) -> int:
    """Prix affiché au compteur à l'arrivée, en millimes (formule du barème, pas entiers)."""
    c = COMPTEURS[type_taxi]
    base = (c["prise_aeroport"] if aeroport else c["prise"]) \
        + (int(metres // c["pas_m"]) + int(attente_s // c["pas_s"])) * c["prix_pas"]
    pourcent = 100 + (MAJORATION_NUIT if nuit(heure) else 0) + (c["clim"] if clim else 0)
    return math.floor(base * pourcent / 100 + 0.5) + (c["supplement_aeroport"] if aeroport else 0) + bagages * BAGAGE


def prix_place(bareme: tuple, km: float, bagages: int = 0) -> int:
    """Prix d'une place en taxi collectif ou rural, en millimes."""
    tranches, par_km = bareme
    for maxi, prix in tranches:
        if km <= maxi:
            return prix + bagages * BAGAGE
    return round(km * par_km) + bagages * BAGAGE


def dt_(millimes: int) -> float:
    return round(millimes / 1000, 3)


def texte_dt(valeur: float) -> str:
    """14.482 -> « 14,482 DT » (notation tunisienne)."""
    return f"{valeur:.3f}".replace(".", ",") + " DT"


# ------------------------------------------------------------------ lieux et route
def _aeroport(texte: str) -> dict | None:
    mots = transport._mots(texte)
    cle = normaliser(texte).strip()
    for code, (nom, lat, lon) in reservation.AEROPORTS.items():
        noms = transport._mots(nom)
        if cle == code.lower() or (("aeroport" in mots or "airport" in mots)
                                   and any(m in noms for m in mots if m not in ("aeroport", "airport"))):
            return {"nom": "Aéroport " + nom, "lat": lat, "lon": lon, "aeroport": True}
    return None


def situer(texte: str, pres_de: dict | None = None) -> dict:
    """{nom, lat, lon, aeroport} d'un lieu de départ ou d'arrivée.

    `pres_de` (l'autre bout de la course) départage les adresses qui existent dans plusieurs villes :
    il y a une avenue Habib-Bourguiba presque partout, on prend celle qui est près de l'autre point.
    """
    if not str(texte).strip():
        raise ValueError("Point de départ ou d'arrivée vide.")
    if lieu := _aeroport(texte):
        return lieu
    for chercher in (reservation._situer, transport._resoudre):
        try:
            r = chercher(texte)
            nom, lat, lon = (r if isinstance(r, tuple) else (r["nom"], r["lat"], r["lon"]))
            break
        except ValueError:
            continue
    else:
        nom, lat, lon = _celebre(texte) or _nominatim(texte, pres_de)
    proche = min(reservation.AEROPORTS.values(), key=lambda a: haversine_km(lat, lon, a[1], a[2]))
    return {"nom": nom, "lat": lat, "lon": lon,
            "aeroport": haversine_km(lat, lon, proche[1], proche[2]) <= RAYON_AEROPORT_KM}


# Noms fréquents dans les adresses tunisiennes, pour corriger une faute de frappe (« Gourguiba »).
VOCABULAIRE_ADRESSES = """bourguiba habib mohamed carthage liberte france paris marseille londres berges lac menzah ennasr
marsa goulette bardo medina kasbah marine zitouna farhat hached hedi chaker hannibal kheireddine pacha bab souika
saadoun bhar lazreg manar mutuelleville belvedere ariana manouba ben arous rades ezzahra hammam lif gammarth sidi bou
said sousse sfax monastir nabeul hammamet djerba avenue rue place boulevard route station gare port centre ville
""".split()


# Adresses connues de tous : sans ville précisée, c'est de celles-ci que parle un voyageur.
ADRESSES_CELEBRES = {
    "avenue habib bourguiba": ("Avenue Habib-Bourguiba (Tunis centre)", 36.7999, 10.1856),
    "avenue de france": ("Avenue de France (Tunis centre)", 36.7990, 10.1792),
    "bab bhar": ("Bab Bhar, porte de France (Tunis)", 36.7988, 10.1787),
    "place de la kasbah": ("Place de la Kasbah (Tunis)", 36.7997, 10.1702),
    "avenue mohamed v": ("Avenue Mohamed-V (Tunis)", 36.8100, 10.1880),
    "les berges du lac": ("Les Berges du Lac (Tunis)", 36.8350, 10.2389),
}
VILLES_ADRESSE = {"tunis", "sousse", "sfax", "monastir", "nabeul", "hammamet", "ariana", "bardo", "marsa", "djerba",
                  "bizerte", "kairouan", "gabes", "mahdia", "tozeur", "gafsa", "beja", "jendouba", "kef", "zarzis", "manouba"}


def _celebre(texte: str) -> tuple[str, float, float] | None:
    t = " ".join(re.findall(r"[a-z0-9]+", (_corriger(texte) or normaliser(texte)).replace("-", " ")))
    mots = set(t.split())
    for cle, valeur in ADRESSES_CELEBRES.items():
        if cle in t and not (mots - set(cle.split())) & (VILLES_ADRESSE - {"tunis"}):
            return valeur
    return None


def _corriger(texte: str) -> str | None:
    """Même texte avec les mots mal orthographiés remplacés par le nom fréquent le plus proche, ou None."""
    import difflib
    mots, change = normaliser(texte).split(), False
    for i, mot in enumerate(mots):
        if len(mot) >= 4 and mot not in VOCABULAIRE_ADRESSES:
            proche = difflib.get_close_matches(mot, VOCABULAIRE_ADRESSES, n=1, cutoff=0.8)
            if proche:
                mots[i], change = proche[0], True
    return " ".join(mots) if change else None


def _nominatim(texte: str, pres_de: dict | None = None) -> tuple[str, float, float]:
    """Adresse ou lieu quelconque en Tunisie (OpenStreetMap), une requête par seconde au plus.

    Essais : près de l'autre point, puis partout ; avec le texte donné, puis corrigé, puis suivi de « Tunis ».
    """
    global _dernier_nominatim
    corrige = _corriger(texte)
    textes = [texte] + ([corrige] if corrige else []) + [(corrige or texte) + ", Tunis"]
    zones = ([(pres_de["lon"] - .3, pres_de["lat"] + .25, pres_de["lon"] + .3, pres_de["lat"] - .25)] if pres_de else []) + [None]
    for zone in zones:
        for essai in textes:
            cle = normaliser(essai) + str(zone)
            if cle not in _cache_lieux:
                time.sleep(max(0.0, 1.0 - (time.time() - _dernier_nominatim)))
                _dernier_nominatim = time.time()
                params = {"q": essai, "format": "json", "limit": 5, "countrycodes": "tn", "accept-language": "fr"}
                if zone:
                    params.update(viewbox=",".join(f"{v:.4f}" for v in zone), bounded=1)
                try:
                    r = _json(NOMINATIM + urlencode(params))
                except OSError:
                    r = []
                if r and pres_de:  # même nom dans plusieurs quartiers : le plus proche de l'autre point
                    r.sort(key=lambda x: haversine_km(pres_de["lat"], pres_de["lon"], float(x["lat"]), float(x["lon"])))
                _cache_lieux[cle] = r and {"nom": ", ".join(p.strip() for p in r[0]["display_name"].split(",")[:2]),
                                           "lat": float(r[0]["lat"]), "lon": float(r[0]["lon"])}
            if l := _cache_lieux[cle]:
                return l["nom"], l["lat"], l["lon"]
    raise ValueError(f"Adresse introuvable : {texte!r}. Demande au voyageur la ville ou un lieu connu tout proche.")


_cache_routes: dict[tuple, dict] = {}


def route(a: dict, b: dict) -> dict:
    """Distance (m), durée sans circulation (s) et tracé [[lat, lon], ...] ; vol d'oiseau si OSRM échoue."""
    cle = (a["lat"], a["lon"], b["lat"], b["lon"])
    if cle not in _cache_routes or not _cache_routes[cle]["osrm"]:
        _cache_routes[cle] = _route(a, b)
    return _cache_routes[cle]


def _route(a: dict, b: dict) -> dict:
    try:
        r = _json(f"{OSRM}{a['lon']},{a['lat']};{b['lon']},{b['lat']}?overview=full&geometries=geojson")["routes"][0]
        coords = [[lat, lon] for lon, lat in r["geometry"]["coordinates"]]
        pas = max(1, len(coords) // 300)  # tracé allégé pour la page
        return {"metres": r["distance"], "secondes": r["duration"], "trace": coords[::pas] + ([coords[-1]] if (len(coords) - 1) % pas else []),
                "methode": "route OpenStreetMap (OSRM)", "osrm": True}
    except (OSError, KeyError, IndexError, ValueError):
        km = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * 1.3
        return {"metres": km * 1000, "secondes": km / 40 * 3600, "trace": [[a["lat"], a["lon"]], [b["lat"], b["lon"]]],
                "methode": "estimation à vol d'oiseau (calcul routier indisponible)", "osrm": False}


# ------------------------------------------------------------------ louages
def louage(a: str, b: str) -> dict | None:
    """Prix exact d'une place en louage s'il figure dans louages.json (jamais calculé)."""
    import donnees_transport
    if officiel := donnees_transport.louage_pour_taxi(a, b):
        return officiel
    if not LOUAGES.exists():
        return None
    donnees = json.loads(LOUAGES.read_text(encoding="utf-8"))
    na, nb = normaliser(a), normaliser(b)
    for t in donnees.get("trajets", []):
        de, vers = normaliser(t["de"]), normaliser(t["vers"])
        if {de, vers} == {na, nb} or (de in na and vers in nb) or (de in nb and vers in na):
            return {"de": t["de"], "vers": t["vers"], "prix_place_dt": t["prix_dt"], "climatise": t.get("climatise"),
                    "source": donnees.get("source"), "date": donnees.get("date")}
    return None


# ------------------------------------------------------------------ outil
def _heure(heure: str | None) -> int:
    if heure:
        try:
            return int(str(heure).strip().lower().replace("h", ":").split(":")[0]) % 24
        except ValueError:
            raise ValueError(f"Heure illisible : {heure!r}. Format attendu : « 14:30 » ou « 22h ».") from None
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).hour  # heure de Tunis (UTC+1, sans heure d'été)


def _periode(h: int, semaine: bool = True) -> str:
    if nuit(h):
        return "nuit"
    return "pointe" if semaine and (7 <= h < 9 or 17 <= h < 19) else "jour"


def estimer_taxi(depart: str, arrivee: str, heure: str | None = None, bagages: int = 0,
                 type_taxi: str | None = None, prix_demande: float | None = None,
                 avec_trace: bool = False) -> dict:
    a = situer(depart)
    b = situer(arrivee, pres_de=a)
    if haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) < 0.1:
        raise ValueError("Départ et arrivée sont au même endroit.")
    h, bagages = _heure(heure), max(0, int(bagages or 0))
    r = route(a, b)
    km = r["metres"] / 1000
    periode = _periode(h)
    attentes = [r["secondes"] * f for f in CIRCULATION[periode]]
    prix = {}
    for t in COMPTEURS:
        for clim in ((False, True) if COMPTEURS[t]["clim"] else (False,)):
            p = [compteur(t, r["metres"], s, h, a["aeroport"], bagages, clim) for s in attentes]
            prix[t + ("_climatise" if clim else "")] = {
                "nom": COMPTEURS[t]["nom"] + (" climatisé" if clim else ""), "bas_dt": dt_(p[0]),
                "typique_dt": dt_(p[1]), "haut_dt": dt_(p[2])}
    resultat = {
        "depart": a["nom"], "arrivee": b["nom"], "distance_km": round(km, 1),
        "duree_min": {"bas": round((r["secondes"] + attentes[0]) / 60), "haut": round((r["secondes"] + attentes[2]) / 60)},
        "heure": h, "tarif_nuit": nuit(h), "depart_aeroport": a["aeroport"], "bagages": bagages,
        "prix_taxi": prix,
        "prix_par_place": {"taxi_collectif_dt": dt_(prix_place(COLLECTIF, km, bagages)),
                           "transport_rural_dt": dt_(prix_place(RURAL, km, bagages)),
                           "note": "Seulement s'il existe une ligne de taxi collectif ou rural sur ce trajet."},
        "louage": louage(a["nom"], b["nom"]) or louage(depart, arrivee)
                  or "Tarif de louage non disponible pour ce trajet (aucune estimation n'est faite).",
        "conseils": _conseils(a["aeroport"], nuit(h), bagages),
        "methode": r["methode"] + " ; circulation estimée selon l'heure, sans trafic en direct",
        "source": SOURCE_BAREME,
    }
    if prix_demande is not None:
        resultat["verdict"] = verdict(float(prix_demande), prix[type_taxi if type_taxi in prix else "individuel"])
    if avec_trace:
        resultat.update(trace=r["trace"], points={"depart": [a["lat"], a["lon"]], "arrivee": [b["lat"], b["lon"]]},
                        compteurs={t: {**c, "nuit": nuit(h)} for t, c in COMPTEURS.items()},
                        simulation={"metres": r["metres"], "roulage_s": r["secondes"], "attente_s": attentes[1],
                                    "circulation": CIRCULATION, "marge_abus": MARGE_ABUS, "bagage": BAGAGE,
                                    "majoration_nuit": MAJORATION_NUIT})
    return resultat


def verdict(demande_dt: float, fourchette: dict) -> dict:
    haut = fourchette["haut_dt"]
    if demande_dt <= haut:
        avis, niveau = "Prix normal pour ce trajet.", "normal"
    elif demande_dt <= haut * (1 + MARGE_ABUS):
        avis, niveau = "Un peu cher : demandez le compteur.", "cher"
    else:
        avis, niveau = (f"Abus probable : {texte_dt(demande_dt)} pour un compteur attendu entre {texte_dt(fourchette['bas_dt'])} "
                        f"et {texte_dt(haut)}. Exigez le compteur ou changez de taxi."), "abus"
    return {"prix_demande_dt": demande_dt, "reference": fourchette["nom"], "niveau": niveau, "avis": avis,
            "ecart_pct": round((demande_dt / fourchette["typique_dt"] - 1) * 100)}


def _conseils(aeroport: bool, de_nuit: bool, bagages: int) -> list[str]:
    c = ["Le compteur doit être allumé dès le départ : il affiche 0,900 DT dans un taxi jaune (1,350 DT en taxi touristique)."]
    if aeroport:
        c.append("Depuis la station de taxis de l'aéroport, le compteur démarre à 4,500 DT : c'est normal. "
                 "Un prix fixe annoncé sans compteur est en général bien plus cher.")
    c.append("Le tarif de nuit (+50 %) ne s'applique que de 21 h à 5 h." if not de_nuit
             else "Tarif de nuit en cours (+50 %, de 21 h à 5 h) : il est légal à cette heure.")
    c.append("Les bagages ne se paient (1 DT par pièce) qu'au-delà de 10 kg.")
    c.append("Le taxi touristique est plus cher que le taxi jaune : le jaune suffit pour une course en ville.")
    c.append("Suivez le trajet sur une carte : un détour se voit tout de suite.")
    return c


rag.enregistrer_outils([{
    "name": "estimer_taxi",
    "description": (
        "Estime une course de taxi en Tunisie d'après le barème officiel : distance, durée selon "
        "l'heure, prix au compteur du taxi jaune et du taxi touristique (fourchette), prix par place "
        "en taxi collectif ou rural, prix du louage s'il est connu, conseils contre les abus. À appeler "
        "pour toute question de prix ou de durée en taxi, et quand le voyageur dit ce qu'un chauffeur "
        "lui demande (prix_demande) : l'outil donne alors un verdict. Départ et arrivée acceptent un "
        "lieu de la base, une ville, un aéroport (« aéroport Tunis-Carthage »), une station ou une adresse."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "depart": {"type": "string", "description": "Point de départ (ex. « aéroport de Tunis », « Sidi Bou Saïd »)."},
            "arrivee": {"type": "string", "description": "Point d'arrivée."},
            "heure": {"type": "string", "description": "Heure de départ « HH:MM » ; par défaut l'heure actuelle à Tunis."},
            "bagages": {"type": "integer", "description": "Nombre de bagages de plus de 10 kg."},
            "type_taxi": {"type": "string", "enum": ["individuel", "touristique", "touristique_climatise"],
                          "description": "Taxi utilisé, pour le verdict (individuel = taxi jaune, par défaut)."},
            "prix_demande": {"type": "number", "description": "Prix en dinars annoncé par le chauffeur, s'il y en a un."},
        },
        "required": ["depart", "arrivee"],
    },
}], {"estimer_taxi": estimer_taxi})
