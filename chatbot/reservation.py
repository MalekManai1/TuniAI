"""Offres d'hôtels en direct et liens de location de voiture.

Hôtels : API Xotelo (https://xotelo.com), gratuite et sans clé, qui relaie les prix des
agences en ligne affichés par TripAdvisor. La réservation elle-même se fait chez le
vendeur : on fournit un lien de recherche Booking.com prérempli.

Voitures : il n'existe pas d'API gratuite de location (celles de Skyscanner, Booking ou
Kayak sont réservées à leurs partenaires). On renvoie donc des liens de comparateurs
préremplis avec l'aéroport le plus proche et les dates, sans prix.
"""
from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import rag
from rag import LIEUX, haversine_km, normaliser
from transport import _contient, _mots

XOTELO = "https://data.xotelo.com/api/"
NB_HOTELS_INTERROGES = 8   # un appel de prix par hôtel : on reste raisonnable avec un service gratuit
RAYON_MAX_KM = 45

# Clés de localisation TripAdvisor utilisées par Xotelo : (clé, latitude, longitude).
DESTINATIONS = {
    "Tunis": ("g293758", 36.80, 10.18), "Gammarth": ("g297942", 36.91, 10.29),
    "La Marsa": ("g297946", 36.88, 10.32), "Carthage": ("g293754", 36.85, 10.33),
    "Hammamet": ("g297943", 36.40, 10.62), "Sousse": ("g295401", 35.83, 10.64),
    "Port El Kantaoui": ("g297952", 35.89, 10.59), "Monastir": ("g297949", 35.77, 10.83),
    "Mahdia": ("g297947", 35.50, 11.06), "El Jem": ("g293755", 35.30, 10.71),
    "Djerba": ("g297941", 33.81, 10.85), "Midoun": ("g297948", 33.81, 11.00),
    "Zarzis": ("g297945", 33.50, 11.11), "Matmata": ("g293756", 33.54, 9.97),
    "Tozeur": ("g293757", 33.92, 8.13), "Nefta": ("g297951", 33.87, 7.88),
    "Tabarka": ("g297953", 36.95, 8.76),
}
AEROPORTS = {
    "TUN": ("Tunis-Carthage", 36.851, 10.227), "DJE": ("Djerba-Zarzis", 33.875, 10.775),
    "MIR": ("Monastir Habib-Bourguiba", 35.758, 10.755), "NBE": ("Enfidha-Hammamet", 36.076, 10.439),
    "TOE": ("Tozeur-Nefta", 33.940, 8.111), "SFA": ("Sfax-Thyna", 34.718, 10.691),
    "TBJ": ("Tabarka-Aïn Draham", 36.980, 8.877), "GAF": ("Gafsa-Ksar", 34.422, 8.823),
    "GAE": ("Gabès-Matmata", 33.877, 9.918),
}


def _json(url: str) -> dict:
    """GET JSON. Isolé dans une fonction pour être remplacé dans les tests."""
    requete = urllib.request.Request(url, headers={"User-Agent": "chatbot-tourisme-tunisie (prototype)"})
    with urllib.request.urlopen(requete, timeout=30) as reponse:
        return json.load(reponse)


def _dates(debut: str, fin: str) -> tuple[dt.date, dt.date]:
    try:
        d1, d2 = dt.date.fromisoformat(debut), dt.date.fromisoformat(fin)
    except (TypeError, ValueError):
        raise ValueError("Dates attendues au format AAAA-MM-JJ (ex. 2026-12-10).") from None
    if d1 < dt.date.today():
        raise ValueError(f"La date de début {debut} est passée (nous sommes le {dt.date.today()}).")
    if d2 <= d1:
        raise ValueError("La date de fin doit être après la date de début.")
    return d1, d2


def _situer(texte: str) -> tuple[str, float, float]:
    """(nom, lat, lon) d'une destination, d'un aéroport ou d'un lieu de la base."""
    mots = _mots(texte)
    if lieu := LIEUX.get(texte.strip().upper()):
        return lieu["nom"], lieu["lat"], lieu["lon"]
    for nom, (_, lat, lon) in DESTINATIONS.items():
        if _mots(nom) == mots:
            return nom, lat, lon
    for code, (nom, lat, lon) in AEROPORTS.items():
        if normaliser(texte) == code.lower():
            return f"aéroport {nom}", lat, lon
    lieux = [l for l in LIEUX.values() if mots and _contient(mots, _mots(l["nom"] + " " + l["ville"]), flou=True)]
    if lieux:
        lieu = min(lieux, key=lambda l: len(_mots(l["nom"])))
        return lieu["nom"], lieu["lat"], lieu["lon"]
    for nom, (_, lat, lon) in DESTINATIONS.items():
        if mots and _contient(mots, _mots(nom), flou=True):
            return nom, lat, lon
    raise ValueError(
        f"Lieu inconnu : {texte!r}. Donne un identifiant de lieu (TUN-001) ou l'une de ces destinations : "
        f"{', '.join(DESTINATIONS)}."
    )


def offres_hotels(destination: str, date_arrivee: str, date_depart: str, adultes: int = 2,
                  prix_max_eur: float | None = None, k: int = 5) -> dict:
    arrivee, depart = _dates(date_arrivee, date_depart)
    nom, lat, lon = _situer(destination)
    distance, ville = min((haversine_km(lat, lon, la, lo), v) for v, (_, la, lo) in DESTINATIONS.items())
    if distance > RAYON_MAX_KM:
        raise ValueError(
            f"Pas de prix en direct autour de {nom} : la destination couverte la plus proche ({ville}) est à "
            f"{distance:.0f} km. Destinations couvertes : {', '.join(DESTINATIONS)}. Utilise rechercher_hotels."
        )
    cle = DESTINATIONS[ville][0]
    try:
        liste = _json(f"{XOTELO}list?" + urlencode({"location_key": cle, "limit": NB_HOTELS_INTERROGES,
                                                     "sort": "best_value"}))["result"]["list"]

        def prix(hotel: dict) -> dict:
            parametres = {"hotel_key": hotel["key"], "chk_in": arrivee, "chk_out": depart,
                          "currency": "EUR", "adults": adultes}
            try:
                tarifs = (_json(f"{XOTELO}rates?" + urlencode(parametres)).get("result") or {}).get("rates") or []
            except (OSError, ValueError):
                tarifs = []
            return {"hotel": hotel, "tarifs": sorted(tarifs, key=lambda t: t["rate"])}

        with ThreadPoolExecutor(max_workers=4) as executeur:
            resultats = list(executeur.map(prix, liste))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"Le service de prix d'hôtels (Xotelo) ne répond pas : {e}. "
                         "Utilise rechercher_hotels pour des prix indicatifs.") from None

    nuits = (depart - arrivee).days
    offres = []
    for r in resultats:
        hotel, tarifs = r["hotel"], r["tarifs"]
        if not tarifs or (prix_max_eur is not None and tarifs[0]["rate"] > prix_max_eur):
            continue
        avis = hotel.get("review_summary") or {}
        offres.append({
            "nom": hotel["name"], "type": hotel.get("accommodation_type"),
            "note_tripadvisor": avis.get("rating"), "nb_avis": avis.get("count"),
            "prix_nuit_eur": tarifs[0]["rate"], "total_sejour_eur": round(tarifs[0]["rate"] * nuits),
            "vendeur": tarifs[0]["name"],
            "autres_vendeurs": [{"vendeur": t["name"], "prix_nuit_eur": t["rate"]} for t in tarifs[1:4]],
            "lien_reservation": "https://www.booking.com/searchresults.fr.html?" + urlencode({
                "ss": f"{hotel['name']}, {ville}, Tunisie", "checkin": arrivee, "checkout": depart,
                "group_adults": adultes, "no_rooms": 1, "selected_currency": "EUR"}),
            "lien_avis": hotel.get("url"),
        })
    offres.sort(key=lambda o: o["prix_nuit_eur"])
    return {
        "destination": ville, "date_arrivee": str(arrivee), "date_depart": str(depart), "nuits": nuits,
        "adultes": adultes, "nb_hotels_interroges": len(resultats), "offres": offres[:k],
        "note": ("Prix par chambre et par nuit relevés à l'instant via Xotelo (source TripAdvisor), hors taxes "
                 "éventuelles ; ils peuvent changer. La réservation se fait sur le site du vendeur."),
    }


def location_voiture(lieu: str, date_debut: str, date_fin: str, age_conducteur: int = 30) -> dict:
    debut, fin = _dates(date_debut, date_fin)
    nom, lat, lon = _situer(lieu)
    distance, code = min((haversine_km(lat, lon, la, lo), c) for c, (_, la, lo) in AEROPORTS.items())
    return {
        "lieu": nom, "prise_en_charge": f"aéroport {AEROPORTS[code][0]} ({code})",
        "distance_aeroport_km": round(distance), "date_debut": str(debut), "date_fin": str(fin),
        "jours": (fin - debut).days,
        "liens": [
            {"site": "Skyscanner", "url": f"https://www.skyscanner.fr/carhire/results/{code}/{code}/"
                                          f"{debut}T10:00/{fin}T10:00/{age_conducteur}"},
            {"site": "Kayak", "url": f"https://www.kayak.fr/cars/{code}-a/{debut}/{fin}"},
        ],
        "note": ("Aucune API gratuite ne donne les prix de location : ces liens ouvrent la recherche "
                 "préremplie chez des comparateurs. Ne cite aucun prix de location."),
    }


_DATE = {"type": "string", "description": "Date au format AAAA-MM-JJ."}

rag.enregistrer_outils([
    {
        "name": "offres_hotels",
        "description": (
            "Prix d'hôtels en direct pour des dates précises, avec le vendeur le moins cher et un lien de "
            "réservation. À appeler dès que le voyageur donne des dates de séjour ou veut réserver. Sans "
            "dates, demande-les ou utilise rechercher_hotels (prix indicatifs d'avril 2025). Destinations "
            f"couvertes : {', '.join(DESTINATIONS)} ; un lieu de la base situé à proximité est accepté."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "destination": {"type": "string", "description": "Destination ou identifiant de lieu (TUN-032)."},
                "date_arrivee": _DATE, "date_depart": _DATE,
                "adultes": {"type": "integer", "description": "Nombre d'adultes (défaut 2)."},
                "prix_max_eur": {"type": "number", "description": "Prix maximal par nuit en euros."},
                "k": {"type": "integer", "description": "Nombre d'offres (défaut 5)."},
            },
            "required": ["destination", "date_arrivee", "date_depart"],
        },
    },
    {
        "name": "location_voiture",
        "description": (
            "Prépare une recherche de location de voiture : trouve l'aéroport tunisien le plus proche du "
            "lieu et renvoie des liens de comparateurs préremplis avec les dates. Ne renvoie pas de prix. "
            "À appeler quand le voyageur veut louer une voiture ; demande les dates si elles manquent."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "lieu": {"type": "string", "description": "Ville, destination, code d'aéroport ou identifiant de lieu."},
                "date_debut": _DATE, "date_fin": _DATE,
                "age_conducteur": {"type": "integer", "description": "Âge du conducteur (défaut 30)."},
            },
            "required": ["lieu", "date_debut", "date_fin"],
        },
    },
], {"offres_hotels": offres_hotels, "location_voiture": location_voiture})
