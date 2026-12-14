"""Explicabilité (XAI) et métriques RAG d'une réponse du chatbot.

Pour chaque réponse, trois blocs indépendants :

1. Explicabilité (XAI) : pourquoi la réponse est celle-là.
   - quelles recherches ont été lancées, par qui (l'application, sur une intention détectée dans le
     message, ou le modèle) et sur quelle source de données ;
   - pour chaque document retrouvé, son score et les mots de la question qui l'ont fait remonter ;
   - pour chaque chiffre de la réponse, le résultat d'outil d'où il vient.

2. Métriques de retrieval (la recherche) : nombre de documents, score maximal et moyen, part au-dessus
   du seuil de pertinence, recherches exactes réussies (tarif, horaire, course de taxi).

3. Métriques de génération (la rédaction) :
   - fidélité : part des chiffres de la réponse retrouvés dans les résultats des outils ;
   - lieux hors contexte : sites de la base cités dans la réponse sans avoir été retrouvés
     (hallucination possible) ;
   - utilisation du contexte : part des documents retrouvés réellement repris dans la réponse ;
   - pertinence : similarité entre la question et la réponse.

Ces mesures ne demandent aucun appel à un modèle : elles sont calculées sur les données réelles du tour.
"""
from __future__ import annotations

import json
import re

from sklearn.metrics.pairwise import cosine_similarity

import rag
from rag import LIEUX, normaliser

# Source de données de chaque outil (affichée dans le panneau d'explication).
SOURCES = {
    "rechercher_lieux": "base des 48 sites touristiques (lieux_tunisie.json), index TF-IDF",
    "planifier_itineraire": "matrice des distances entre sites (matrice_distances.csv)",
    "calculer_trajet": "matrice des distances entre sites (matrice_distances.csv)",
    "rechercher_hotels": "catalogue d'hôtels TunisieBooking (avril 2025) et OpenStreetMap",
    "offres_hotels": "prix en direct Xotelo (TripAdvisor)",
    "rechercher_restaurants": "restaurants OpenStreetMap",
    "location_voiture": "liens de comparateurs (Skyscanner, Kayak)",
    "convertir_devise": "taux du jour ExchangeRate-API",
    "trajet_transport_commun": "réseau métro, TGM et RFR OpenStreetMap",
    "lignes_transport": "réseau métro, TGM et RFR OpenStreetMap",
    "estimer_taxi": "barème officiel des taxis, itinéraire OSRM",
    "tarif_louage": "tarifs officiels des louages (transport.tn)",
    "horaires_train": "horaires SNCFT relevés",
    "rechercher_infos_transport": "fiches pratiques (destination-tunis.fr) et grilles Transtu",
}
# Intention détectée dans le message -> ce qui a déclenché la recherche automatique.
DECLENCHEURS = {
    "taxi": "le message parle de taxi", "louage": "le message parle de louage",
    "train": "le message parle de train", "devise": "le message demande une conversion de devises",
    "infos_transport": "question pratique sur un transport", "transport": "trajet en transport en commun demandé",
    "route": "trajet demandé", "reservation": "le voyageur veut réserver", "voiture": "location de voiture demandée",
}
# Outils déclenchés par une intention (les autres viennent de l'état du voyage : région, durée, dates).
INTENTION_DE_OUTIL = {
    "estimer_taxi": "taxi", "tarif_louage": "louage", "horaires_train": "train", "convertir_devise": "devise",
    "rechercher_infos_transport": "infos_transport", "trajet_transport_commun": "transport",
    "calculer_trajet": "route", "offres_hotels": "reservation", "location_voiture": "voiture",
}
RECHERCHES_EXACTES = {"tarif_louage", "horaires_train", "estimer_taxi", "convertir_devise", "trajet_transport_commun",
                      "calculer_trajet", "planifier_itineraire", "offres_hotels", "location_voiture"}
_VIDES = set("""le la les un une des du de d l et ou a au aux en dans sur pour par avec sans ce cet cette ces mon ma mes
ton ta tes son sa ses je tu il elle on nous vous ils elles me te se qui que quoi dont est sont etre avoir ai as
veux voudrais peux faire fais combien comment quel quelle quels quelles prix tres plus moins bien bonjour merci svp
the is are a an of to from in on for and or what how much many can could would i my me please want need""".split())


# --------------------------------------------------------------------------- outils
def _mots(texte: str) -> list[str]:
    return [m for m in re.findall(r"[a-z0-9]+", normaliser(texte)) if len(m) >= 3 and m not in _VIDES]


def _mots_communs(question: str, document: str) -> list[str]:
    """Mots de la question présents dans le document (début de mot, pour « plages » ~ « plage »)."""
    doc = set(_mots(document))
    communs = []
    for m in dict.fromkeys(_mots(question)):
        racine = m[:5] if len(m) > 5 else m
        if any(d.startswith(racine) for d in doc):
            communs.append(m)
    return communs


def _texte_lieu(lieu_id: str) -> str:
    l = LIEUX.get(lieu_id, {})
    return " ".join([l.get("nom", ""), l.get("ville", ""), rag.CHUNKS.get(lieu_id, l.get("description", "")),
                     " ".join(l.get("categories", [])), " ".join(l.get("tags", [])).replace("_", " ")])


def _nombres(valeur, sortie: list) -> list:
    """Tous les nombres d'un résultat d'outil (JSON imbriqué), y compris dans les textes."""
    if isinstance(valeur, bool):
        return sortie
    if isinstance(valeur, (int, float)):
        sortie.append(float(valeur))
    elif isinstance(valeur, str):
        sortie += [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", valeur)]
    elif isinstance(valeur, dict):
        for v in valeur.values():
            _nombres(v, sortie)
    elif isinstance(valeur, list):
        for v in valeur:
            _nombres(v, sortie)
    return sortie


_CHIFFRE = re.compile(r"(?<![\w.,])(\d{1,3}(?:[  ]\d{3})+|\d+)(?:[.,](\d+))?(?![\w])"
                      r"(?:\s*(km|min|minutes?|h|heures?|dt|tnd|dinars?|€|eur|euros?|%|nuits?|arrets?|jours?))?",
                      re.IGNORECASE)
_HEURE = re.compile(r"\b([01]?\d|2[0-3])\s?[:h]\s?([0-5]\d)\b")


def _chiffres_reponse(texte: str) -> list[tuple[str, float]]:
    """Chiffres porteurs d'information : décimaux, nombres d'au moins 10, ou suivis d'une unité.
    « Jour 1 », « 2 conseils » ne sont pas des affirmations vérifiables ; les heures sont traitées à part."""
    sans_heures = _HEURE.sub(" ", texte)
    chiffres = []
    for m in _CHIFFRE.finditer(sans_heures):
        entier, decimales, unite = m.group(1).replace(" ", "").replace(" ", ""), m.group(2), m.group(3)
        valeur = float(entier + ("." + decimales if decimales else ""))
        if decimales or unite or valeur >= 10:
            if 2000 <= valeur <= 2100 and not decimales and not unite:
                continue  # une année
            chiffres.append((m.group(0).strip(), valeur))
    return chiffres


def _verifie(valeur: float, connus: list[float]) -> float | None:
    """Nombre des résultats qui justifie `valeur` : égal, arrondi, ou en millimes (18,55 DT = 18550)."""
    for r in connus:
        for candidat in (r, r / 1000, r * 1000):
            if abs(candidat - valeur) <= max(0.011, 0.005 * abs(candidat)) or round(candidat) == valeur:
                return r
    return None


def _lieux_cites(texte: str) -> set[str]:
    t = normaliser(texte)
    trouves = set()
    for lieu_id, l in LIEUX.items():
        nom = normaliser(l["nom"])
        mots = [m for m in re.findall(r"[a-z]{5,}", nom) if m not in {"medina", "musee", "national", "archeologique",
                                                                     "antique", "oasis", "palmeraie", "gorges"}]
        if nom in t or (mots and all(re.search(r"\b" + m + r"\b", t) for m in mots[:2])):
            trouves.add(lieu_id)
    return trouves


# --------------------------------------------------------------------------- explication
def expliquer(question: str, texte: str, outils: list[dict], automatiques: set[str] | None = None,
              intentions: set[str] | None = None) -> dict:
    """Explication et métriques d'un tour. `outils` : [{nom, arguments, resultat, erreur}] dans l'ordre."""
    automatiques, intentions = automatiques or set(), intentions or set()
    resultats = []
    for o in outils:
        try:
            donnees = None if o["erreur"] else json.loads(o["resultat"])
        except ValueError:
            donnees = None
        resultats.append((o, donnees))

    # 1. Explicabilité : décisions et documents.
    decisions = []
    for o, donnees in resultats:
        cle = o["nom"] + json.dumps(o["arguments"], sort_keys=True, ensure_ascii=False, default=str)
        auto = cle in automatiques
        intention = INTENTION_DE_OUTIL.get(o["nom"])
        if auto:
            pourquoi = DECLENCHEURS.get(intention, "région, durée ou dates connues dans la mémoire du voyage") \
                if intention in intentions or intention is None else "mémoire du voyage"
        else:
            pourquoi = "demandé par le modèle pendant sa réponse"
        nb = (len(donnees) if isinstance(donnees, list) else len(donnees.get("hotels", donnees.get("offres", donnees.get(
            "tarifs", donnees.get("trains", [])))) or []) if isinstance(donnees, dict) else 0)
        decisions.append({"outil": o["nom"], "par": "application" if auto else "modèle", "pourquoi": pourquoi,
                          "source": SOURCES.get(o["nom"], "outil interne"), "arguments": o["arguments"],
                          "statut": "échec" if o["erreur"] else "réussi", "resultats": nb})

    documents = []
    for o, donnees in resultats:
        if donnees is None:
            continue
        requete = o["arguments"].get("requete") or o["arguments"].get("question") or question
        if o["nom"] == "rechercher_lieux":
            for l in donnees:
                documents.append({"titre": l["nom"], "outil": o["nom"], "score": l["pertinence"], "id": l["id"],
                                  "mots": _mots_communs(requete, _texte_lieu(l["id"]))})
        elif o["nom"] == "rechercher_infos_transport":
            for f in donnees:
                documents.append({"titre": f"{f['titre']} — {f['section']}", "outil": o["nom"], "score": f["pertinence"],
                                  "mots": _mots_communs(requete, f["titre"] + " " + f["extrait"]), "url": f["url"],
                                  "_contenu": f["extrait"]})

    # Chiffres de la réponse et leur origine.
    connus_par_outil = [(o["nom"], _nombres(d, [])) for o, d in resultats if d is not None]
    textes_resultats = " ".join(o["resultat"] for o, d in resultats if d is not None)
    chiffres = []
    for brut, valeur in _chiffres_reponse(texte):
        origine = next((nom for nom, connus in connus_par_outil if _verifie(valeur, connus) is not None), None)
        if origine is None and _verifie(valeur, _nombres(question, [])) is not None:
            origine = "question du voyageur"
        chiffres.append({"chiffre": brut, "source": origine})
    for h, m in _HEURE.findall(texte):
        heure = f"{int(h):02d}:{m}"
        chiffres.append({"chiffre": heure, "source": "horaires_train" if heure in textes_resultats else
                         ("question du voyageur" if heure in _HEURE.sub(lambda x: f"{int(x[1]):02d}:{x[2]}", question)
                          else None)})

    # 2. Métriques de retrieval.
    scores = [d["score"] for d in documents]
    exactes = [d for d in decisions if d["outil"] in RECHERCHES_EXACTES]
    retrieval = {
        "documents": len(documents),
        "score_max": round(max(scores), 3) if scores else None,
        "score_moyen": round(sum(scores) / len(scores), 3) if scores else None,
        "part_pertinents": round(sum(s >= rag.SEUIL_PERTINENCE for s in scores) / len(scores), 2) if scores else None,
        "seuil": rag.SEUIL_PERTINENCE,
        "recherches_exactes": len(exactes),
        "recherches_exactes_reussies": sum(d["statut"] == "réussi" for d in exactes),
        "echecs": sum(d["statut"] == "échec" for d in decisions),
    }

    # 3. Métriques de génération.
    verifiables = [c for c in chiffres if c["source"] != "question du voyageur"]
    fideles = [c for c in verifiables if c["source"]]
    retrouves = {d["id"] for d in documents if "id" in d}
    for o, donnees in resultats:  # lieux présents dans tous les résultats (itinéraire, trajets, fiches, hôtels…)
        if donnees is not None:
            retrouves |= {i for i in LIEUX if i in o["resultat"]} | _lieux_cites(o["resultat"])
    cites = _lieux_cites(texte)
    hors_contexte = sorted(LIEUX[i]["nom"] for i in cites - retrouves - _lieux_cites(question))
    noms_documents = [d for d in documents if "id" in d] or documents
    mots_reponse = set(_mots(texte))

    def repris_dans_reponse(d: dict) -> bool:
        if "id" in d:
            return d["id"] in cites
        contenu = {m for m in _mots(d.get("_contenu", "")) if len(m) >= 5}
        return bool(contenu) and len(contenu & mots_reponse) / len(contenu) >= 0.15
    repris = [d for d in noms_documents if repris_dans_reponse(d)]
    try:
        v = rag.INDEX.vectoriseur.transform([normaliser(question), normaliser(texte)])
        pertinence = round(float(cosine_similarity(v[0], v[1])[0, 0]), 3)
    except ValueError:
        pertinence = None
    generation = {
        "chiffres": len(verifiables),
        "chiffres_justifies": len(fideles),
        "fidelite": round(len(fideles) / len(verifiables), 2) if verifiables else None,
        "chiffres_non_justifies": [c["chiffre"] for c in verifiables if not c["source"]],
        "lieux_cites": len(cites),
        "lieux_hors_contexte": hors_contexte,
        "utilisation_contexte": round(len(repris) / len(noms_documents), 2) if noms_documents else None,
        "pertinence_question": pertinence,
        "longueur_mots": len(texte.split()),
    }
    return {
        "xai": {"intentions": sorted(intentions), "decisions": decisions,
                "documents": [{k: v for k, v in d.items() if not k.startswith("_")}
                              for d in sorted(documents, key=lambda d: -d["score"])[:8]],
                "chiffres": chiffres[:20]},
        "retrieval": retrieval,
        "generation": generation,
    }
