"""Conversion de devises pour le voyageur.

Deux services :
- REST Countries (https://restcountries.com, clé RESTCOUNTRIES_API_KEY) : trouve la monnaie
  d'un pays à partir de son nom (« Canada » -> CAD). Il ne fournit pas de taux de change.
- open.er-api.com (ExchangeRate-API, gratuit et sans clé, mis à jour une fois par jour) :
  fournit les taux, dinar tunisien compris.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode

import rag

PAYS = "https://api.restcountries.com/countries/v5?"
TAUX = "https://open.er-api.com/v6/latest/"
DUREE_CACHE_S = 6 * 3600  # les taux ne changent qu'une fois par jour

_cache_taux: dict[str, tuple[float, dict]] = {}
_cache_pays: dict[str, dict] = {}


def _json(url: str, entetes: dict | None = None) -> dict:
    """GET JSON. Isolé dans une fonction pour être remplacé dans les tests."""
    requete = urllib.request.Request(url, headers={"User-Agent": "chatbot-tourisme-tunisie (prototype)",
                                                   **(entetes or {})})
    with urllib.request.urlopen(requete, timeout=30) as reponse:
        return json.load(reponse)


def _taux(base: str) -> dict:
    """Taux de change depuis `base`, gardés en mémoire quelques heures."""
    if base in _cache_taux and time.time() - _cache_taux[base][0] < DUREE_CACHE_S:
        return _cache_taux[base][1]
    try:
        donnees = _json(TAUX + base)
    except urllib.error.HTTPError:
        raise ValueError(f"Devise inconnue : {base}.") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"Le service de taux de change ne répond pas : {e}.") from None
    if donnees.get("result") != "success":
        raise ValueError(f"Devise inconnue : {base}.")
    _cache_taux[base] = (time.time(), donnees)
    return donnees


def _devise(texte: str) -> dict:
    """Interprète un code de devise (EUR) ou un nom de pays (Canada). Renvoie {code, nom, pays}."""
    texte = texte.strip()
    if re.fullmatch(r"[A-Za-z]{3}", texte) and texte.upper() in _taux("TND")["rates"]:
        return {"code": texte.upper(), "nom": None, "pays": None}
    cle = rag.normaliser(texte)
    if cle not in _cache_pays:
        jeton = os.environ.get("RESTCOUNTRIES_API_KEY")
        if not jeton:
            raise ValueError(f"{texte!r} n'est pas un code de devise. Donne un code à trois lettres (EUR, USD, "
                             "TND) : la recherche par pays demande la clé RESTCOUNTRIES_API_KEY.")
        try:
            pays = _json(PAYS + urlencode({"q": texte}), {"Authorization": f"Bearer {jeton}"})["data"]["objects"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ValueError(f"La recherche du pays {texte!r} a échoué ({e}). Donne un code de devise à "
                             "trois lettres (EUR, USD, TND).") from None
        pays = [p for p in pays if p.get("currencies")]
        if not pays:
            raise ValueError(f"Pays ou devise introuvable : {texte!r}. Donne un code à trois lettres (EUR, USD, TND).")
        monnaie = pays[0]["currencies"][0]
        noms = pays[0]["names"]
        _cache_pays[cle] = {"code": monnaie["code"], "nom": monnaie.get("name"),
                            "pays": (noms.get("translations", {}).get("fra") or {}).get("common") or noms["common"]}
    return _cache_pays[cle]


def convertir_devise(montant: float, de: str, vers: str) -> dict:
    if montant < 0:
        raise ValueError("Le montant doit être positif.")
    source, cible = _devise(de), _devise(vers)
    donnees = _taux(source["code"])
    if cible["code"] not in donnees["rates"]:
        raise ValueError(f"Pas de taux disponible vers {cible['code']}.")
    taux = donnees["rates"][cible["code"]]
    return {
        "montant": montant, "de": source["code"], "vers": cible["code"],
        "resultat": round(montant * taux, 2), "taux": round(taux, 6),
        "devise_source": source, "devise_cible": cible,
        "taux_du": donnees.get("time_last_update_utc"),
        "note": ("Taux de marché du jour (ExchangeRate-API), donné à titre indicatif : les banques et bureaux "
                 "de change appliquent une marge. Le dinar tunisien ne s'achète et ne se revend qu'en Tunisie."),
    }


rag.enregistrer_outils([{
    "name": "convertir_devise",
    "description": (
        "Convertit un montant d'une monnaie à une autre au taux du jour. La base donne les prix d'hôtels en "
        "dinars tunisiens (TND) ou en euros (EUR) : utilise cet outil pour les exprimer dans la monnaie du "
        "voyageur, ou pour toute question de taux de change ou de budget. « de » et « vers » acceptent un "
        "code de devise (TND, EUR, USD) ou un nom de pays (« Canada », « Maroc »). Ne calcule jamais une "
        "conversion de tête."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "montant": {"type": "number", "description": "Montant à convertir."},
            "de": {"type": "string", "description": "Devise ou pays de départ (ex. TND, « Tunisie »)."},
            "vers": {"type": "string", "description": "Devise ou pays d'arrivée (ex. EUR, « Canada »)."},
        },
        "required": ["montant", "de", "vers"],
    },
}], {"convertir_devise": convertir_devise})
