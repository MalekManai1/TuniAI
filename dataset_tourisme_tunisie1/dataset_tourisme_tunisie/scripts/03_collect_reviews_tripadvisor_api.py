"""
Avis voyageurs via l'API officielle TripAdvisor Content API (pas de scraping).

- Inscription : https://tripadvisor-content-api.readme.io/  (5 000 appels gratuits / mois,
  carte bancaire demandée ; le dépassement est facturé -> fixe une limite).
- L'API renvoie quelques avis récents par établissement, pas tout l'historique.
- Attribution TripAdvisor obligatoire si tu affiches les avis dans le chatbot.
- Le pseudo des auteurs n'est PAS conservé (minimisation des données personnelles).

Exemples :
    export TRIPADVISOR_API_KEY="ta_cle"
    python 03_collect_reviews_tripadvisor_api.py                                   # sites touristiques
    python 03_collect_reviews_tripadvisor_api.py --source hebergements --etoiles-min 3 --limit 100
    python 03_collect_reviews_tripadvisor_api.py --source restaurants --ville Djerba
    python 03_collect_reviews_tripadvisor_api.py --source tout --limit 200 --oui
Relancer la même commande reprend là où le script s'est arrêté.
Sortie par défaut : data/avis_tripadvisor.jsonl
"""
import json
import os
import time

import requests

from sources_etablissements import parse_args, select

BASE = "https://api.content.tripadvisor.com/api/v1"
KEY = os.environ.get("TRIPADVISOR_API_KEY") or exit("Définis TRIPADVISOR_API_KEY")
HEADERS = {"accept": "application/json"}
CATEGORY = {"hebergement": "hotels", "restaurant": "restaurants", "attraction": "attractions"}
LANGS = ("fr", "en")


def search_location(item):
    params = {"key": KEY, "searchQuery": f"{item['nom']} {item['ville']}".strip(),
              "latLong": f"{item['lat']},{item['lon']}", "radius": 2, "radiusUnit": "km",
              "category": CATEGORY[item["categorie"]], "language": "fr"}
    r = requests.get(f"{BASE}/location/search", headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    data = r.json().get("data", [])
    return data[0] if data else None


def get_reviews(location_id, lang):
    r = requests.get(f"{BASE}/location/{location_id}/reviews", headers=HEADERS, timeout=20,
                     params={"key": KEY, "language": lang})
    r.raise_for_status()
    return r.json().get("data", [])


def main():
    args = parse_args("avis_tripadvisor.jsonl")
    todo = select(args, calls_per_item=1 + len(LANGS))
    n_reviews = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo, 1):
            try:
                loc = search_location(item)
                rows = []
                if loc:
                    for lang in LANGS:
                        for rv in get_reviews(loc["location_id"], lang):
                            rows.append({
                                "etablissement_id": item["id"], "etablissement": item["nom"],
                                "categorie": item["categorie"], "ville": item["ville"],
                                "tripadvisor_id": loc["location_id"], "nom_tripadvisor": loc.get("name"),
                                "langue": lang, "note": rv.get("rating"), "titre": rv.get("title"),
                                "texte": rv.get("text"), "date": rv.get("published_date"),
                                "type_voyage": rv.get("trip_type"), "url": rv.get("url"),
                                "source": "TripAdvisor Content API",
                            })
                        time.sleep(0.3)
                # une ligne témoin même sans avis, pour que la reprise saute cet établissement
                rows = rows or [{"etablissement_id": item["id"], "etablissement": item["nom"],
                                 "categorie": item["categorie"], "texte": None,
                                 "statut": "trouve_sans_avis" if loc else "introuvable"}]
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_reviews += sum(1 for r in rows if r.get("texte"))
                print(f"[{i}/{len(todo)}] {item['nom']} : {sum(1 for r in rows if r.get('texte'))} avis")
            except requests.HTTPError as e:
                print(f"[{i}/{len(todo)}] {item['nom']} : erreur HTTP {e.response.status_code}")
                if e.response.status_code in (401, 403, 429):
                    print("Clé refusée ou quota atteint : arrêt.")
                    break
    print(f"\n{n_reviews} avis ajoutés dans {args.out}")


if __name__ == "__main__":
    main()
