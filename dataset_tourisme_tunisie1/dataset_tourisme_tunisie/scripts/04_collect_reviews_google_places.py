"""
Avis voyageurs via Google Places API (New) — API officielle, jusqu'à 5 avis par lieu.

- Clé : console Google Cloud, activer "Places API (New)". Un crédit gratuit mensuel existe,
  au-delà c'est payant : surveille la facturation.
- Les conditions Google Maps Platform limitent la mise en cache durable du contenu
  (hors place_id). Pour un prototype étudiant : collecte ponctuelle, usage interne,
  attribution "Google" affichée, et rafraîchissement plutôt qu'archivage.

Usage :
    export GOOGLE_MAPS_API_KEY="ta_cle"
    pip install requests
    python 04_collect_reviews_google_places.py
Sortie : data/avis_google.jsonl
"""
import json
import os
import time
from pathlib import Path

import requests

KEY = os.environ["GOOGLE_MAPS_API_KEY"]
ROOT = Path(__file__).resolve().parent.parent
PLACES = json.loads((ROOT / "data" / "lieux_tunisie.json").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "avis_google.jsonl"


def find_place(name, lat, lon):
    r = requests.post(
        "https://places.googleapis.com/v1/places:searchText",
        headers={"X-Goog-Api-Key": KEY, "X-Goog-FieldMask": "places.id,places.displayName,places.rating,places.userRatingCount"},
        json={"textQuery": f"{name}, Tunisie", "languageCode": "fr",
              "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lon}, "radius": 5000}}},
        timeout=20,
    )
    places = r.json().get("places", [])
    return places[0] if places else None


def get_details(place_id, lang):
    r = requests.get(
        f"https://places.googleapis.com/v1/places/{place_id}",
        headers={"X-Goog-Api-Key": KEY,
                 "X-Goog-FieldMask": "id,rating,userRatingCount,reviews,regularOpeningHours,editorialSummary"},
        params={"languageCode": lang}, timeout=20,
    )
    return r.json()


def main():
    with OUT.open("w", encoding="utf-8") as f:
        for p in PLACES:
            place = find_place(p["nom"], p["lat"], p["lon"])
            if not place:
                print(f"[introuvable] {p['nom']}")
                continue
            for lang in ("fr", "en"):
                d = get_details(place["id"], lang)
                for rv in d.get("reviews", []):
                    f.write(json.dumps({
                        "lieu_id": p["id"], "lieu": p["nom"], "google_place_id": place["id"],
                        "langue": lang, "note": rv.get("rating"),
                        "texte": (rv.get("text") or {}).get("text"),
                        "date": rv.get("publishTime"),
                        "note_moyenne_lieu": d.get("rating"), "nb_avis_lieu": d.get("userRatingCount"),
                        "source": "Google Places API",
                    }, ensure_ascii=False) + "\n")
                time.sleep(0.2)
            print(f"[ok] {p['nom']}")


if __name__ == "__main__":
    main()
