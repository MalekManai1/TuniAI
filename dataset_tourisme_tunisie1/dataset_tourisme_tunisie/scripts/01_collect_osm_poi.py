"""
Collecte des points d'intérêt touristiques de Tunisie depuis OpenStreetMap (Overpass API).
Licence des données : ODbL (citer "© OpenStreetMap contributors").

Usage :
    pip install requests pandas
    python 01_collect_osm_poi.py
Sortie : data/osm_poi_tunisie.csv
"""
import time
from pathlib import Path

import pandas as pd
import requests

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OUT = Path(__file__).resolve().parent.parent / "data" / "osm_poi_tunisie.csv"

# Catégories utiles pour un itinéraire touristique
QUERY = """
[out:json][timeout:300];
area["ISO3166-1"="TN"][admin_level=2]->.tn;
(
  nwr["tourism"~"attraction|museum|viewpoint|artwork|zoo|theme_park|gallery|hotel|guest_house|camp_site|hostel"](area.tn);
  nwr["historic"~"archaeological_site|castle|fort|monument|ruins|city_gate|memorial"](area.tn);
  nwr["natural"~"beach|peak|cave_entrance|spring"]["name"](area.tn);
  nwr["leisure"~"park|nature_reserve|water_park|beach_resort"]["name"](area.tn);
  nwr["boundary"="protected_area"]["name"](area.tn);
  nwr["amenity"="restaurant"]["cuisine"~"tunisian|regional|seafood"](area.tn);
);
out center tags;
"""

KEEP_TAGS = [
    "name", "name:fr", "name:en", "name:ar", "tourism", "historic", "natural",
    "leisure", "amenity", "cuisine", "stars", "opening_hours", "fee", "website",
    "wikipedia", "wikidata", "addr:city", "heritage", "description",
]


def main():
    print("Requête Overpass en cours (1 à 3 minutes)…")
    for attempt in range(3):
        r = requests.post(OVERPASS_URL, data={"data": QUERY}, timeout=400)
        if r.status_code == 200:
            break
        print(f"Erreur {r.status_code}, nouvel essai dans 30 s")
        time.sleep(30)
    r.raise_for_status()

    rows = []
    for el in r.json()["elements"]:
        tags = el.get("tags", {})
        if not tags.get("name"):
            continue
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        row = {"osm_id": f"{el['type']}/{el['id']}", "lat": lat, "lon": lon}
        row.update({t: tags.get(t) for t in KEEP_TAGS})
        rows.append(row)

    df = pd.DataFrame(rows).drop_duplicates(subset=["name", "lat", "lon"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"{len(df)} POI enregistrés dans {OUT}")
    print(df[["tourism", "historic", "natural"]].notna().sum())


if __name__ == "__main__":
    main()
