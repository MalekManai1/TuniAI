"""
Hébergements et restaurants de Tunisie avec leurs contacts publics
(téléphone, e-mail, site web, page Facebook, Instagram, horaires) depuis OpenStreetMap.

Source légale et ouverte : licence ODbL, citer « © OpenStreetMap contributors ».
Ce sont les coordonnées professionnelles que les établissements ou les contributeurs
ont publiées sur OSM : aucune page Facebook n'est aspirée.

Usage :
    pip install requests pandas openpyxl
    python 06_collect_hebergements_restaurants.py
Sorties :
    data/hebergements_tunisie.csv
    data/restaurants_tunisie.csv
    data/etablissements_tunisie.xlsx (deux onglets)
"""
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"

# Overpass rejette (406) les requêtes sans User-Agent identifiable : on en fournit un.
HEADERS = {"User-Agent": "TunisiaTourismRAG/0.1 (projet etudiant ESPRIT; contact: ton_email@exemple.com)"}
MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

QUERY = """
[out:json][timeout:600];
area["ISO3166-1"="TN"][admin_level=2]->.tn;
(
  nwr["tourism"~"^(hotel|guest_house|hostel|motel|apartment|chalet|camp_site|resort)$"](area.tn);
  nwr["amenity"="restaurant"](area.tn);
);
out center tags;
"""


def first(tags, keys):
    for k in keys:
        if tags.get(k):
            return tags[k]
    return ""


def normalize_facebook(v):
    if not v:
        return ""
    v = v.strip()
    if v.startswith("http"):
        return v
    return "https://www.facebook.com/" + v.lstrip("@/")


def fetch():
    for url in MIRRORS:
        for attempt in range(2):
            try:
                print(f"Requête sur {url} …")
                r = requests.post(url, data={"data": QUERY}, headers=HEADERS, timeout=700)
                if r.status_code == 200:
                    return r.json()["elements"]
                print(f"  statut {r.status_code}")
            except requests.RequestException as e:
                print(f"  erreur : {e}")
            time.sleep(20)
    raise SystemExit("Aucun serveur Overpass n'a répondu. Réessaie plus tard.")


def main():
    rows = []
    for el in fetch():
        t = el.get("tags", {})
        if not t.get("name"):
            continue
        rows.append({
            "osm_id": f"{el['type']}/{el['id']}",
            "categorie": "restaurant" if t.get("amenity") == "restaurant" else "hebergement",
            "type": t.get("tourism") or t.get("amenity"),
            "nom": t.get("name"),
            "nom_fr": t.get("name:fr", ""),
            "nom_ar": t.get("name:ar", ""),
            "ville": first(t, ["addr:city", "addr:town", "addr:village", "addr:suburb"]),
            "adresse": " ".join(x for x in [t.get("addr:housenumber"), t.get("addr:street")] if x),
            "lat": el.get("lat") or el.get("center", {}).get("lat"),
            "lon": el.get("lon") or el.get("center", {}).get("lon"),
            "etoiles": t.get("stars", ""),
            "cuisine": t.get("cuisine", ""),
            "telephone": first(t, ["phone", "contact:phone", "contact:mobile", "mobile"]),
            "email": first(t, ["email", "contact:email"]),
            "site_web": first(t, ["website", "contact:website", "url"]),
            "facebook": normalize_facebook(first(t, ["contact:facebook", "facebook"])),
            "instagram": first(t, ["contact:instagram", "instagram"]),
            "horaires": t.get("opening_hours", ""),
            "chambres": t.get("rooms", ""),
            "wikidata": t.get("wikidata", ""),
            "osm_url": f"https://www.openstreetmap.org/{el['type']}/{el['id']}",
        })

    df = pd.DataFrame(rows).drop_duplicates(subset=["nom", "lat", "lon"])
    OUT.mkdir(parents=True, exist_ok=True)
    heb = df[df.categorie == "hebergement"].sort_values(["ville", "nom"])
    res = df[df.categorie == "restaurant"].sort_values(["ville", "nom"])
    heb.to_csv(OUT / "hebergements_tunisie.csv", index=False, encoding="utf-8-sig")
    res.to_csv(OUT / "restaurants_tunisie.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT / "etablissements_tunisie.xlsx") as xw:
        heb.to_excel(xw, sheet_name="Hebergements", index=False)
        res.to_excel(xw, sheet_name="Restaurants", index=False)

    for name, part in (("Hébergements", heb), ("Restaurants", res)):
        print(f"\n{name} : {len(part)}")
        for col in ("telephone", "email", "site_web", "facebook", "instagram"):
            print(f"  avec {col:<10}: {(part[col] != '').sum()}")
    print("\nFichiers écrits dans", OUT)


if __name__ == "__main__":
    main()
