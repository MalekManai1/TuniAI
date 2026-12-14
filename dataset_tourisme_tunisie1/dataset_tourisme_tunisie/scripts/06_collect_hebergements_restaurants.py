"""
Hébergements et restaurants de Tunisie avec leurs contacts publics
(téléphone, e-mail, site web, page Facebook, Instagram, horaires) depuis OpenStreetMap.

Source légale et ouverte : licence ODbL, citer « © OpenStreetMap contributors ».
Ce sont les coordonnées professionnelles que les établissements ou les contributeurs
ont publiées sur OSM : aucune page Facebook n'est aspirée.

Usage :
    pip install requests pandas openpyxl osmium
    python 06_collect_hebergements_restaurants.py            # Overpass, puis Geofabrik si bloqué
    python 06_collect_hebergements_restaurants.py --geofabrik  # directement l'extrait Geofabrik

Si les serveurs Overpass sont injoignables (réseau filtré), le script télécharge
l'extrait OSM de la Tunisie sur Geofabrik (data/osm/tunisia-latest.osm.pbf, mis en cache)
et le lit localement avec pyosmium : même résultat, mêmes fichiers de sortie.
Sorties :
    data/hebergements_tunisie.csv
    data/restaurants_tunisie.csv
    data/etablissements_tunisie.xlsx (deux onglets)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"

# Overpass rejette (406) les requêtes sans User-Agent identifiable : on en fournit un.
HEADERS = {"User-Agent": "TunisiaTourismRAG/0.1 (projet etudiant ESPRIT; contact: necibitahaomar@gmail.com)"}
MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
GEOFABRIK_URL = "https://download.geofabrik.de/africa/tunisia-latest.osm.pbf"
PBF = OUT / "osm" / "tunisia-latest.osm.pbf"

TOURISM_TYPES = {"hotel", "guest_house", "hostel", "motel", "apartment", "chalet", "camp_site", "resort"}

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


def fetch_overpass():
    """Renvoie les éléments Overpass, ou None si aucun serveur n'est joignable."""
    for url in MIRRORS:
        for attempt in range(2):
            try:
                print(f"Requête sur {url} …")
                # connexion : 15 s (échec rapide si le réseau bloque) ; lecture : 700 s
                r = requests.post(url, data={"data": QUERY}, headers=HEADERS, timeout=(15, 700))
                if r.status_code == 200:
                    data = r.json()
                    if data.get("elements"):
                        return data["elements"]
                    # certains miroirs répondent 200 mais vide (index des zones incomplet, timeout interne)
                    print(f"  réponse vide {data.get('remark', '')[:120]}")
                    break
                print(f"  statut {r.status_code}")
            except requests.ConnectionError as e:
                print(f"  injoignable : {type(e).__name__}")
                break  # inutile de réessayer ce serveur
            except requests.RequestException as e:
                print(f"  erreur : {e}")
            time.sleep(20)
    return None


def download_pbf():
    if PBF.exists() and time.time() - PBF.stat().st_mtime < 7 * 86400:
        print(f"Extrait Geofabrik en cache : {PBF}")
        return
    PBF.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement de {GEOFABRIK_URL} …")
    tmp = PBF.with_suffix(".part")
    with requests.get(GEOFABRIK_URL, headers=HEADERS, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} Mo", end="")
    print()
    tmp.replace(PBF)


def fetch_geofabrik():
    """Lit l'extrait PBF et renvoie des éléments au même format qu'Overpass (out center tags)."""
    import osmium

    download_pbf()

    def wanted(tags):
        return tags.get("name") and (tags.get("tourism") in TOURISM_TYPES or tags.get("amenity") == "restaurant")

    def center(coords):
        coords = [c for c in coords if c is not None]
        if not coords:
            return {}
        return {"lat": sum(c[0] for c in coords) / len(coords), "lon": sum(c[1] for c in coords) / len(coords)}

    def loc(n):
        return (n.location.lat, n.location.lon) if n.location.valid() else None

    elements = []

    class Handler(osmium.SimpleHandler):
        def node(self, n):
            tags = {t.k: t.v for t in n.tags}
            if wanted(tags) and n.location.valid():
                elements.append({"type": "node", "id": n.id, "lat": n.location.lat,
                                 "lon": n.location.lon, "tags": tags})

        def way(self, w):
            tags = {t.k: t.v for t in w.tags}
            if wanted(tags):
                elements.append({"type": "way", "id": w.id, "center": center(loc(n) for n in w.nodes),
                                 "tags": tags})

        def area(self, a):
            if a.from_way():
                return  # déjà traité par way()
            tags = {t.k: t.v for t in a.tags}
            if wanted(tags):
                coords = [loc(n) for ring in a.outer_rings() for n in ring]
                elements.append({"type": "relation", "id": a.orig_id(), "center": center(coords),
                                 "tags": tags})

    print("Lecture de l'extrait OSM (1 à 2 minutes) …")
    Handler().apply_file(str(PBF), locations=True)
    return elements


def fetch(force_geofabrik=False):
    if not force_geofabrik:
        elements = fetch_overpass()
        if elements is not None:
            return elements
        print("\nOverpass injoignable : bascule sur l'extrait Geofabrik.\n")
    return fetch_geofabrik()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geofabrik", action="store_true", help="ignorer Overpass, utiliser l'extrait Geofabrik")
    args = ap.parse_args()

    rows = []
    for el in fetch(args.geofabrik):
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
