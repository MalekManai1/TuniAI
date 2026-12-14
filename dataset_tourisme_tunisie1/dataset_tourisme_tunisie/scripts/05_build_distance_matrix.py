"""
Matrice des distances entre lieux, pour que le planificateur regroupe les visites par jour.

- Mode par défaut : distance à vol d'oiseau (haversine) x 1.3 ≈ distance routière, et temps
  estimé à 70 km/h de moyenne. Aucune dépendance réseau.
- Mode --osrm : vraies durées routières via le serveur public OSRM (usage raisonnable).

Usage :
    python 05_build_distance_matrix.py          # estimation
    python 05_build_distance_matrix.py --osrm   # routier réel (pip install requests)
Sortie : data/matrice_distances.csv
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACES = json.loads((ROOT / "data" / "lieux_tunisie.json").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "matrice_distances.csv"


def haversine(a, b):
    r = 6371.0
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dp, dl = p2 - p1, math.radians(b["lon"] - a["lon"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def estimate():
    rows = []
    for a in PLACES:
        for b in PLACES:
            if a["id"] >= b["id"]:
                continue
            km = haversine(a, b) * 1.3
            rows.append([a["id"], b["id"], round(km, 1), round(km / 70 * 60), "estimation"])
    return rows


def osrm():
    import requests
    coords = ";".join(f"{p['lon']},{p['lat']}" for p in PLACES)
    r = requests.get(f"https://router.project-osrm.org/table/v1/driving/{coords}",
                     params={"annotations": "duration,distance"}, timeout=120)
    d = r.json()
    rows = []
    for i, a in enumerate(PLACES):
        for j, b in enumerate(PLACES):
            if i >= j:
                continue
            rows.append([a["id"], b["id"], round(d["distances"][i][j] / 1000, 1),
                         round(d["durations"][i][j] / 60), "osrm"])
    return rows


if __name__ == "__main__":
    rows = osrm() if "--osrm" in sys.argv else estimate()
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["depart_id", "arrivee_id", "distance_km", "duree_min", "methode"])
        w.writerows(rows)
    print(f"{len(rows)} paires écrites dans {OUT}")
