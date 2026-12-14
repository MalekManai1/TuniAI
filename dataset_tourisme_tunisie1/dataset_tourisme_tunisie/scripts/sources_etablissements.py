"""
Chargement commun des établissements à interroger pour les avis.

Sources possibles (--source) :
  lieux        -> data/lieux_tunisie.json          (sites touristiques, script de base)
  hebergements -> data/hebergements_tunisie.csv    (produit par le script 06)
  restaurants  -> data/restaurants_tunisie.csv     (produit par le script 06)
  tout         -> les trois
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _from_lieux():
    for p in json.loads((DATA / "lieux_tunisie.json").read_text(encoding="utf-8")):
        yield {"id": p["id"], "nom": p["nom"], "ville": p["ville"], "lat": p["lat"], "lon": p["lon"],
               "categorie": "attraction"}


def _from_csv(fname, categorie):
    path = DATA / fname
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lance d'abord 06_collect_hebergements_restaurants.py")
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("lat") or not r.get("lon"):
                continue
            yield {"id": r["osm_id"], "nom": r["nom"], "ville": r.get("ville", ""),
                   "lat": float(r["lat"]), "lon": float(r["lon"]), "categorie": categorie,
                   "etoiles": r.get("etoiles", ""), "type": r.get("type", "")}


def load(source):
    gens = {
        "lieux": [_from_lieux],
        "hebergements": [lambda: _from_csv("hebergements_tunisie.csv", "hebergement")],
        "restaurants": [lambda: _from_csv("restaurants_tunisie.csv", "restaurant")],
    }
    gens["tout"] = gens["lieux"] + gens["hebergements"] + gens["restaurants"]
    items = []
    for g in gens[source]:
        items.extend(g())
    return items


def parse_args(default_out):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["lieux", "hebergements", "restaurants", "tout"], default="lieux")
    ap.add_argument("--limit", type=int, default=50,
                    help="nombre max d'établissements traités dans ce lancement (contrôle du coût)")
    ap.add_argument("--ville", default="", help="filtrer sur une ville (ex. Djerba, Tozeur)")
    ap.add_argument("--etoiles-min", type=int, default=0, help="hébergements : étoiles minimum")
    ap.add_argument("--out", default=str(DATA / default_out))
    ap.add_argument("--oui", action="store_true", help="ne pas demander de confirmation")
    return ap.parse_args()


def select(args, calls_per_item):
    items = load(args.source)
    if args.ville:
        items = [i for i in items if args.ville.lower() in (i["ville"] or "").lower()
                 or args.ville.lower() in i["nom"].lower()]
    if args.etoiles_min:
        items = [i for i in items if i.get("categorie") != "hebergement"
                 or (str(i.get("etoiles", "")).split(".")[0].isdigit()
                     and int(str(i["etoiles"]).split(".")[0]) >= args.etoiles_min)]

    # Reprise : on saute les établissements déjà présents dans le fichier de sortie
    done = set()
    out = Path(args.out)
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["etablissement_id"])
            except (ValueError, KeyError):
                pass
    todo = [i for i in items if i["id"] not in done][: args.limit]

    print(f"{len(items)} établissements correspondants, {len(done)} déjà traités, "
          f"{len(todo)} à traiter maintenant (≈ {len(todo) * calls_per_item} appels API).")
    if todo and not args.oui:
        if input("Continuer ? [o/N] ").strip().lower() not in {"o", "oui", "y", "yes"}:
            raise SystemExit("Annulé.")
    return todo
