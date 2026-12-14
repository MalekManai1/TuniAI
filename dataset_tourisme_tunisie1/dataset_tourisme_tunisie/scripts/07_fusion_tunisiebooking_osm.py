"""
Fusion des hôtels TunisieBooking (dépôt de Hiba Zormati) avec les hébergements OpenStreetMap.
100 % gratuit, aucune API, seulement la bibliothèque standard + pandas.

Étapes :
  1. Nettoyage TunisieBooking : dédoublonnage (1 ligne par hôtel), prix imputés écartés,
     gamme de prix calculée sur les prix réels.
  2. Si data/hebergements_tunisie.csv existe (script 06) : rapprochement par nom + zone
     géographique, pour ajouter coordonnées, téléphone, site web, Facebook, Instagram.

Source TunisieBooking : https://github.com/hibazormati/tunisia-hotel-data-analysis
(pas de licence : demande l'accord de l'autrice et cite le dépôt). Prix d'avril 2025, indicatifs.

Usage :
    pip install pandas openpyxl
    python 07_fusion_tunisiebooking_osm.py --tb chemin/vers/scraping_db.hotels.csv
Sorties :
    data/hotels_tunisiebooking_propre.csv   (étape 1)
    data/hotels_fusionnes.csv / .xlsx       (étape 2)
    data/hotels_a_verifier.csv              (rapprochements incertains, à valider à la main)
"""
import argparse
import math
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Centre approximatif et rayon (km) de chaque destination TunisieBooking
ZONES = {
    "Djerba": (33.80, 10.90, 30), "Hammamet": (36.38, 10.58, 20), "Sousse": (35.85, 10.60, 18),
    "Tunis": (36.85, 10.25, 25), "Monastir": (35.74, 10.78, 18), "Mahdia": (35.50, 11.05, 15),
    "Tozeur": (33.93, 8.08, 30), "Tabarka": (36.95, 8.75, 15), "Korbous": (36.82, 10.57, 8),
    "Kelibia": (36.85, 11.10, 10),
}

MOTS_VIDES = {"hotel", "hôtel", "hotels", "resort", "spa", "and", "et", "le", "la", "les", "l",
              "the", "de", "des", "du", "d", "beach", "club", "residence", "résidence", "&"}

PRIX_IMPUTE = 444.5  # médiane utilisée par l'autrice pour remplacer les prix manquants


# les noms de villes ne distinguent pas deux hôtels d'une même ville : on les retire
MOTS_VILLES = {"djerba", "jerba", "hammamet", "yasmine", "sousse", "kantaoui", "tunis", "gammarth",
               "monastir", "skanes", "mahdia", "tozeur", "tabarka", "korbous", "kelibia", "midoun",
               "zarzis", "nabeul", "tunisie", "tunisia"}


def normalise(nom):
    nom = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode().lower()
    mots = re.findall(r"[a-z0-9]+", nom)
    gardes = [m for m in mots if m not in MOTS_VIDES and m not in MOTS_VILLES]
    return " ".join(gardes or [m for m in mots if m not in MOTS_VIDES])


def similarite(a, b):
    a, b = normalise(a), normalise(b)
    if not a or not b:
        return 0.0
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jac = len(ta & tb) / len(ta | tb)
    petit = ta if len(ta) <= len(tb) else tb
    # tous les mots du nom court se retrouvent dans le long (ex. "iberostar averroes")
    sous_ensemble = 0.85 if len(petit) >= 2 and petit <= (ta | tb) and petit <= (tb if petit is ta else ta) else 0.0
    return max(seq, jac, sous_ensemble)


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def nettoyer_tb(path):
    d = pd.read_csv(path)
    d = d.rename(columns={"Destination": "destination", "Nom Hôtel": "nom", "Prix": "prix_tnd",
                          "Rating": "note_tb", "Promotion": "promotion", "Date de Scraping": "date_collecte"})
    d["prix_impute"] = d["prix_tnd"] == PRIX_IMPUTE
    # par hôtel : on préfère une ligne au prix réel, puis la plus récente
    d = (d.sort_values(["prix_impute", "date_collecte"], ascending=[True, False])
          .drop_duplicates(subset=["destination", "nom"], keep="first"))
    d.loc[d["prix_impute"], "prix_tnd"] = None

    reels = d["prix_tnd"].dropna()
    q1, q2, q3 = reels.quantile([0.25, 0.5, 0.75])
    def gamme(p):
        if pd.isna(p):
            return "inconnue"
        return "economique" if p < q1 else "moyen" if p < q2 else "confort" if p < q3 else "haut_de_gamme"
    d["gamme_prix"] = d["prix_tnd"].map(gamme)
    d["date_collecte"] = d["date_collecte"].str[:10]
    d["source_tb"] = "TunisieBooking via github.com/hibazormati/tunisia-hotel-data-analysis"
    d = d.drop(columns=["_id", "prix_impute"]).sort_values(["destination", "nom"]).reset_index(drop=True)
    seuils = {"economique": f"< {q1:.0f}", "moyen": f"{q1:.0f}-{q2:.0f}",
              "confort": f"{q2:.0f}-{q3:.0f}", "haut_de_gamme": f">= {q3:.0f}"}
    return d, seuils


def fusionner(tb, osm):
    osm = osm[osm["type"].isin(["hotel", "resort", "guest_house", "apartment", "motel", "hostel"])].copy()
    lignes, a_verifier = [], []
    for _, h in tb.iterrows():
        lat0, lon0, rayon = ZONES.get(h["destination"], (None, None, None))
        cands = osm if lat0 is None else osm[[km(lat0, lon0, a, b) <= rayon for a, b in zip(osm.lat, osm.lon)]]
        meilleur, score = None, 0.0
        for _, o in cands.iterrows():
            s = max(similarite(h["nom"], o["nom"]), similarite(h["nom"], o.get("nom_fr") or ""))
            if s > score:
                meilleur, score = o, s
        ligne = h.to_dict()
        ligne["score_rapprochement"] = round(score, 2)
        if meilleur is not None and score >= 0.80:
            ligne["statut_rapprochement"] = "auto"
        elif meilleur is not None and score >= 0.55:
            ligne["statut_rapprochement"] = "a_verifier"
            a_verifier.append({"destination": h["destination"], "nom_tb": h["nom"],
                               "nom_osm": meilleur["nom"], "score": round(score, 2),
                               "osm_url": meilleur["osm_url"], "valider (o/n)": ""})
        else:
            ligne["statut_rapprochement"] = "non_trouve"
            meilleur = None
        if meilleur is not None:
            for col in ["osm_id", "lat", "lon", "ville", "adresse", "etoiles", "telephone", "email",
                        "site_web", "facebook", "instagram", "osm_url"]:
                ligne[col] = meilleur.get(col, "")
        lignes.append(ligne)

    fus = pd.DataFrame(lignes)
    # un hôtel OSM ne peut correspondre qu'à un seul hôtel TunisieBooking : on garde le meilleur score
    if "osm_id" in fus:
        osm_cols = ["osm_id", "lat", "lon", "ville", "adresse", "etoiles", "telephone", "email",
                    "site_web", "facebook", "instagram", "osm_url"]
        rang = fus[fus["osm_id"].notna()].groupby("osm_id")["score_rapprochement"].rank(ascending=False, method="first")
        perdants = rang[rang > 1].index
        fus.loc[perdants, osm_cols] = None
        fus.loc[perdants, "statut_rapprochement"] = "non_trouve"
    verif = pd.DataFrame(a_verifier)
    if len(verif):
        gardes = fus[fus["statut_rapprochement"] == "a_verifier"][["destination", "nom"]]
        verif = verif.merge(gardes, left_on=["destination", "nom_tb"], right_on=["destination", "nom"]).drop(columns="nom")
    return fus, verif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb", default=str(DATA / "scraping_db.hotels.csv"))
    ap.add_argument("--osm", default=str(DATA / "hebergements_tunisie.csv"))
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)

    tb, seuils = nettoyer_tb(args.tb)
    tb.to_csv(DATA / "hotels_tunisiebooking_propre.csv", index=False, encoding="utf-8-sig")
    print(f"Étape 1 : {len(tb)} hôtels uniques, {tb['prix_tnd'].isna().sum()} sans prix réel")
    print("Gammes de prix (TND/nuit, avril 2025) :", seuils)
    print(tb["gamme_prix"].value_counts().to_string())

    if not Path(args.osm).exists():
        print(f"\n{args.osm} absent : lance d'abord le script 06 pour l'étape 2.")
        return
    osm = pd.read_csv(args.osm, encoding="utf-8-sig", dtype=str).fillna("")
    osm["lat"], osm["lon"] = osm["lat"].astype(float), osm["lon"].astype(float)
    fus, verif = fusionner(tb, osm)
    fus.to_csv(DATA / "hotels_fusionnes.csv", index=False, encoding="utf-8-sig")
    verif.to_csv(DATA / "hotels_a_verifier.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(DATA / "hotels_fusionnes.xlsx") as xw:
        fus.to_excel(xw, sheet_name="Hotels", index=False)
        verif.to_excel(xw, sheet_name="A verifier", index=False)
    print("\nÉtape 2 :", fus["statut_rapprochement"].value_counts().to_dict())
    for col in ["telephone", "site_web", "facebook"]:
        print(f"  hôtels avec {col}: {(fus.get(col, pd.Series(dtype=str)).fillna('') != '').sum()}")


if __name__ == "__main__":
    main()
