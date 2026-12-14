"""Extrait le réseau ferré du Grand Tunis (métro léger, TGM, RFR) depuis OpenStreetMap.

Lit data/osm/tunisia-latest.osm.pbf et écrit chatbot/transport_tunis.json :
les lignes avec leurs arrêts dans l'ordre, et les stations avec nom et coordonnées.
OpenStreetMap ne contient pas les horaires : seuls le tracé et l'ordre des arrêts sont repris.
Les bus et le train de banlieue sud y sont saisis de façon trop incomplète (arrêts manquants ou
dans le désordre) pour calculer des trajets : ils ne sont pas extraits.

    pip install osmium
    python extraire_transport.py
"""
import json
import sys
import unicodedata
from pathlib import Path

import osmium

from rag import DATA_DIR, haversine_km

PBF = DATA_DIR / "osm" / "tunisia-latest.osm.pbf"
SORTIE = Path(__file__).with_name("transport_tunis.json")

# Emprise du Grand Tunis : écarte les lignes grandes distances.
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 36.55, 37.0, 9.9, 10.5
ROLES_ARRET = {"stop", "stop_entry_only", "stop_exit_only", ""}
# Arrêts saisis dans OSM avec leur seul nom arabe.
NOMS_FR = {"حي الخضراء": "Cité El Khadra", "الحدائق": "Les Jardins"}


def nettoyer(nom: str) -> str:
    """Retire les caractères de contrôle invisibles (marques de direction) présents dans certains noms."""
    return "".join(c for c in nom if unicodedata.category(c) != "Cf").strip()


def mode_et_nom(tags: dict) -> tuple[str, str] | None:
    """(mode, nom affiché) pour une relation de ligne, ou None si elle n'est pas retenue."""
    route, ref, reseau = tags.get("route"), tags.get("ref", ""), tags.get("network", "")
    if route == "light_rail" and reseau == "TGM":
        return "tgm", "TGM"
    if route == "light_rail" and ref.isdigit():
        return "metro", f"Métro {ref}"
    if route == "train" and reseau == "RFR" and ref:
        return "rfr", f"RFR {ref}"
    return None


class Lignes(osmium.SimpleHandler):
    def __init__(self) -> None:
        super().__init__()
        self.relations: list[dict] = []

    def relation(self, r) -> None:
        tags = dict(r.tags)
        if tags.get("type") != "route" or not (ligne := mode_et_nom(tags)):
            return
        arrets = [m.ref for m in r.members if m.type == "n" and m.role in ROLES_ARRET]
        if len(arrets) >= 2:
            self.relations.append({"mode": ligne[0], "nom": ligne[1], "arrets": arrets})


class Noeuds(osmium.SimpleHandler):
    def __init__(self, ids: set[int]) -> None:
        super().__init__()
        self.ids, self.noeuds = ids, {}

    def node(self, n) -> None:
        if n.id in self.ids:
            tags = dict(n.tags)
            self.noeuds[n.id] = {
                "nom": nettoyer(tags.get("name:fr") or tags.get("name:en")
                                or NOMS_FR.get(tags.get("name", ""), tags.get("name", ""))),
                "nom_ar": nettoyer(tags.get("name:ar") or tags.get("name") or ""),
                "lat": round(n.location.lat, 6), "lon": round(n.location.lon, 6),
            }


def main() -> None:
    lignes = Lignes()
    lignes.apply_file(str(PBF))
    noeuds = Noeuds({a for r in lignes.relations for a in r["arrets"]})
    noeuds.apply_file(str(PBF))

    # Un sens par ligne suffit : on garde la relation qui a le plus d'arrêts nommés et situés à Tunis.
    meilleures: dict[str, dict] = {}
    for r in lignes.relations:
        arrets = [a for a in r["arrets"] if a in noeuds.noeuds and noeuds.noeuds[a]["nom"]
                  and LAT_MIN < noeuds.noeuds[a]["lat"] < LAT_MAX and LON_MIN < noeuds.noeuds[a]["lon"] < LON_MAX]
        arrets = list(dict.fromkeys(arrets))
        if len(arrets) >= 2 and len(arrets) > len(meilleures.get(r["nom"], {}).get("arrets", [])):
            meilleures[r["nom"]] = {"mode": r["mode"], "nom": r["nom"], "arrets": arrets}

    stations, sortie_lignes = {}, []
    for ligne in sorted(meilleures.values(), key=lambda l: l["nom"]):
        ids = [str(a) for a in ligne["arrets"]]
        for a in ligne["arrets"]:
            stations[str(a)] = noeuds.noeuds[a]
        longueur = sum(haversine_km(stations[a]["lat"], stations[a]["lon"], stations[b]["lat"], stations[b]["lon"])
                       for a, b in zip(ids, ids[1:]))
        sortie_lignes.append({**ligne, "arrets": ids})
        print(f"{ligne['nom']:20} {len(ids):3} arrêts  {longueur:5.1f} km  "
              f"{stations[ids[0]]['nom']}  ->  {stations[ids[-1]]['nom']}")

    SORTIE.write_text(json.dumps({
        "source": "© contributeurs OpenStreetMap (ODbL), extrait Geofabrik",
        "lignes": sortie_lignes, "stations": stations,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(sortie_lignes)} lignes, {len(stations)} arrêts -> {SORTIE.name}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
