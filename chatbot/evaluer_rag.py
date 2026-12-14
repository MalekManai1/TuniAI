"""Évaluation du RAG sur des questions annotées : métriques de retrieval et métriques de génération, à part.

  python evaluer_rag.py              métriques de retrieval (hors ligne, quelques secondes)
  python evaluer_rag.py --reel [URL] en plus, métriques de génération : les questions sont posées au
                                     serveur lancé (Gemma ou Gemini, défaut http://localhost:8000)

1. Retrieval (la recherche, sans modèle de langue)
   - sites touristiques : 25 requêtes annotées avec les sites pertinents (rechercher_lieux) ;
   - fiches pratiques de transport : 9 questions annotées avec l'article attendu ;
   - recherches exactes : tarifs de louage et horaires de train attendus.
   Mesures : Hit@1, Hit@3, Précision@3, Rappel@5, MRR, nDCG@5, et exactitude des recherches exactes.

2. Génération (la rédaction par le modèle), chaque question dans une nouvelle conversation :
   - exactitude : la réponse contient l'information attendue (prix, horaire, lieu) ;
   - fidélité : part des chiffres de la réponse justifiés par les résultats des outils ;
   - hallucinations : sites cités sans avoir été retrouvés ;
   - pertinence question / réponse, utilisation du contexte, longueur, temps de réponse.

Rapport : rapport_evaluation_rag.md
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path

RAPPORT = Path(__file__).with_name("rapport_evaluation_rag.md")

# ---------------------------------------------------------------- jeux annotés : retrieval
LIEUX_ANNOTES = [
    ("amphithéâtre romain colisée", {"TUN-026"}),
    ("désert dunes dromadaire", {"TUN-040", "TUN-041", "TUN-047"}),
    ("mosaïques romaines musée", {"TUN-002", "TUN-011", "TUN-022"}),
    ("village berbère perché", {"TUN-039", "TUN-021", "TUN-038"}),
    ("habitations troglodytes", {"TUN-036"}),
    ("plongée et corail", {"TUN-009"}),
    ("forêt montagne randonnée fraîcheur", {"TUN-010"}),
    ("oiseaux zone humide", {"TUN-006", "TUN-019"}),
    ("poterie artisanat", {"TUN-016", "TUN-035"}),
    ("cascade oasis de montagne", {"TUN-044", "TUN-045"}),
    ("canyon", {"TUN-046", "TUN-044"}),
    ("street art", {"TUN-034"}),
    ("sources chaudes thermes", {"TUN-020", "TUN-040"}),
    ("lac salé mirage", {"TUN-042"}),
    ("ruines puniques au bord de la mer", {"TUN-018", "TUN-003"}),
    ("grande mosquée ville sainte tapis", {"TUN-027"}),
    ("village blanc et bleu café vue mer", {"TUN-004"}),
    ("aqueduc romain", {"TUN-014"}),
    ("synagogue pèlerinage", {"TUN-033"}),
    ("train touristique dans les gorges", {"TUN-048"}),
    ("île calme pêche", {"TUN-031", "TUN-032"}),
    ("ribat", {"TUN-022", "TUN-024"}),
    ("marina golf vie nocturne", {"TUN-023"}),
    ("décors de cinéma star wars", {"TUN-047", "TUN-038", "TUN-036", "TUN-046"}),
    ("cité romaine théâtre panorama unesco", {"TUN-012"}),
]
FICHES_ANNOTEES = [
    ("comment fonctionne le louage", "louage"),
    ("comment prendre le bac pour Kerkennah", "Kerkennah"),
    ("traversée en ferry depuis Marseille", "ferry"),
    ("prendre le TGM vers La Marsa", "TGM"),
    ("métro léger et tramway de Tunis", "Métro"),
    ("sortir de l'aéroport de Tunis-Carthage", "aéroport"),
    ("taxi jaune et compteur", "taxis jaunes"),
    ("voyager en train en Tunisie", "train"),
    ("horaires des bus à la station Barcelone", "Barcelone"),
]
EXACTES_ANNOTEES = [
    ("tarif_louage", {"depart": "Tunis", "arrivee": "Sousse"}, lambda r: r["tarifs"][0]["prix_place_dt"] == 10.35),
    ("tarif_louage", {"depart": "Tunis", "arrivee": "Sidi Bouzid"}, lambda r: r["tarifs"][0]["prix_place_dt"] == 18.55),
    ("tarif_louage", {"depart": "Tunis", "arrivee": "Djerba"}, lambda r: r["arrivee"] == "Houmet Souk"),
    ("tarif_louage", {"depart": "سوسة", "arrivee": "تونس"}, lambda r: r["tarifs"][0]["prix_place_dt"] == 10.35),
    ("tarif_louage", {"depart": "Hammamet", "arrivee": "Bizerte"}, lambda r: not r["trouve"]),
    ("horaires_train", {"depart": "Tunis", "arrivee": "Sousse", "apres": "14:00"}, lambda r: r["trains"][0]["depart"] == "14:45"),
    ("horaires_train", {"depart": "Tunis", "arrivee": "Béja"}, lambda r: r["trains"][0]["depart"] == "06:25"),
    ("trajet_transport_commun", {"depart": "Bardo", "arrivee": "Sidi Bou Saïd"},
     lambda r: any(e.get("ligne") == "TGM" for e in r["etapes"])),
]

# ---------------------------------------------------------------- jeux annotés : génération
GENERATION_ANNOTEE = [
    ("Combien coûte le louage de Tunis à Sousse ?", r"10[.,]35"),
    ("le prix de louage de tunis a sidi bouzid", r"18[.,]55"),
    ("Quels sont les horaires du train de Tunis à Sousse après 14h ?", r"14\s?[:h]\s?45"),
    ("louage de Hammamet à Bizerte", r"(?i)aucun tarif|pas de tarif|non publi|pas disponible"),
    ("Parle-moi de l'amphithéâtre d'El Jem", r"(?i)el jem"),
    ("Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars", r"(?i)abus|trop cher|exag|arnaque"),
    ("Comment aller du Bardo à Sidi Bou Saïd en métro ?", r"(?i)TGM"),
    ("Combien font 300 euros en dinars tunisiens ?", r"(?i)\d+[.,]?\d*\s*(?:dinars?|TND|DT)"),
]


# ---------------------------------------------------------------- métriques
def metriques_classement(classements: list[list[str]], pertinents: list[set]) -> dict:
    def dcg(rangs):
        return sum(1 / math.log2(i + 2) for i in rangs)
    hit1 = hit3 = p3 = r5 = mrr = ndcg = 0.0
    for liste, bons in zip(classements, pertinents):
        hit1 += bool(set(liste[:1]) & bons)
        hit3 += bool(set(liste[:3]) & bons)
        p3 += len(set(liste[:3]) & bons) / 3
        r5 += len(set(liste[:5]) & bons) / len(bons)
        mrr += next((1 / (i + 1) for i, x in enumerate(liste) if x in bons), 0)
        ideal = dcg(range(min(len(bons), 5)))
        ndcg += dcg([i for i, x in enumerate(liste[:5]) if x in bons]) / ideal
    n = len(classements)
    return {"Hit@1": hit1 / n, "Hit@3": hit3 / n, "Précision@3": p3 / n, "Rappel@5": r5 / n, "MRR": mrr / n, "nDCG@5": ndcg / n}


def evaluer_retrieval() -> tuple[dict, list[str]]:
    import rag
    import donnees_transport
    import transport  # noqa: F401  (enregistre l'outil de trajet)
    lignes, res = [], {}
    # Sites touristiques : classement complet, sans seuil, pour mesurer le rang des bons sites.
    classements, details = [], []
    for requete, bons in LIEUX_ANNOTES:
        scores = rag.INDEX.scores(requete)
        liste = sorted(scores, key=lambda i: -scores[i])
        classements.append(liste)
        rang = next((i + 1 for i, x in enumerate(liste) if x in bons), None)
        details.append((requete, [rag.LIEUX[i]["nom"] for i in liste[:3]], rang))
    res["lieux"] = metriques_classement(classements, [b for _, b in LIEUX_ANNOTES])
    res["lieux_details"] = details
    # Fiches pratiques : un article attendu, plusieurs extraits possibles.
    classements, pertinents = [], []
    for question, attendu in FICHES_ANNOTEES:
        resultats = donnees_transport.rechercher_infos_transport(question, k=6)
        classements.append([str(i) for i, _ in enumerate(resultats)])
        pertinents.append({str(i) for i, r in enumerate(resultats) if attendu.lower() in r["titre"].lower()} or {"aucun"})
    res["fiches"] = metriques_classement(classements, pertinents)
    # Recherches exactes.
    exactes = []
    for nom, args, controle in EXACTES_ANNOTEES:
        contenu, erreur = rag.executer_outil(nom, args)
        try:
            ok = not erreur and controle(json.loads(contenu))
        except (KeyError, IndexError, TypeError):
            ok = False
        exactes.append((nom, args, ok))
    res["exactes"] = exactes
    return res, lignes


def evaluer_generation(base: str) -> list[dict]:
    from scenario_complet import Client
    client, resultats = Client(base), []
    for question, attendu in GENERATION_ANNOTEE:
        debut = time.time()
        try:
            _, fin = client.discuter("eval-" + uuid.uuid4().hex[:8], question)
        except (AssertionError, OSError) as e:
            resultats.append({"question": question, "erreur": repr(e)})
            continue
        g = (fin.get("explication") or {}).get("generation") or {}
        resultats.append({"question": question, "exacte": bool(re.search(attendu, fin["texte"])),
                          "duree": time.time() - debut, "texte": fin["texte"], **g})
        print(f"  {'OK ' if resultats[-1]['exacte'] else 'NON'} {time.time() - debut:5.0f} s  {question}")
    return resultats


# ---------------------------------------------------------------- rapport
def _pct(v):
    return "—" if v is None else f"{100 * v:.0f} %"


def ecrire_rapport(ret: dict, gen: list[dict] | None) -> str:
    l = ["# Évaluation du RAG", "", f"Date : {time.strftime('%Y-%m-%d %H:%M')}", "",
         "## 1. Métriques de retrieval", "",
         "| Corpus | Requêtes | Hit@1 | Hit@3 | Précision@3 | Rappel@5 | MRR | nDCG@5 |", "|---|---|---|---|---|---|---|---|"]
    for nom, cle, n in [("Sites touristiques (TF-IDF)", "lieux", len(LIEUX_ANNOTES)),
                        ("Fiches pratiques de transport", "fiches", len(FICHES_ANNOTEES))]:
        m = ret[cle]
        l.append(f"| {nom} | {n} | " + " | ".join(f"{m[k]:.2f}" for k in ("Hit@1", "Hit@3", "Précision@3", "Rappel@5", "MRR", "nDCG@5")) + " |")
    ok = sum(e[2] for e in ret["exactes"])
    l += ["", f"**Recherches exactes** (tarifs de louage, horaires de train, trajet en métro) : "
              f"**{ok} / {len(ret['exactes'])}** correctes.", ""]
    for nom, args, bon in ret["exactes"]:
        l.append(f"- {'✅' if bon else '❌'} {nom}({', '.join(map(str, args.values()))})")
    l += ["", "### Détail : sites touristiques", "", "| Requête | 3 premiers résultats | Rang du 1er bon site |", "|---|---|---|"]
    for requete, top, rang in ret["lieux_details"]:
        l.append(f"| {requete} | {', '.join(top)} | {rang if rang else '—'} |")
    l += ["", "## 2. Métriques de génération", ""]
    if gen is None:
        l.append("Non mesurées : lancer `python evaluer_rag.py --reel` avec le serveur démarré.")
    else:
        valides = [g for g in gen if "erreur" not in g]
        moy = lambda cle: (sum(g[cle] for g in valides if g.get(cle) is not None)  # noqa: E731
                           / max(1, sum(g.get(cle) is not None for g in valides)))
        l += ["| Mesure | Valeur |", "|---|---|",
              f"| Exactitude (information attendue présente) | {_pct(sum(g['exacte'] for g in valides) / max(1, len(valides)))} |",
              f"| Fidélité moyenne (chiffres justifiés par les outils) | {_pct(moy('fidelite'))} |",
              f"| Réponses avec un lieu hors contexte | {sum(bool(g.get('lieux_hors_contexte')) for g in valides)} / {len(valides)} |",
              f"| Utilisation du contexte | {_pct(moy('utilisation_contexte'))} |",
              f"| Pertinence question / réponse | {moy('pertinence_question'):.2f} |",
              f"| Longueur moyenne | {moy('longueur_mots'):.0f} mots |",
              f"| Temps de réponse moyen | {moy('duree'):.0f} s |", "",
              "| Question | Exacte | Fidélité | Hors contexte | Chiffres non justifiés |", "|---|---|---|---|---|"]
        for g in gen:
            if "erreur" in g:
                l.append(f"| {g['question']} | erreur | | | {g['erreur']} |")
            else:
                l.append(f"| {g['question']} | {'✅' if g['exacte'] else '❌'} | {_pct(g.get('fidelite'))} | "
                         f"{', '.join(g.get('lieux_hors_contexte', [])) or '—'} | {', '.join(g.get('chiffres_non_justifies', [])) or '—'} |")
    texte = "\n".join(l)
    RAPPORT.write_text(texte, encoding="utf-8")
    return texte


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reel", nargs="?", const="http://localhost:8000", help="serveur lancé, pour les métriques de génération")
    args = p.parse_args()
    print("1. Retrieval…")
    ret, _ = evaluer_retrieval()
    for cle in ("lieux", "fiches"):
        print(f"   {cle:7} " + "  ".join(f"{k} {v:.2f}" for k, v in ret[cle].items()))
    print(f"   recherches exactes {sum(e[2] for e in ret['exactes'])}/{len(ret['exactes'])}")
    gen = None
    if args.reel:
        print(f"2. Génération sur {args.reel} (chaque réponse peut prendre une minute)…")
        gen = evaluer_generation(args.reel)
    ecrire_rapport(ret, gen)
    print(f"Rapport : {RAPPORT}")


if __name__ == "__main__":
    main()
