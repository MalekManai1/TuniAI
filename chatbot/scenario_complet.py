"""Scénario de test de bout en bout : une conversation complète, de A à Z, qui passe par toutes les
fonctionnalités du chatbot à travers le vrai serveur HTTP (page, API, flux NDJSON, outils, cartes, fiches).

Deux modes :
  python scenario_complet.py            hors ligne : modèle simulé (réponses et appels d'outils
                                         scriptés), réseau coupé. Rapide et reproductible : vérifie
                                         l'application elle-même (détection, recherches automatiques,
                                         outils, consignes au modèle, cartes, fiches, erreurs, replis).
  python scenario_complet.py --reseau   idem, mais avec les services en ligne (OSRM, Nominatim,
                                         Xotelo, taux de change).
  python scenario_complet.py --reel [URL]
                                         le même scénario envoyé au serveur déjà lancé (Gemma ou
                                         Gemini, défaut http://localhost:8000). Les vérifications de
                                         l'application restent strictes ; celles du texte du modèle
                                         sont signalées sans faire échouer le scénario.

Un rapport est écrit dans rapport_scenario.md.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

RAPPORT = Path(__file__).with_name("rapport_scenario.md")


# --------------------------------------------------------------------------- étapes
@dataclass
class Etape:
    code: str
    titre: str
    message: str
    fichiers: list | None = None
    outils: list = field(default_factory=list)          # lancés par l'application : exigés dans tous les modes
    outils_modele: list = field(default_factory=list)   # appelés par le modèle : scriptés hors ligne
    sans_outils: list = field(default_factory=list)     # ne doivent pas être lancés
    carte: str | None = None                            # type de carte attendu (route, transport, taxi…)
    offres: list = field(default_factory=list)          # fiches de réservation attendues
    contexte: list = field(default_factory=list)        # consignes attendues dans le message envoyé au modèle
    verifier: Callable | None = None                    # contrôle précis des résultats (fin -> None, assert)
    reponse_simulee: str = "D'accord."
    texte_reel: list = field(default_factory=list)      # motifs attendus dans la réponse du vrai modèle
    direct: bool = False                                # réponse sans question de relance finale
    nouvelle_session: bool = False


def resultat(fin: dict, nom: str) -> dict | list:
    o = next(o for o in fin["outils"] if o["nom"] == nom)
    assert not o["erreur"], f"{nom} en échec : {o['resultat'][:200]}"
    return json.loads(o["resultat"])


def _sud(fin):
    plan = resultat(fin, "planifier_itineraire")
    assert len(plan["jours"]) <= 5, "plus de jours que demandé"
    assert "5" in fin["etat"].get("Durée", "") or any("5" in v for v in fin["etat"].values()), fin["etat"]


def _hotels(fin):
    h = resultat(fin, "rechercher_hotels")
    assert h["hotels"], "aucun hôtel à Djerba"
    assert any("2026-12-10" in v or "10" in v for v in fin["etat"].values()), fin["etat"]


def _metro(fin):
    assert fin["carte"]["etapes"], "trajet sans étapes"
    assert any(e.get("type") == "transport" for e in fin["carte"]["etapes"])


def _taxi_nuit(fin):
    c = fin["carte"]
    assert c["tarif_nuit"] and c["depart_aeroport"], "tarif de nuit ou départ aéroport non appliqué"
    assert c["verdict"]["niveau"] == "abus", c["verdict"]
    assert c["trace"] and c["compteurs"], "pas de tracé ni de compteur pour l'animation"


def _taxi_adresse(fin):
    c = fin["carte"]
    assert "Bourguiba" in c["arrivee"] and "Tunis" in c["arrivee"], c["arrivee"]
    assert 5 < c["distance_km"] < 15, c["distance_km"]


def _louage(fin):
    r = resultat(fin, "tarif_louage")
    assert r["trouve"] and r["arrivee"] == "Sidi Bouzid" and r["tarifs"][0]["prix_place_dt"] == 18.55, r


def _louage_absent(fin):
    r = resultat(fin, "tarif_louage")
    assert not r["trouve"] and "tarifs" not in r, r


def _train(fin):
    r = resultat(fin, "horaires_train")
    assert r["trains"] and all(t["depart"] >= "14:00" for t in r["trains"]), r


def _bac(fin):
    r = resultat(fin, "rechercher_infos_transport")
    assert r and "Kerkennah" in r[0]["titre"] and r[0]["url"].startswith("https://"), r


def _louage_en(fin):
    assert resultat(fin, "tarif_louage")["tarifs"][0]["prix_place_dt"] == 10.35


def _voiture(fin):
    v = next(o for o in fin["offres"] if o["type"] == "location_voiture")
    assert v.get("liens") or v.get("aeroport"), v


def _vide(fin):
    assert not fin["outils"], [o["nom"] for o in fin["outils"]]


ETAPES = [
    Etape("A", "Salutation", "Bonjour !", sans_outils=["rechercher_lieux", "rechercher_hotels"],
          verifier=_vide, reponse_simulee="Bonjour, où voulez-vous aller en Tunisie ?", texte_reel=[r"\w"]),
    Etape("B", "Itinéraire proposé d'office", "5 jours dans le Sud en automne, désert et villages berbères",
          outils=["rechercher_lieux", "planifier_itineraire"], carte="route", verifier=_sud,
          reponse_simulee="Alternative 1 : Désert et ksour\nAlternative 2 : Oasis de montagne",
          texte_reel=[r"(?i)jour", r"(?i)douz|tozeur|matmata|ksar|tataouine|chenini|djerba"]),
    Etape("C", "Choix d'une alternative", "Je prends l'alternative 1",
          contexte=["alternative 1"], texte_reel=[r"(?i)jour|alternative"]),
    Etape("D", "Hôtels et prix en direct", "Je veux réserver un hôtel à Djerba du 10 au 14 décembre 2026 pour 2 adultes",
          outils=["rechercher_hotels", "offres_hotels"], verifier=_hotels, contexte=["DÉJÀ connues"],
          texte_reel=[r"(?i)h[oô]tel"]),
    Etape("E", "Location de voiture", "Je veux aussi louer une voiture à Djerba du 10 au 14 décembre 2026",
          outils=["location_voiture"], offres=["location_voiture"], verifier=_voiture,
          texte_reel=[r"(?i)voiture|location"]),
    Etape("F", "Conversion de devises (lancée d'office)", "Combien font 300 euros en dinars tunisiens ?",
          outils=["convertir_devise"], contexte=["CONVERSION"], direct=True,
          texte_reel=[r"\d+[.,]?\d*\s*(?:dinars?|TND|DT)"]),
    Etape("G", "Transport en commun du Grand Tunis", "Comment aller du Bardo à Sidi Bou Saïd en métro ?",
          outils=["trajet_transport_commun"], carte="transport", verifier=_metro,
          contexte=["question de TRAJET"], texte_reel=[r"(?i)m[ée]tro|TGM"]),
    Etape("H", "Simulateur de taxi, nuit et prix abusif",
          "Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars",
          outils=["estimer_taxi"], carte="taxi", verifier=_taxi_nuit, contexte=["Question de TAXI", "Ne pose aucune question"],
          sans_outils=["rechercher_hotels", "rechercher_lieux"], direct=True,
          texte_reel=[r"\d+[.,]\d+\s*(?:DT|dinars?)", r"(?i)abus|trop cher|exag|arnaque|élevé|eleve"]),
    Etape("I", "Taxi vers une adresse mal orthographiée",
          "taxi jaune partant de l'aéroport de Carthage à l'avenue Habib Gourguiba à 12h00",
          outils=["estimer_taxi"], carte="taxi", verifier=_taxi_adresse, direct=True,
          texte_reel=[r"\d+[.,]\d+\s*(?:DT|dinars?)"]),
    Etape("J", "Tarif officiel du louage", "le prix de louage de tunis a sidi bouzid",
          outils=["tarif_louage"], sans_outils=["estimer_taxi"], verifier=_louage, contexte=["Question de LOUAGE"],
          direct=True, texte_reel=[r"18[.,]55"]),
    Etape("K", "Louage sans tarif publié (aucune estimation)", "louage de Hammamet à Bizerte",
          outils=["tarif_louage"], verifier=_louage_absent, contexte=["AUCUN prix"],
          texte_reel=[r"(?i)pas de tarif|aucun tarif|non publi|pas disponible|n'est pas disponible|ne dispose"]),
    Etape("L", "Horaires de train SNCFT", "Quels sont les horaires du train de Tunis à Sousse après 14h ?",
          outils=["horaires_train"], sans_outils=["trajet_transport_commun"], verifier=_train,
          contexte=["Question de TRAIN"], direct=True, texte_reel=[r"14[:h]\s?45"]),
    Etape("M", "Fiche pratique (bac de Kerkennah)", "Comment prendre le bac pour Kerkennah ?",
          outils=["rechercher_infos_transport"], verifier=_bac, contexte=["cite le lien"],
          texte_reel=[r"(?i)sfax|sidi youssef|bac"]),
    Etape("N", "Restaurants (outil appelé par le modèle)", "Des restaurants près du site de Carthage ?",
          outils_modele=[("rechercher_restaurants", {"pres_de_lieu_id": "TUN-003"})],
          texte_reel=[r"(?i)restaurant"]),
    Etape("O", "Question en anglais", "How much is a louage from Tunis to Sousse?",
          outils=["tarif_louage"], verifier=_louage_en, contexte=["doit être en anglais"],
          texte_reel=[r"10[.,]35", r"(?i)\b(?:the|is|price|seat)\b"]),
    Etape("P", "Pièce jointe (programme en texte)", "Que penses-tu de mon programme ?",
          fichiers=[{"nom": "programme.txt", "texte": "Jour 1 : Tunis et Carthage\nJour 2 : Kairouan"}],
          contexte=["Jour 2 : Kairouan"], texte_reel=[r"(?i)kairouan"]),
    Etape("Q", "Nouvelle conversation : mémoire vide", "Bonjour", nouvelle_session=True,
          verifier=lambda fin: _vide(fin) or None, texte_reel=[r"\w"]),
]


# --------------------------------------------------------------------------- accès au serveur
class Client:
    def __init__(self, base: str):
        u = urllib.parse.urlparse(base)
        self.hote, self.port = u.hostname, u.port or 80

    def requete(self, methode: str, chemin: str, corps: bytes | None = None, entetes: dict | None = None,
                delai: float = 900) -> tuple[int, bytes]:
        c = http.client.HTTPConnection(self.hote, self.port, timeout=delai)
        try:
            c.request(methode, chemin, body=corps, headers=entetes or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def discuter(self, session: str, message: str, fichiers=None) -> tuple[list[dict], dict]:
        corps = json.dumps({"session_id": session, "message": message, "fichiers": fichiers or []}).encode()
        statut, brut = self.requete("POST", "/api/chat/flux", corps, {"Content-Type": "application/json"})
        assert statut == 200, f"HTTP {statut}"
        evenements = [json.loads(l) for l in brut.decode("utf-8").splitlines() if l.strip()]
        assert evenements and evenements[-1]["type"] == "fin", "flux sans événement « fin »"
        return evenements[:-1], evenements[-1]


# --------------------------------------------------------------------------- modèle simulé
def _reponse(*parties):
    return {"candidates": [{"content": {"role": "model", "parts": list(parties)}, "finishReason": "STOP"}]}


class ModeleSimule:
    """Rejoue, pour chaque étape, les appels d'outils prévus puis une réponse ; garde les requêtes."""

    def __init__(self):
        self.file: list[dict] = []
        self.requetes: list[dict] = []

    def preparer(self, etape: Etape):
        self.file = [_reponse({"functionCall": {"name": n, "args": a}}) for n, a in etape.outils_modele]
        self.file.append(_reponse({"text": etape.reponse_simulee}))

    def flux(self, corps):
        self.requetes.append(json.loads(json.dumps(corps)))
        return iter([self.file.pop(0) if self.file else _reponse({"text": "D'accord."})])

    def dernier_message_voyageur(self) -> str:
        for req in reversed(self.requetes):
            for contenu in reversed(req["contents"]):
                textes = [p.get("text", "") for p in contenu["parts"] if "functionResponse" not in p]
                if contenu["role"] == "user" and any(textes):
                    return "\n".join(textes)
        return ""


def couper_reseau():
    def refuse(*a, **k):
        raise urllib.error.URLError("réseau coupé (scénario hors ligne)")
    urllib.request.urlopen = refuse


# --------------------------------------------------------------------------- déroulé
class Bilan:
    def __init__(self):
        self.lignes: list[tuple[str, str, str, str]] = []   # (code, titre, statut, détail)
        self.echecs = 0
        self.avertissements = 0

    def noter(self, code, titre, statut, detail=""):
        self.lignes.append((code, titre, statut, detail))
        self.echecs += statut == "ÉCHEC"
        self.avertissements += statut == "À REVOIR"
        print(f"{statut:9} {code}  {titre}" + (f"\n          {detail}" if detail else ""))


def verifier_accueil(client: Client, bilan: Bilan):
    statut, page = client.requete("GET", "/")
    texte = page.decode("utf-8", "replace")
    try:
        assert statut == 200 and "<html" in texte.lower() and "{{MODEL}}" not in texte, f"page : HTTP {statut}"
        for morceau in ("ficheLouage", "ficheTrain", "ficheTaxi", "afficherTaxi", "tarifs des louages", "ficheExplication"):
            assert morceau in texte, f"page sans {morceau}"
        statut, lieux = client.requete("GET", "/api/lieux")
        lieux = json.loads(lieux)
        assert statut == 200 and len(lieux) == 48 and all({"id", "lat", "lon"} <= set(l) for l in lieux)
        for f in ("/asl_modele.json", "/signes_cnn.json"):
            statut, corps = client.requete("GET", f)
            assert statut == 200 and json.loads(corps), f"{f} : HTTP {statut}"
        bilan.noter("0", "Page, 48 lieux de la carte, modèles de langue des signes", "OK")
    except AssertionError as e:
        bilan.noter("0", "Page, 48 lieux de la carte, modèles de langue des signes", "ÉCHEC", str(e))


def verifier_erreurs(client: Client, bilan: Bilan):
    titre = "Requêtes invalides (400, 404, 413, fichier refusé)"
    try:
        assert client.requete("POST", "/api/chat", b"{}", {"Content-Type": "application/json"})[0] == 400
        assert client.requete("POST", "/api/chat", json.dumps({"session_id": "x", "message": " "}).encode())[0] == 400
        assert client.requete("GET", "/inconnu")[0] == 404
        assert client.requete("GET", "/../serveur.py")[0] == 404, "fichier source servi"
        assert client.requete("POST", "/api/chat", b"{}", {"Content-Length": str(50 * 1024 * 1024)}, delai=10)[0] == 413
        _, fin = client.discuter("erreurs-" + uuid.uuid4().hex, "et ça ?",
                                 [{"nom": "a.exe", "type": "application/x-msdownload",
                                   "donnees": base64.b64encode(b"MZ").decode()}])
        assert fin["erreur"] and "non pris en charge" in fin["texte"], fin["texte"]
        bilan.noter("Z", titre, "OK")
    except (AssertionError, OSError) as e:
        bilan.noter("Z", titre, "ÉCHEC", str(e) or repr(e))


def derouler(client: Client, reel: bool, modele: ModeleSimule | None, bilan: Bilan, journal: list):
    session = "scenario-" + uuid.uuid4().hex[:8]
    for etape in ETAPES:
        if etape.nouvelle_session:
            session = "scenario-" + uuid.uuid4().hex[:8]
        if modele:
            modele.preparer(etape)
            if etape.nouvelle_session or etape.code == "A":
                _brancher(session, modele)
        debut = time.time()
        try:
            evenements, fin = client.discuter(session, etape.message, etape.fichiers)
        except (AssertionError, OSError) as e:
            bilan.noter(etape.code, etape.titre, "ÉCHEC", f"pas de réponse : {e!r}")
            continue
        duree = time.time() - debut
        noms = [o["nom"] for o in fin["outils"]]
        problemes, remarques = [], []
        if fin["erreur"]:
            problemes.append("réponse en erreur : " + fin["texte"][:200])
        for nom in etape.outils:
            if nom not in noms:
                problemes.append(f"outil {nom} non lancé")
        for nom, _ in etape.outils_modele:
            if nom not in noms:
                (remarques if reel else problemes).append(f"le modèle n'a pas appelé {nom}")
        for nom in etape.sans_outils:
            if nom in noms:
                problemes.append(f"outil {nom} lancé à tort")
        if etape.carte and (fin.get("carte") or {}).get("type") != etape.carte:
            problemes.append(f"carte {etape.carte} attendue, reçu {(fin.get('carte') or {}).get('type')}")
        for t in etape.offres:
            if t not in [o["type"] for o in fin.get("offres", [])]:
                problemes.append(f"fiche {t} absente")
        if not any(e["type"] == "outil" for e in evenements) and noms:
            problemes.append("outils absents du flux")
        if fin["texte"] and not any(e["type"] == "texte" for e in evenements):
            problemes.append("texte non diffusé en flux")
        if etape.verifier:
            try:
                etape.verifier(fin)
            except (AssertionError, StopIteration, KeyError, TypeError) as e:
                problemes.append(f"contrôle : {e!r}"[:300])
        if modele:
            envoye = modele.dernier_message_voyageur()
            for c in etape.contexte:
                if c.lower() not in envoye.lower():
                    problemes.append(f"consigne « {c} » absente du message envoyé au modèle")
        texte = fin["texte"]
        if re.search(r"\bTUN-\d{3}\b|\[Contexte ajouté|functionCall|estimer_taxi|tarif_louage", texte):
            problemes.append("détail interne visible dans la réponse")
        if reel:
            for motif in etape.texte_reel:
                if not re.search(motif, texte):
                    remarques.append(f"texte sans « {motif} »")
            if etape.direct and texte.rstrip().endswith("?"):
                remarques.append("se termine par une question de relance")
        statut = "ÉCHEC" if problemes else ("À REVOIR" if remarques else "OK")
        bilan.noter(etape.code, etape.titre, statut, " ; ".join(problemes + remarques))
        journal.append({"etape": etape, "duree": duree, "outils": noms, "carte": (fin.get("carte") or {}).get("type"),
                        "texte": texte, "statut": statut, "problemes": problemes + remarques})


def _brancher(session: str, modele: ModeleSimule):
    import serveur
    from agent import Agent
    serveur.sessions[session] = Agent(appeler=None, appeler_flux=modele.flux)


def ecrire_rapport(mode: str, bilan: Bilan, journal: list, duree: float):
    l = [f"# Rapport du scénario de test complet", "",
         f"- Date : {time.strftime('%Y-%m-%d %H:%M')}", f"- Mode : {mode}",
         f"- Durée : {duree:.0f} s",
         f"- Résultat : **{sum(s == 'OK' for *_, s, _ in bilan.lignes)} OK, {bilan.avertissements} à revoir, "
         f"{bilan.echecs} échec(s)** sur {len(bilan.lignes)} vérifications", "",
         "| Étape | Fonctionnalité | Statut | Détail |", "|---|---|---|---|"]
    for code, titre, statut, detail in bilan.lignes:
        l.append(f"| {code} | {titre} | {statut} | {detail.replace('|', '/') or '—'} |")
    l += ["", "## Détail des échanges", ""]
    for j in journal:
        e = j["etape"]
        l += [f"### {e.code}. {e.titre} — {j['statut']} ({j['duree']:.0f} s)", "",
              f"**Message :** {e.message}" + (f" (+ {len(e.fichiers)} pièce(s) jointe(s))" if e.fichiers else ""), "",
              f"**Outils :** {', '.join(j['outils']) or 'aucun'} · **Carte :** {j['carte'] or 'aucune'}", "",
              "**Réponse :**", "", "> " + (j["texte"] or "(vide)").replace("\n", "\n> "), ""]
    RAPPORT.write_text("\n".join(l), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reel", nargs="?", const="http://localhost:8000", help="serveur déjà lancé, avec le vrai modèle")
    p.add_argument("--reseau", action="store_true", help="hors ligne pour le modèle, mais services en ligne autorisés")
    args = p.parse_args()
    debut, bilan, journal = time.time(), Bilan(), []
    if args.reel:
        mode = f"réel ({args.reel})"
        client, modele = Client(args.reel), None
        print(f"Scénario sur {args.reel} : chaque réponse du modèle peut prendre plusieurs minutes.\n")
    else:
        mode = "hors ligne, modèle simulé" + (", services en ligne" if args.reseau else ", réseau coupé")
        if not args.reseau:
            couper_reseau()
        import serveur
        serveur.Handler.log_message = lambda *a: None  # journal du serveur silencieux pendant le scénario
        httpd = serveur.ThreadingHTTPServer(("127.0.0.1", 0), serveur.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        client, modele = Client(f"http://127.0.0.1:{httpd.server_address[1]}"), ModeleSimule()
        print(f"Scénario {mode}.\n")
    verifier_accueil(client, bilan)
    derouler(client, bool(args.reel), modele, bilan, journal)
    verifier_erreurs(client, bilan)
    ecrire_rapport(mode, bilan, journal, time.time() - debut)
    print(f"\n{len(bilan.lignes) - bilan.echecs - bilan.avertissements} OK, {bilan.avertissements} à revoir, "
          f"{bilan.echecs} échec(s). Rapport : {RAPPORT}")
    sys.exit(1 if bilan.echecs else 0)


if __name__ == "__main__":
    main()
