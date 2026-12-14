"""Interface web du chatbot, sans dépendance supplémentaire.

Lancement :  python serveur.py   puis ouvrir http://localhost:8000
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import Agent, ErreurAPI, message_erreur, moteur
import correction_lieux
import explication
import taxi
import transport
from rag import LIEUX

PORT = int(os.environ.get("PORT", 8000))
PAGE = Path(__file__).with_name("index.html")
APPELER, APPELER_FLUX, MODEL = moteur()  # API Gemini ou Gemma local, selon CHATBOT_MOTEUR
# Fichiers servis tels quels (liste blanche) : poids du modèle de langue des signes.
FICHIERS_STATIQUES = {"/signes_cnn.json": ("signes_cnn.json", "application/json"),
                       "/asl_modele.json": ("asl_modele.json", "application/json")}
TAILLE_MAX_REQUETE = 40 * 1024 * 1024  # 5 images de 7 Mo encodées en base64, plus le texte

# Une conversation par onglet de navigateur, gardée en mémoire (prototype).
sessions: dict[str, Agent] = {}
verrous: dict[str, threading.Lock] = {}


def _hotels_carte(outils: list[dict]) -> list[dict]:
    """Hôtels localisés trouvés pendant le tour (marqueurs « H » sur la carte)."""
    vus, hotels = set(), []
    for o in outils:
        if o["erreur"] or o["nom"] != "rechercher_hotels":
            continue
        for h in json.loads(o["resultat"])["hotels"]:
            if h.get("lat") is not None and h["nom"] not in vus:
                vus.add(h["nom"])
                hotels.append({"nom": h["nom"], "lat": h["lat"], "lon": h["lon"],
                               "prix_tnd_nuit": h.get("prix_tnd_nuit"), "gamme": h.get("gamme_prix")})
    return hotels[:12]


def donnees_carte(outils: list[dict]) -> dict | None:
    """Ce qu'il faut tracer sur la carte, d'après le dernier itinéraire ou trajet calculé pendant le tour.

    Renvoie {"type": "route", "points": [...], "hotels": [...]} pour un itinéraire en voiture,
    {"type": "transport", ...} pour un trajet en transport en commun, {"type": "lieux", ...}
    (marqueurs des lieux et hôtels trouvés) quand rien n'a été planifié, ou None.
    """
    carte = _carte_principale(outils)
    hotels = _hotels_carte(outils)
    if carte and carte["type"] == "route":
        carte["hotels"] = hotels
    if carte is None:
        lieux = []
        for o in outils:
            if not o["erreur"] and o["nom"] == "rechercher_lieux":
                lieux += [l for l in json.loads(o["resultat"]) if l["id"] not in {x["id"] for x in lieux}]
        if lieux or hotels:
            carte = {"type": "lieux", "hotels": hotels, "points": [
                {"id": l["id"], "nom": l["nom"], "ville": l["ville"], "lat": LIEUX[l["id"]]["lat"],
                 "lon": LIEUX[l["id"]]["lon"], "duree_visite_h": l["duree_visite_h"], "jour": None}
                for l in lieux[:12]]}
    return carte


def _carte_principale(outils: list[dict]) -> dict | None:
    reussis = [o for o in outils if not o["erreur"]]
    # Taxi : la dernière course estimée, recalculée avec le tracé et les paramètres du compteur.
    for o in reversed(reussis):
        if o["nom"] == "estimer_taxi":
            return {"type": "taxi", **taxi.estimer_taxi(**o["arguments"], avec_trace=True)}
    # Transport en commun : tous les segments du tour bout à bout (Bardo -> Sidi Bou Saïd -> La Marsa).
    segments, vus = [], set()
    for o in reussis:
        cle = json.dumps(o["arguments"], sort_keys=True)
        if o["nom"] == "trajet_transport_commun" and cle not in vus:
            vus.add(cle)
            # Recalcul avec le tracé : le modèle, lui, reçoit le trajet sans coordonnées.
            segments.append(transport.trajet_transport_commun(**o["arguments"], avec_trace=True))
    if segments:
        return {"type": "transport", "depart": segments[0]["depart"], "arrivee": segments[-1]["arrivee"],
                "duree_totale_min": sum(s["duree_totale_min"] for s in segments),
                "nb_correspondances": sum(s["nb_correspondances"] for s in segments) + len(segments) - 1,
                "etapes": [e for s in segments for e in s["etapes"]], "note": segments[-1].get("note"),
                "segments": len(segments)}
    # Plusieurs trajets en voiture à la suite : un seul parcours sur la carte.
    calculs = [o for o in reussis if o["nom"] == "calculer_trajet"]
    plans = [o for o in reussis if o["nom"] == "planifier_itineraire"]
    if len(calculs) > 1 and not plans:
        ids = []
        for o in calculs:
            for i in (o["arguments"]["depart_id"], o["arguments"]["arrivee_id"]):
                if not ids or ids[-1] != i:
                    ids.append(i)
        return {"type": "route", "points": [
            {"nom": LIEUX[i]["nom"], "ville": LIEUX[i]["ville"], "lat": LIEUX[i]["lat"], "lon": LIEUX[i]["lon"],
             "duree_visite_h": LIEUX[i]["duree_visite_h"], "jour": None} for i in ids]}
    for outil in reversed(reussis):
        if outil["nom"] == "planifier_itineraire":
            etapes = [(e["id"], jour["jour"])
                      for jour in json.loads(outil["resultat"])["jours"] for e in jour["etapes"]]
        elif outil["nom"] == "calculer_trajet":
            etapes = [(outil["arguments"]["depart_id"], None), (outil["arguments"]["arrivee_id"], None)]
        else:
            continue
        return {"type": "route", "points": [
            {"nom": LIEUX[i]["nom"], "ville": LIEUX[i]["ville"], "lat": LIEUX[i]["lat"],
             "lon": LIEUX[i]["lon"], "duree_visite_h": LIEUX[i]["duree_visite_h"], "jour": jour}
            for i, jour in etapes]}
    return None


def offres(outils: list[dict]) -> list[dict]:
    """Offres d'hôtels et liens de location obtenus pendant le tour, pour les fiches de réservation."""
    return [{"type": o["nom"], **json.loads(o["resultat"])} for o in outils
            if not o["erreur"] and o["nom"] in ("offres_hotels", "location_voiture")]


def traiter(session_id: str, message: str, fichiers: list[dict] | None = None, evenement=None,
            voix: bool = False) -> dict:
    """Un tour de conversation. `evenement(dict)` reçoit, en flux, les outils appelés et le texte.
    `voix` : la question a été dictée ; les noms de lieux mal transcrits par Whisper sont corrigés."""
    agent = sessions.setdefault(session_id, Agent(APPELER, APPELER_FLUX))
    corrections = []
    if voix:
        message, corrections = correction_lieux.corriger(message)
    outils = []

    def sur_outil(nom, arguments, resultat, erreur):
        outils.append({"nom": nom, "arguments": arguments, "resultat": resultat, "erreur": erreur})
        if evenement:
            evenement({"type": "outil", "nom": nom, "erreur": erreur})

    def sur_texte(delta):
        evenement({"type": "texte", "delta": delta} if delta is not None else {"type": "efface"})

    # Un seul tour à la fois par conversation : l'historique n'est pas fait pour être partagé.
    with verrous.setdefault(session_id, threading.Lock()):
        try:
            texte = agent.repondre(message, sur_outil, fichiers, sur_texte if evenement else None)
        except ErreurAPI as e:
            return {"texte": message_erreur(e), "outils": outils, "erreur": True, "carte": None, "offres": []}
        except ValueError as e:  # pièce jointe refusée
            return {"texte": str(e), "outils": [], "erreur": True, "carte": None, "offres": []}
    try:  # explicabilité et métriques : jamais bloquantes pour la réponse
        expl = explication.expliquer(message, texte, outils, agent.automatiques, agent.etat.intentions)
        expl["xai"]["corrections_voix"] = corrections
    except Exception as e:  # noqa: BLE001
        expl = {"erreur": f"explication indisponible ({e})"}
    return {"texte": texte, "outils": outils, "erreur": False, "carte": donnees_carte(outils), "offres": offres(outils),
            "etat": agent.etat.affichage(),  # ce que l'assistant a retenu du voyage (bandeau de la page)
            "explication": expl, "message": message, "corrections": corrections}


class Handler(BaseHTTPRequestHandler):
    def _envoyer(self, code: int, corps: bytes, type_contenu: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", type_contenu)
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def do_GET(self):
        if self.path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("{{MODEL}}", MODEL)
            self._envoyer(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/lieux":
            # Les 48 sites, pour les points de la carte interactive affichée dès l'ouverture.
            lieux = [{k: l[k] for k in ("id", "nom", "ville", "region", "lat", "lon", "categories")}
                     for l in LIEUX.values()]
            self._envoyer(200, json.dumps(lieux, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        elif self.path in FICHIERS_STATIQUES:
            nom, type_contenu = FICHIERS_STATIQUES[self.path]
            self._envoyer(200, PAGE.with_name(nom).read_bytes(), type_contenu)
        else:
            self._envoyer(404, b"Introuvable", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/chat/flux"):
            return self._envoyer(404, b"Introuvable", "text/plain; charset=utf-8")
        taille = int(self.headers.get("Content-Length", 0) or 0)
        if taille > TAILLE_MAX_REQUETE:
            return self._envoyer(413, b'{"erreur": "fichiers trop lourds"}', "application/json")
        try:
            corps = json.loads(self.rfile.read(taille))
            session_id, message = str(corps["session_id"]), str(corps.get("message", "")).strip()
            fichiers = corps.get("fichiers") or []
            voix = corps.get("voix") is True
            if not isinstance(fichiers, list) or not all(isinstance(f, dict) for f in fichiers):
                raise ValueError("fichiers invalides")
            if not message and not fichiers:
                raise ValueError("message vide")
        except (ValueError, KeyError, TypeError):
            return self._envoyer(400, b'{"erreur": "requete invalide"}', "application/json")
        if self.path == "/api/chat/flux":
            return self._flux(session_id, message, fichiers, voix)
        reponse = json.dumps(traiter(session_id, message, fichiers, voix=voix), ensure_ascii=False)
        self._envoyer(200, reponse.encode("utf-8"), "application/json; charset=utf-8")

    def _flux(self, session_id, message, fichiers, voix=False):
        """Réponse en NDJSON : une ligne JSON par événement, la dernière de type « fin »."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")  # HTTP/1.0 : la fin de la connexion marque la fin du flux
        self.end_headers()
        ouvert = True

        def evenement(donnees):
            nonlocal ouvert
            if not ouvert:
                return  # onglet fermé : on termine le tour sans rien envoyer, l'historique reste cohérent
            try:
                self.wfile.write((json.dumps(donnees, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                ouvert = False

        evenement({"type": "fin", **traiter(session_id, message, fichiers, evenement, voix)})

    def log_message(self, format, *args):  # journal plus discret
        if self.command == "POST":
            super().log_message(format, *args)


if __name__ == "__main__":
    print(f"Chatbot tourisme Tunisie ({MODEL}) : http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
