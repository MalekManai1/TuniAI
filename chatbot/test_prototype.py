"""Tests hors ligne : outils RAG et boucle d'agent avec un faux modèle (aucun appel API).

Lancement :  python test_prototype.py
"""
import json
from pathlib import Path
import sys

import rag
from agent import Agent, ErreurAPI, message_erreur


def test_recherche_lieux():
    noms = [r["nom"] for r in rag.rechercher_lieux("désert dunes sahara")]
    assert any("Douz" in n or "Ksar Ghilane" in n for n in noms), noms
    # Tolérance aux accents et aux fautes
    assert rag.rechercher_lieux("amphitheatre romain el jem")[0]["nom"].startswith("Amphithéâtre")
    # Filtres
    sud = rag.rechercher_lieux("oasis", region="Sud-Ouest", k=20)
    assert sud and all(r["region"] == "Sud-Ouest" for r in sud)
    pas_cher = rag.rechercher_lieux("plage", budget_max="faible", k=48)
    assert all(r["budget"] in ("gratuit", "faible") for r in pas_cher)
    assert rag.rechercher_lieux("zzzzqqqq xxxx") == []


def test_trajet_symetrique():
    aller = rag.calculer_trajet("TUN-001", "TUN-012")
    retour = rag.calculer_trajet("TUN-012", "TUN-001")
    assert aller["distance_km"] == retour["distance_km"] == 123.0


def test_itineraire():
    ids = ["TUN-043", "TUN-001", "TUN-044", "TUN-003", "TUN-045", "TUN-004"]
    plan = rag.planifier_itineraire(ids, nb_jours=3, depart_id="TUN-001")
    etapes = [e["id"] for j in plan["jours"] for e in j["etapes"]]
    assert etapes[0] == "TUN-001" and sorted(etapes) == sorted(ids)
    # Les lieux de Tunis sont regroupés avant de descendre vers Tozeur
    assert set(etapes[:3]) == {"TUN-001", "TUN-003", "TUN-004"}, etapes
    # Une journée ne dépasse la limite que si elle ne contient qu'une étape
    assert all(j["total_h"] <= 8 or len(j["etapes"]) == 1 for j in plan["jours"])
    trop_court = rag.planifier_itineraire(ids, nb_jours=1)
    assert "avertissement" in trop_court


def test_hotels_et_restaurants():
    djerba = rag.rechercher_hotels(destination="djerba", prix_max_tnd=350)["hotels"]
    assert djerba and all(h["prix_tnd_nuit"] <= 350 for h in djerba)
    pres = rag.rechercher_hotels(pres_de_lieu_id="TUN-032", rayon_km=20)["hotels"]
    assert pres and all(h["distance_km"] <= 20 for h in pres)
    # Zone non couverte par TunisieBooking : complément OSM sans prix
    kef = rag.rechercher_hotels(pres_de_lieu_id="TUN-013")["hotels"]
    assert all(h["source"].startswith("OpenStreetMap") for h in kef)
    restos = rag.rechercher_restaurants("TUN-001", rayon_km=2)["restaurants"]
    assert restos and restos == sorted(restos, key=lambda r: r["distance_km"])
    json.dumps(pres + kef + restos, allow_nan=False)  # pas de NaN dans ce que lit le modèle


def test_erreurs_renvoyees_au_modele():
    contenu, erreur = rag.executer_outil("calculer_trajet", {"depart_id": "TUN-999", "arrivee_id": "TUN-001"})
    assert erreur and "TUN-999" in contenu
    assert rag.executer_outil("rechercher_hotels", {})[1]
    assert rag.executer_outil("rechercher_lieux", {"mauvais_argument": 1})[1]


def _faux_modele(reponses, requetes):
    """Rejoue des réponses préparées et enregistre les requêtes reçues."""
    reponses = list(reponses)

    def appeler(corps):
        requetes.append(json.loads(json.dumps(corps)))
        return reponses.pop(0)
    return appeler


def _reponse(*parties, raison="STOP"):
    return {"candidates": [{"content": {"role": "model", "parts": list(parties)}, "finishReason": raison}]}


def test_boucle_agent():
    requetes, appels = [], []
    agent = Agent(_faux_modele([
        _reponse(
            {"text": "réflexion interne", "thought": True},
            {"functionCall": {"name": "rechercher_lieux", "id": "c1", "args": {"requete": "plage", "k": 3.0}},
             "thoughtSignature": "abc"},
            {"functionCall": {"name": "calculer_trajet", "args": {"depart_id": "TUN-404", "arrivee_id": "TUN-001"}}}),
        _reponse({"text": "caché", "thought": True}, {"text": "Voici Carthage."}),
    ], requetes))
    reponse = agent.repondre("Parle-moi de Carthage", lambda *a: appels.append(a))
    assert reponse == "Voici Carthage."  # la réflexion du modèle n'est pas affichée
    # Recherches automatiques (destination « Carthage » reconnue), puis les deux outils du modèle.
    assert [a[0] for a in appels][-2:] == ["rechercher_lieux", "calculer_trajet"]
    assert appels[0][0] == "rechercher_lieux" and "Carthage" in appels[0][1]["requete"]

    seconde = requetes[1]["contents"]
    # Le tour du modèle repart tel quel, signature de réflexion comprise
    assert seconde[1]["parts"][1]["thoughtSignature"] == "abc"
    # Les deux résultats repartent dans un seul message, l'erreur étant signalée au modèle
    retours = [p["functionResponse"] for p in seconde[2]["parts"]]
    assert retours[0]["id"] == "c1" and len(retours[0]["response"]["result"]) == 3
    assert "id" not in retours[1] and "TUN-404" in retours[1]["response"]["error"]
    assert len(agent.contenus) == 4

    # Format attendu par l'API Gemini
    declaration = requetes[0]["tools"][0]["functionDeclarations"][0]
    assert declaration["parameters"]["type"] == "OBJECT"
    assert declaration["parameters"]["properties"]["requete"]["type"] == "STRING"
    assert "systemInstruction" in requetes[0]

    # Une erreur d'API ne laisse pas de tour à moitié écrit dans l'historique
    def en_panne(corps):
        raise ErreurAPI(429, "quota")
    agent.appeler = en_panne
    try:
        agent.repondre("Et ensuite ?")
    except ErreurAPI as e:
        assert "Quota" in message_erreur(e)
    assert len(agent.contenus) == 4

    # Réponse bloquée ou vide : message clair, historique toujours alterné
    agent.appeler = lambda corps: {"candidates": [{"finishReason": "SAFETY"}]}
    assert "SAFETY" in agent.repondre("Autre question")
    assert [c["role"] for c in agent.contenus[-2:]] == ["user", "model"]


def test_pieces_jointes():
    import base64
    from serveur import traiter, sessions
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 50).decode()
    requetes = []
    agent = Agent(_faux_modele([_reponse({"text": "C'est Sidi Bou Saïd."})], requetes))
    texte = agent.repondre("", fichiers=[{"nom": "photo.png", "type": "image/png", "donnees": png},
                                         {"nom": "programme.txt", "texte": "Jour 1 : Tunis"}])
    assert texte == "C'est Sidi Bou Saïd."
    parties = requetes[0]["contents"][0]["parts"]
    assert parties[1] == {"inlineData": {"mimeType": "image/png", "data": png}}
    assert "Jour 1 : Tunis" in parties[2]["text"] and parties[-1]["text"]  # question par défaut
    # Fichiers refusés : message d'erreur lisible, historique intact.
    sessions["test"] = agent
    for fichier, attendu in [({"nom": "a.exe", "type": "application/x-msdownload", "donnees": png}, "non pris en charge"),
                             ({"nom": "b.png", "type": "image/png", "donnees": "pas du base64 !"}, "illisible")]:
        r = traiter("test", "et ça ?", [fichier])
        assert r["erreur"] and attendu in r["texte"], r
    assert len(agent.contenus) == 2


def test_flux():
    from agent import assembler_parties
    # Texte coupé en morceaux (même au milieu d'un mot), réflexion, puis appel d'outil.
    morceaux = [_reponse({"text": "je pense", "thought": True}), _reponse({"text": "Je cher"}),
                _reponse({"text": "che…"}), _reponse({"functionCall": {"name": "rechercher_lieux", "args": {"requete": "plage"}}},
                                                     raison="STOP")]
    recus = []
    parties, raison = assembler_parties(morceaux, recus.append)
    assert [p.get("text") for p in parties[:2]] == ["je pense", "Je cherche…"] and "functionCall" in parties[2]
    assert recus == ["Je cher", "che…"] and raison == "STOP"

    # Agent en flux : texte d'introduction effacé avant les outils, puis réponse finale diffusée.
    tours = [[_reponse({"text": "Je regarde. "}),
              _reponse({"functionCall": {"name": "rechercher_lieux", "args": {"requete": "plage", "k": 2}}})],
             [_reponse({"text": "Voici "}), _reponse({"text": "deux plages."})]]
    agent = Agent(appeler=None, appeler_flux=lambda corps: iter(tours.pop(0)))
    evenements = []
    texte = agent.repondre("des plages ?", sur_texte=evenements.append)
    assert texte == "Voici deux plages."
    assert evenements == ["Je regarde. ", None, "Voici ", "deux plages."]

    # Route du serveur : événements dans l'ordre, « fin » identique à traiter().
    from serveur import traiter, sessions
    tours[:] = [[_reponse({"functionCall": {"name": "rechercher_lieux", "args": {"requete": "désert"}}})],
                [_reponse({"text": "Douz."})]]
    sessions["flux"] = agent
    vus = []
    fin = traiter("flux", "et le désert ?", None, vus.append)
    assert [v["type"] for v in vus] == ["outil", "texte"] and fin["texte"] == "Douz." and not fin["erreur"]
    assert isinstance(fin["etat"], dict)  # mémoire du voyage envoyée à la page (bandeau « Votre voyage »)

    # Les identifiants internes ne sortent jamais dans la réponse.
    tours[:] = [[_reponse({"text": "Tabarka (TUN-009) puis Aïn Draham (TUN-010)."})]]
    assert agent.repondre("et le nord ?", sur_texte=lambda d: None) == "Tabarka puis Aïn Draham."


def test_gemma_local_format():
    """Lecture de la sortie de Gemma 4 et conversion des requêtes (sans charger le modèle)."""
    import gemma_local as gl
    g = gl.GUILLEMET
    sortie = (f"<|channel>thought\nje réfléchis<channel|>Je cherche."
              f"<|tool_call>call:rechercher_lieux{{k:3,requete:{g}plage, sable{g}}}<tool_call|>"
              f"<|tool_call>call:planifier_itineraire{{lieu_ids:[{g}TUN-001{g},{g}TUN-002{g}],nb_jours:2,"
              f"options:{{rapide:true,max:1.5}}}}<tool_call|><turn|>")
    parties = gl.analyser_sortie(sortie)
    assert parties[0] == {"text": "Je cherche."}
    assert parties[1]["functionCall"] == {"name": "rechercher_lieux", "args": {"k": 3, "requete": "plage, sable"}}
    assert parties[2]["functionCall"]["args"] == {"lieu_ids": ["TUN-001", "TUN-002"], "nb_jours": 2,
                                                  "options": {"rapide": True, "max": 1.5}}
    assert gl.analyser_sortie("Bonjour !<turn|>") == [{"text": "Bonjour !"}]
    assert gl._visible("Voici <|tool_c") == "Voici" and gl._visible("Voici <") == "Voici"

    corps = {"systemInstruction": {"parts": [{"text": "Tu es un guide."}]},
             "tools": [{"functionDeclarations": [{"name": "rechercher_lieux", "description": "d",
                                                  "parameters": {"type": "OBJECT", "properties": {"requete": {"type": "STRING"}}}}]}],
             "contents": [{"role": "user", "parts": [{"text": "plage ?"}]},
                          {"role": "model", "parts": [{"text": "pensée", "thought": True},
                                                      {"functionCall": {"name": "rechercher_lieux", "args": {"requete": "plage"}}}]},
                          {"role": "user", "parts": [{"functionResponse": {"name": "rechercher_lieux", "response": {"result": [1]}}}]},
                          {"role": "model", "parts": [{"text": "Voici."}]}]}
    messages, outils = gl.convertir(corps)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == "" and messages[2]["tool_calls"][0]["function"]["arguments"] == {"requete": "plage"}
    assert messages[3]["tool_call_id"] == messages[2]["tool_calls"][0]["id"]
    assert outils[0]["function"]["parameters"]["properties"]["requete"]["type"] == "string"


def test_memoire_extraction():
    """Extraction par règles : français, anglais, suivis courts, ville de départ."""
    import datetime as dt
    import memoire
    e = memoire.EtatVoyage()
    e.mettre_a_jour("I want a 5-day trip in Northwest Tunisia, November 20–25, hiking, luxury accommodation.")
    assert (e.region, e.duree_jours, e.gamme, e.interets) == ("Nord-Ouest", 5, "haut_de_gamme", ["randonnee"])
    assert (e.date_debut.month, e.date_debut.day, e.date_fin.day) == (11, 20, 25) and e.date_debut >= dt.date.today() - dt.timedelta(days=366)
    assert e.mettre_a_jour("Moderate budget.") == {"budget", "gamme"}  # rien d'autre ne bouge
    assert e.region == "Nord-Ouest" and e.duree_jours == 5 and e.budget == e.gamme == "moyen"

    f = memoire.EtatVoyage()
    f.mettre_a_jour("Du 10 au 13 décembre 2026 à Djerba pour 2 adultes et 1 enfant, petit budget, plage")
    assert (f.destination, f.region, str(f.date_debut), str(f.date_fin)) == ("Djerba", "Sud-Est", "2026-12-10", "2026-12-13")
    assert (f.adultes, f.enfants, f.budget, f.interets) == (2, 1, "economique", ["plage"])
    f.mettre_a_jour("on part depuis Tunis, maison d'hôtes, 150 euros par nuit")
    assert f.destination == "Djerba"  # « depuis Tunis » = départ
    assert (f.type_hebergement, f.budget_montant, f.devise, f.budget_par_nuit) == ("maison d'hôtes", 150, "EUR", True)
    f.mettre_a_jour("en couple finalement, une semaine")
    assert f.adultes == 2 and f.duree_jours == 7

    texte = ("Voici deux idées.\n\n**Alternative 1 : Ichkeul et Mateur** — lac et oiseaux du parc de l'Ichkeul, "
             "puis Bizerte.\n\n### Alternative 2 : Kroumirie\nForêts d'Aïn Draham, puis Tabarka.")
    f.lire_alternatives(texte)
    assert [a["numero"] for a in f.alternatives] == [1, 2]
    assert "TUN-006" in f.alternatives[0]["lieux"] and "TUN-010" in f.alternatives[1]["lieux"]
    assert f.mettre_a_jour("la deuxième") == {"choix"} and f.choix["numero"] == 2


def test_scenario_agent_proactif():
    """Le scénario de référence : chercher tout de suite, ne pas redemander, comprendre « Alternative 1 »."""
    import datetime as dt
    dans_deux_mois = dt.date.today().replace(day=1) + dt.timedelta(days=62)
    debut = dans_deux_mois.replace(day=10)  # toujours dans le futur, sans changement de mois
    fin = debut.replace(day=15)
    mois = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September",
            "October", "November", "December"][debut.month]
    faux_offres = lambda **a: {"destination": "Tabarka", "date_arrivee": a["date_arrivee"],  # noqa: E731
                               "date_depart": a["date_depart"], "nuits": 5, "adultes": a.get("adultes", 2),
                               "offres": [], "note": "test"}
    vraie = rag._FONCTIONS["offres_hotels"]
    rag._FONCTIONS["offres_hotels"] = faux_offres  # pas de réseau dans les tests
    requetes, appels = [], []
    try:
        agent = Agent(_faux_modele([
            _reponse({"text": "Alternative 1 : Ichkeul et Mateur — lac de l'Ichkeul, Bizerte.\n"
                              "Alternative 2 : Kroumirie — forêts d'Aïn Draham, Tabarka."}),
            _reponse({"text": "Hôtels au budget moyen mis à jour."}),
            _reponse({"text": "Programme Ichkeul et Mateur."}),
        ], requetes))
        noter = lambda n, a, r, e: appels.append((n, a, e))  # noqa: E731

        agent.repondre(f"I want a 5-day trip in Northwest Tunisia, {mois} {debut.day}–{fin.day}, hiking, "
                       "luxury accommodation.", noter)
        noms = [n for n, _, _ in appels]
        assert "rechercher_lieux" in noms and "rechercher_hotels" in noms  # recherches sans attendre le modèle
        message = requetes[0]["contents"][0]["parts"][-1]["text"]
        assert "exécutées automatiquement" in message and "Aïn Draham" in message  # vrais résultats fournis
        memoire_vue = requetes[0]["systemInstruction"]["parts"][0]["text"]
        assert "Nord-Ouest" in memoire_vue and "randonnée" in memoire_vue and "Ne redemande" in memoire_vue
        assert [a["numero"] for a in agent.etat.alternatives] == [1, 2]

        appels.clear()
        agent.repondre("Moderate budget.", noter)
        assert [n for n, _, _ in appels] == ["rechercher_hotels"]  # seule la recherche d'hôtels est refaite
        assert appels[0][1]["gamme_prix"] == "moyen"
        memoire_vue = requetes[1]["systemInstruction"]["parts"][0]["text"]
        assert "Nord-Ouest" in memoire_vue and f"du {debut}" in memoire_vue  # dates et région gardées

        appels.clear()
        agent.repondre("Alternative 1.", noter)
        noms = [n for n, _, _ in appels]
        assert "planifier_itineraire" in noms and "rechercher_hotels" in noms
        plan = next(a for n, a, _ in appels if n == "planifier_itineraire")
        assert "TUN-006" in plan["lieu_ids"]  # Ichkeul, d'après l'alternative proposée au tour 1
        assert "Ichkeul et Mateur" in requetes[2]["contents"][-1]["parts"][-1]["text"]
    finally:
        rag._FONCTIONS["offres_hotels"] = vraie


def test_reservation_et_affichage():
    """Réserver sans redemander les dates ; réponse sans éléments techniques ; carte des lieux et hôtels."""
    import datetime as dt
    from agent import nettoyer_reponse
    from serveur import donnees_carte
    # Nettoyage
    assert nettoyer_reponse(r"Tunis $\rightarrow$ Carthage \to Sidi Bou Saïd") == "Tunis → Carthage → Sidi Bou Saïd"
    propre = nettoyer_reponse("[Contexte ajouté par l'application]\nJ'ai lancé `offres_hotels({\"a\": 1})` à "
                              "Tabarka (TUN-009), gamme_prix haut_de_gamme. Lien https://x.com/a_b")
    assert propre == ("J'ai lancé les prix d'hôtels en direct à Tabarka, gamme prix haut de gamme. "
                      "Lien https://x.com/a_b")
    assert nettoyer_reponse("Visite de **Guellala** (id: TUN-031) puis Houmt Souk (id:).") == \
        "Visite de **Guellala** puis Houmt Souk."

    # Dates données une fois (format numérique), puis demande de réservation : offres relancées, dates rappelées.
    debut = (dt.date.today().replace(day=1) + dt.timedelta(days=62)).replace(day=1)
    vraie = rag._FONCTIONS["offres_hotels"]
    vues = []
    rag._FONCTIONS["offres_hotels"] = lambda **a: vues.append(a) or {
        "destination": "Djerba", "date_arrivee": a["date_arrivee"], "date_depart": a["date_depart"], "nuits": 3,
        "offres": [], "note": "test"}
    try:
        requetes, appels = [], []
        agent = Agent(_faux_modele([_reponse({"text": "Voici Djerba."}), _reponse({"text": "Voici les offres."})], requetes))
        agent.repondre(f"Djerba du {debut.day + 9}/{debut.month} au {debut.day + 12}/{debut.month} avec ma femme")
        agent.repondre("fais-moi une réservation d'hôtel", lambda n, a, r, e: appels.append(n))
        assert "offres_hotels" in appels and len(vues) == 1  # résultat repris du cache, pas de nouvel appel réseau
        contexte = requetes[1]["contents"][-1]["parts"][-1]["text"]
        assert "DÉJÀ connues" in contexte and str(debut.replace(day=10)) in contexte
    finally:
        rag._FONCTIONS["offres_hotels"] = vraie

    # Carte : sans itinéraire, les lieux et hôtels trouvés sont placés.
    lieux, _ = rag.executer_outil("rechercher_lieux", {"requete": "plage", "region": "Sud-Est", "k": 3})
    premier = json.loads(lieux)[0]["id"]  # recherche autour d'un site : hôtels localisés uniquement
    hotels, _ = rag.executer_outil("rechercher_hotels", {"pres_de_lieu_id": premier, "rayon_km": 40, "k": 3})
    carte = donnees_carte([{"nom": "rechercher_lieux", "arguments": {}, "resultat": lieux, "erreur": False},
                           {"nom": "rechercher_hotels", "arguments": {}, "resultat": hotels, "erreur": False}])
    assert carte["type"] == "lieux" and len(carte["points"]) == 3 and carte["hotels"]
    assert all({"lat", "lon"} <= set(h) for h in carte["hotels"])


def test_trajets_et_relance():
    """Trajets calculés d'office segment par segment ; une annonce sans action relance le modèle."""
    from agent import annonce_sans_action
    from serveur import donnees_carte
    assert annonce_sans_action("Veuillez patienter un instant pendant que j'exécute les recherches de transport.")
    assert annonce_sans_action("Dès que j'aurai les résultats des calculs de trajet, je vous présenterai les étapes.")
    assert not annonce_sans_action("Prenez le métro 4 jusqu'à Tunis Marine, puis le TGM (55 min).")

    requetes, appels = [], []
    agent = Agent(_faux_modele([
        _reponse({"text": "Veuillez patienter pendant que j'exécute les recherches de transport."}),
        _reponse({"text": "Métro 4 puis TGM : environ 1 h 15 jusqu'à Sidi Bou Saïd, puis TGM jusqu'à La Marsa."}),
    ], requetes))
    vus = []
    texte = agent.repondre("Comment aller du musée du Bardo à Sidi Bou Saïd puis à La Marsa en transport en commun ?",
                           lambda n, a, r, e: appels.append((n, a, r, e)), sur_texte=vus.append)
    assert texte.startswith("Métro 4 puis TGM")  # l'annonce n'est pas la réponse finale
    assert len(requetes) == 2 and "Tu as annoncé" in requetes[1]["contents"][-1]["parts"][0]["text"]
    segments = [a for n, a, r, e in appels if n == "trajet_transport_commun" and not e]
    assert [s["depart"] for s in segments] == ["TUN-002", "TUN-004"] and segments[1]["arrivee"] == "La Marsa"
    carte = donnees_carte([{"nom": n, "arguments": a, "resultat": r, "erreur": e} for n, a, r, e in appels])
    assert carte["type"] == "transport" and carte["segments"] == 2 and carte["arrivee"].endswith("Marsa Plage")

    appels.clear()
    agent2 = Agent(_faux_modele([_reponse({"text": "Environ 2 h de route."})], []))
    agent2.repondre("Combien de temps en voiture de Dougga à Tabarka puis Aïn Draham ?", lambda n, a, r, e: appels.append(n))
    assert appels.count("calculer_trajet") == 2 and "planifier_itineraire" in appels


def test_modele_signes():
    import base64
    from pathlib import Path
    from serveur import FICHIERS_STATIQUES
    nom, _ = FICHIERS_STATIQUES["/signes_cnn.json"]
    modele = json.loads((Path(__file__).with_name(nom)).read_text(encoding="utf-8"))
    assert modele["lettres"] == "ABCDEFGHIKLMNOPQRSTUVWXY"
    for couche in modele["couches"].values():
        nb = 1
        for d in couche["forme"]:
            nb *= d
        assert len(base64.b64decode(couche["donnees"])) == 4 * nb
    assert modele["couches"]["classifier.4.weight"]["forme"] == [24, 128]


def test_modele_asl():
    import base64
    from pathlib import Path
    from serveur import FICHIERS_STATIQUES
    m = json.loads(Path(__file__).with_name(FICHIERS_STATIQUES["/asl_modele.json"][0]).read_text(encoding="utf-8"))
    assert len(m["lettres"]) == 26 and len(m["mots"]) > 80 and m["images"] == 32
    assert {"hotel", "beach", "where", "j", "z"} <= set(m["classes"])
    assert m["couches"]["entree.w"]["forme"][1] == 226 and m["couches"]["sortie.w"]["forme"][0] == len(m["classes"])
    for couche in m["couches"].values():
        nb = 1
        for d in couche["forme"]:
            nb *= d
        assert len(base64.b64decode(couche["donnees"])) == 4 * nb
    # Chaque mot du modèle a sa traduction dans la page.
    page = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    assert all(f'"{m["classes"][i]}": "' in page for i in m["mots"])


def test_points_carte():
    from serveur import donnees_carte
    points_carte = lambda outils: (donnees_carte(outils) or {}).get("points", [])
    plan, _ = rag.executer_outil("planifier_itineraire", {"lieu_ids": ["TUN-032", "TUN-035", "TUN-034"], "nb_jours": 1})
    trajet = {"nom": "calculer_trajet", "arguments": {"depart_id": "TUN-043", "arrivee_id": "TUN-041"},
              "resultat": "{}", "erreur": False}
    itineraire = {"nom": "planifier_itineraire", "arguments": {}, "resultat": plan, "erreur": False}
    points = points_carte([trajet, itineraire, {"nom": "rechercher_lieux", "arguments": {}, "resultat": "[]", "erreur": False}])
    assert [p["nom"] for p in points][0] == "Houmt Souk (Djerba)" and len(points) == 3
    assert all(33 < p["lat"] < 34 and p["jour"] == 1 for p in points)
    assert [p["nom"] for p in points_carte([trajet])] == ["Médina et palmeraie de Tozeur", "Douz"]
    assert points_carte([{**itineraire, "erreur": True, "resultat": "Erreur"}]) == []


def test_taxi():
    import taxi
    from serveur import donnees_carte
    # Barème : calculs faits à la main, en millimes.
    assert taxi.compteur("individuel", 10000, 0) == 900 + 126 * 46 == 6696
    assert taxi.compteur("individuel", 10000, 0, heure=23) == 10044 and taxi.compteur("individuel", 10000, 0, heure=4) == 10044
    assert taxi.compteur("individuel", 10000, 0, heure=5) == 6696
    assert taxi.compteur("individuel", 0, 180, aeroport=True, bagages=2) == 4500 + 10 * 46 + 2000
    assert taxi.compteur("touristique", 7000, 0, clim=True) == round((1350 + 100 * 70) * 1.1)
    assert taxi.compteur("touristique", 0, 0, aeroport=True) == 1350 + 4500
    assert [taxi.prix_place(taxi.COLLECTIF, k) for k in (5, 5.1, 9, 27, 30)] == [750, 850, 850, 2300, 2580]
    assert taxi.prix_place(taxi.RURAL, 20, bagages=1) == 1720 + 1000
    v = taxi.verdict(40, {"nom": "Taxi jaune", "bas_dt": 14, "typique_dt": 15, "haut_dt": 16})
    assert v["niveau"] == "abus" and taxi.verdict(15, {**v, "nom": "x", "bas_dt": 14, "typique_dt": 15, "haut_dt": 16})["niveau"] == "normal"
    assert taxi.verdict(18, {"nom": "x", "bas_dt": 14, "typique_dt": 15, "haut_dt": 16})["niveau"] == "cher"

    # Sans réseau : OSRM simulé, puis panne (repli à vol d'oiseau).
    vrai_json, vrai_fichier = taxi._json, taxi.LOUAGES
    try:
        taxi._cache_routes.clear()
        taxi._json = lambda url: {"routes": [{"distance": 16500, "duration": 1200, "geometry": {"coordinates": [[10.227, 36.851], [10.34, 36.87]]}}]}
        assert taxi.situer("aéroport de Tunis")["aeroport"] and not taxi.situer("Sidi Bou Saïd")["aeroport"]
        taxi.LOUAGES = Path("introuvable.json")
        r = taxi.estimer_taxi("aéroport Tunis-Carthage", "Sidi Bou Saïd", heure="14:00", prix_demande=40)
        assert r["depart_aeroport"] and not r["tarif_nuit"] and r["distance_km"] == 16.5
        attente = 1200 * taxi.CIRCULATION["jour"][1]
        assert r["prix_taxi"]["individuel"]["typique_dt"] == taxi.compteur("individuel", 16500, attente, 14, True) / 1000
        assert r["verdict"]["niveau"] == "abus" and isinstance(r["louage"], str) and "trace" not in r
        carte = donnees_carte([{"nom": "estimer_taxi", "arguments": {"depart": "aéroport Tunis-Carthage", "arrivee": "Sidi Bou Saïd",
                                "heure": "14:00"}, "resultat": "{}", "erreur": False}])
        assert carte["type"] == "taxi" and len(carte["trace"]) == 2 and carte["compteurs"]["individuel"]["prise_aeroport"] == 4500
        taxi._cache_routes.clear()
        def panne(url):
            raise OSError("hors ligne")
        taxi._json = panne
        assert "vol d'oiseau" in taxi.estimer_taxi("Tunis", "Sousse", heure="22h")["methode"]
    finally:
        taxi._json, taxi.LOUAGES = vrai_json, vrai_fichier
        taxi._cache_routes.clear()

    # Détection dans le message : aéroports (sans les confondre avec Carthage ou la station
    # « L'Aéroport »), heure, prix annoncé, bagages ; la course est alors estimée d'office.
    from memoire import EtatVoyage, bloc_pour_le_modele, recherches_automatiques
    for message, depart, arrivee, extra in [
        ("Je sors de l'aéroport de Tunis-Carthage vers Sidi Bou Saïd à 14h, le chauffeur me demande 40 dinars",
         "aéroport Tunis-Carthage", "Sidi Bou Saïd", {"heure": "14:00", "prix_demande": 40.0}),
        ("taxi from Djerba airport to Houmt Souk at 22:30, 2 bags", "aéroport Djerba-Zarzis", "Houmt Souk (Djerba)",
         {"heure": "22:30", "bagages": 2}),
        ("Combien coûte un taxi de Sousse à Monastir ?", "Médina de Sousse", "Ribat et médina de Monastir", {}),
        # Adresse libre, avec faute de frappe : prise telle quelle, l'outil la corrige.
        ("Prix et durée d'un taxi jaune partant de l'aéroport de Carthage à l'avenue Habib Gourguiba à 12h00",
         "aéroport Tunis-Carthage", "avenue habib gourguiba", {"heure": "12:00"}),
    ]:
        etat = EtatVoyage()
        changes = etat.mettre_a_jour(message)
        assert [p["nom"] for p in etat.trajet] == [depart, arrivee] and etat.taxi == extra, (etat.trajet, etat.taxi)
        appels = []
        recherches_automatiques(etat, changes, lambda nom, args: (appels.append((nom, args)), ("{}", False))[1])
        assert [n for n, _ in appels] == ["estimer_taxi"] and all(appels[0][1][k] == v for k, v in extra.items())
        assert "Ne pose aucune question" in bloc_pour_le_modele(etat, [{"nom": "estimer_taxi", "arguments": {}, "erreur": False,
                                                                       "resultat": "{}", "resume": "{}", "note": ""}])
    # Adresses : faute de frappe corrigée ; l'avenue Habib-Bourguiba sans ville est celle de Tunis.
    import taxi
    assert taxi._corriger("avenue Habib Gourguiba") == "avenue habib bourguiba"
    assert taxi._celebre("l'avenue Habib Gourguiba")[0].endswith("(Tunis centre)")
    assert taxi._celebre("avenue Habib Bourguiba, Sousse") is None


def test_donnees_transport():
    import donnees_transport as d
    import memoire
    # Louages : prix officiel recopié tel quel (10,350 DT = 10350 millimes dans le PDF), jamais calculé.
    r = d.tarif_louage("Tunis", "Sousse")
    assert r["trouve"] and r["tarifs"][0]["prix_place_dt"] == 10.35 and "transport.tn" in r["tarifs"][0]["source"]
    assert d.tarif_louage("تونس", "سوسة")["tarifs"][0]["prix_place_dt"] == 10.35   # noms écrits en arabe
    assert d.tarif_louage("Tunis", "Djerba")["arrivee"] == "Houmet Souk"            # station de louage de Djerba
    assert d.tarif_louage("Sidi Bou Saïd", "Sousse")["depart"] == "Tunis"            # pas « Sidi Bou Ali »
    absent = d.tarif_louage("Hammamet", "Bizerte")
    assert not absent["trouve"] and "tarifs" not in absent and "aucune estimation" in absent["message"]
    try:
        d.tarif_louage("Tunis", "Paris")
        raise AssertionError("ville inconnue acceptée")
    except ValueError:
        pass
    assert all(l["millimes"] > 0 for l in d.LOUAGES)
    import taxi
    assert taxi.louage("Tunis", "Nabeul")["prix_place_dt"] == 5.2   # repris par le simulateur de taxi
    # Trains : départs triés, filtre horaire, ligne vide du relevé écartée.
    t = d.horaires_train("Tunis", "Sousse", "14h")
    assert t["trains"] and all(x["depart"] >= "14:00" for x in t["trains"])
    assert [x["depart"] for x in t["trains"]] == sorted(x["depart"] for x in t["trains"])
    assert all(x["duree_min"] > 0 for x in d.horaires_train("Sfax", "Gabès")["trains"])
    # Fiches pratiques.
    assert d.rechercher_infos_transport("comment fonctionne le louage")[0]["titre"].startswith("Principe et fonctionnement du louage")
    assert "Kerkennah" in d.rechercher_infos_transport("bac pour Kerkennah")[0]["titre"]
    assert d.rechercher_infos_transport("zzzz qqqq") == []
    # Détection dans les messages et recherches automatiques.
    def auto(message):
        e = memoire.EtatVoyage()
        ch = e.mettre_a_jour(message)
        faites = memoire.recherches_automatiques(e, ch, rag.executer_outil)
        return e, {f["nom"]: f for f in faites}, memoire.bloc_pour_le_modele(e, faites, ch) or ""
    e, f, bloc = auto("Combien coûte le louage de Tunis à Sousse ?")
    assert "louage" in e.intentions and "taxi" not in e.intentions and "estimer_taxi" not in f
    assert '"prix_place_dt": 10.35' in f["tarif_louage"]["resultat"] and "Question de LOUAGE" in bloc
    assert "rechercher_lieux" not in f and "rechercher_hotels" not in f
    # « Sidi Bouzid » n'est pas « Sidi Bou Saïd » (site de la base) : villes des tarifs officiels.
    e, f, bloc = auto("le prix de louage de tunis a sidi bouzid")
    assert f["tarif_louage"]["arguments"] == {"depart": "Tunis", "arrivee": "Sidi Bouzid"}
    assert '"prix_place_dt": 18.55' in f["tarif_louage"]["resultat"] and "AUCUN prix" in bloc
    e, f, bloc = auto("Quels sont les horaires du train de Tunis à Sousse après 14h ?")
    assert f["horaires_train"]["arguments"] == {"depart": "Tunis", "arrivee": "Sousse", "apres": "14:00"}
    assert "trajet_transport_commun" not in f and "Question de TRAIN" in bloc
    e, f, bloc = auto("comment fonctionne le louage en Tunisie ?")
    assert "rechercher_infos_transport" in f and "demande seulement" not in bloc and "cite le lien" in bloc
    e, f, bloc = auto("taxi jaune de l'aéroport de Carthage à Sidi Bou Saïd")
    assert "estimer_taxi" in f and "rechercher_infos_transport" not in f


def test_fenetre_historique_et_devises():
    from agent import historique_pour_modele
    import memoire
    # Historique : les 3 derniers échanges complets, les anciens réduits à « question -> réponse finale ».
    contenus = []
    for i in range(5):
        contenus += [{"role": "user", "parts": [{"text": f"Q{i}"}, {"text": "[Contexte ajouté par l'application] long"}]},
                     {"role": "model", "parts": [{"text": "…", "thought": True}, {"functionCall": {"name": "x", "args": {}}}]},
                     {"role": "user", "parts": [{"functionResponse": {"name": "x", "response": {"result": 1}}}]},
                     {"role": "model", "parts": [{"text": f"R{i}"}]}]
    allege = historique_pour_modele(contenus)
    assert allege[:4] == [{"role": "user", "parts": [{"text": "Q0"}]}, {"role": "model", "parts": [{"text": "R0"}]},
                          {"role": "user", "parts": [{"text": "Q1"}]}, {"role": "model", "parts": [{"text": "R1"}]}]
    assert allege[4:] == contenus[8:]  # Q2, Q3, Q4 intacts, appels d'outils compris
    assert historique_pour_modele(contenus[:8]) == contenus[:8]
    roles = [c["role"] for c in allege]
    assert all(a != b for a, b in zip(roles, roles[1:]))  # alternance user / model conservée
    # Conversion de devises demandée : faite d'office, sans redemander les devises.
    for message, attendu in [("Combien font 300 euros en dinars tunisiens ?", {"montant": 300.0, "de": "EUR", "vers": "TND"}),
                             ("convert 100 USD to EUR", {"montant": 100.0, "de": "USD", "vers": "EUR"}),
                             ("50 € en TND", {"montant": 50.0, "de": "EUR", "vers": "TND"})]:
        e = memoire.EtatVoyage()
        e.mettre_a_jour(message)
        assert e.conversion == attendu and "devise" in e.intentions, (message, e.conversion)
    e = memoire.EtatVoyage()
    e.mettre_a_jour("J'ai un budget de 300 euros")
    assert not e.conversion
    faites = [{"nom": "convertir_devise", "arguments": {}, "resultat": "{}", "erreur": False, "note": "", "resume": "{}"}]
    e.intentions.add("devise")
    assert "Ne redemande pas les devises" in memoire.bloc_pour_le_modele(e, faites)
    # Langue : une question en anglais ou en arabe reçoit la consigne de répondre dans cette langue.
    assert memoire.langue_du_message("How much is a louage from Tunis to Sousse?") == "anglais"
    assert memoire.langue_du_message("كم سعر اللواج من تونس إلى سوسة") == "arabe"
    assert memoire.langue_du_message("Combien coûte le louage de Tunis à Sousse ?") is None
    e = memoire.EtatVoyage()
    e.mettre_a_jour("How much is a louage from Tunis to Sousse?")
    assert "doit être en anglais" in memoire.bloc_pour_le_modele(e, faites)
    # Fiches pratiques : les anciens prix sont retirés, l'accès au bac est trouvé.
    import donnees_transport as d
    assert not any(d._PRIX.search(x["extrait"]) for x in d.rechercher_infos_transport("prix du louage par heure", 6))
    assert any("Accès" in x["section"] for x in d.rechercher_infos_transport("Comment prendre le bac pour Kerkennah ?", 4))


def test_langue_suit_le_dernier_message():
    import memoire
    etat = memoire.EtatVoyage()
    etat.mettre_a_jour("What should I see in Kairouan?")
    memoire.bloc_pour_le_modele(etat, [])
    assert etat.langue_precedente == "anglais"
    etat.mettre_a_jour("Combien coûte le louage de Tunis à Sousse ?")
    bloc = memoire.bloc_pour_le_modele(etat, [])
    assert bloc and "de nouveau en français" in bloc, bloc
    etat.mettre_a_jour("Et le train de Tunis à Sousse ?")
    assert "de nouveau en français" not in (memoire.bloc_pour_le_modele(etat, []) or "")  # une seule fois


def test_correction_lieux_voix():
    import correction_lieux as c
    # Vraies erreurs de Whisper-base relevées par test_complet.py.
    for entendu, attendu in [("Combien coûtent le lorage de Tunis à sauce ?", "Combien coûtent le louage de Tunis à Sousse ?"),
                             ("Le prix de loisge de Tunis a sidibouside.", "Le prix de loisge de Tunis a Sidi Bouzid."),
                             ("Loge de amamètre à biseurde.", "louage de Hammamet à Bizerte."),
                             ("Comment aller du barre d'eau à sidibou saïe dans métro ?",
                              "Comment aller du Bardo à Sidi Bou Saïd dans métro ?"),
                             ("Je voudrais visiter Carthage et s'idi boussaïde demain matin.",
                              "Je voudrais visiter Carthage et Sidi Bou Saïd demain matin."),
                             ("Je veux louer une voiture à l'aéroport de Gerber.", "Je veux louer une voiture à l'aéroport de Djerba.")]:
        corrige, corrections = c.corriger(entendu)
        assert corrige == attendu, (entendu, corrige)
        assert all(set(x) == {"entendu", "corrige", "ressemblance"} for x in corrections)
    # Phrases justes : rien ne change (pas de « métro » -> Mateur, « la mer » -> Ouled Ameur…).
    for juste in ["Comment acheter un ticket de métro à Tunis ?", "Quel temps fait-il à Tozeur au mois d'avril ?",
                  "Où manger du poisson à La Goulette ?", "Parle-moi de l'amphithéâtre d'El Jem",
                  "On peut aller à la mer en bus ?", "Montre-moi la carte du sud", "Une loge au théâtre"]:
        assert c.corriger(juste) == (juste, []), (juste, c.corriger(juste))
    assert c.cle("Sousse") == c.cle("sauce") and c.cle("Tozeur") == c.cle("toseur")


def test_explicabilite_et_metriques():
    import explication
    import memoire
    import donnees_transport  # noqa: F401
    e = memoire.EtatVoyage()
    message = "le prix de louage de tunis a sidi bouzid"
    ch = e.mettre_a_jour(message)
    faites = memoire.recherches_automatiques(e, ch, rag.executer_outil)
    outils = [{k: f[k] for k in ("nom", "arguments", "resultat", "erreur")} for f in faites]
    auto = {o["nom"] + json.dumps(o["arguments"], sort_keys=True, ensure_ascii=False, default=str) for o in outils}
    texte = "La place coûte 18.55 DT. Le trajet dure environ 4 h. Pensez aussi à Dougga."
    ex = explication.expliquer(message, texte, outils, auto, e.intentions)
    # 1. XAI : qui a lancé quoi, pourquoi, sur quelle source ; origine de chaque chiffre.
    d = ex["xai"]["decisions"][0]
    assert d["outil"] == "tarif_louage" and d["par"] == "application" and "louage" in d["pourquoi"]
    assert "transport.tn" in d["source"]
    assert {"chiffre": "18.55 DT", "source": "tarif_louage"} in ex["xai"]["chiffres"]
    assert all(doc["mots"] and doc["score"] > 0 for doc in ex["xai"]["documents"])
    # 2. Retrieval.
    r = ex["retrieval"]
    assert r["recherches_exactes"] == r["recherches_exactes_reussies"] == 1 and r["documents"] >= 1
    # 3. Génération : le chiffre inventé et le lieu hors contexte sont repérés.
    g = ex["generation"]
    assert g["chiffres"] == 2 and g["chiffres_justifies"] == 1 and g["fidelite"] == 0.5
    assert g["chiffres_non_justifies"] == ["4 h"] and g["lieux_hors_contexte"] == ["Dougga"]
    # Réponse fidèle : 100 %, rien hors contexte ; « Jour 1 » et les années ne comptent pas comme affirmations.
    g = explication.expliquer(message, "Jour 1 : en 2026, la place Tunis - Sidi Bouzid coûte 18,550 DT.",
                              outils, auto, e.intentions)["generation"]
    assert g["fidelite"] == 1.0 and not g["lieux_hors_contexte"]
    # Sans recherche : rien n'est inventé dans l'explication.
    vide = explication.expliquer("Bonjour", "Bonjour !", [])
    assert vide["xai"]["decisions"] == [] and vide["retrieval"]["documents"] == 0 and vide["generation"]["fidelite"] is None
    # Évaluation hors ligne : métriques de retrieval sur les jeux annotés.
    import evaluer_rag
    ret, _ = evaluer_rag.evaluer_retrieval()
    assert ret["lieux"]["Hit@3"] >= 0.9 and ret["fiches"]["Hit@1"] >= 0.8 and all(ok for *_, ok in ret["exactes"])
    m = evaluer_rag.metriques_classement([["a", "b", "c"]], [{"b"}])
    assert m["Hit@1"] == 0 and m["Hit@3"] == 1 and m["MRR"] == 0.5


def test_transport_commun():
    import transport
    from serveur import donnees_carte
    assert "trajet_transport_commun" in [t["name"] for t in rag.TOOLS]

    t = transport.trajet_transport_commun("Place de Barcelone", "Sidi Bou Saïd")
    lignes = [e["ligne"] for e in t["etapes"] if e["type"] == "transport"]
    assert lignes[-1] == "TGM" and t["nb_correspondances"] == 1 and 35 < t["duree_totale_min"] < 80
    tgm = t["etapes"][-1]
    assert tgm["direction"] == "La Marsa Plage" and tgm["de"] == "Tunis Marine" and tgm["nb_arrets"] == 14
    assert "coords" not in tgm  # le modèle ne reçoit pas le tracé

    # Depuis un lieu de la base : marche jusqu'à la station, noms tolérants
    bardo = transport.trajet_transport_commun("musee du bardo", "barcelonne")
    assert bardo["etapes"][0]["type"] == "marche" and bardo["etapes"][1]["ligne"] == "Métro 4"
    assert bardo["etapes"][1]["direction"] == "Tunis Marine"
    retour = transport.trajet_transport_commun("barcelonne", "TUN-002")
    assert abs(retour["duree_totale_min"] - bardo["duree_totale_min"]) <= 1

    # Deux arrêts voisins : pas de correspondance ; points très proches : à pied
    assert transport.trajet_transport_commun("Bab Saadoun", "Bab El Assel")["nb_correspondances"] == 0
    assert [e["type"] for e in transport.trajet_transport_commun("TUN-004", "Sidi Bou Saïd")["etapes"]] == ["marche"]

    # Erreurs utiles au modèle
    for depart, arrivee, attendu in [("Tunis Marine", "Dougga", "hors de la zone"), ("mourouj", "TGM", "El Mourouj 1"),
                                     ("Tunis Marine", "zzz", "introuvable")]:
        contenu, erreur = rag.executer_outil("trajet_transport_commun", {"depart": depart, "arrivee": arrivee})
        assert erreur and attendu in contenu, contenu
    assert [l["ligne"] for l in transport.lignes_transport("république")["lignes"]] == ["Métro 2", "Métro 3", "Métro 4", "Métro 5"]

    # Carte : tracé coloré par ligne, recalculé côté serveur
    carte = donnees_carte([{"nom": "trajet_transport_commun", "erreur": False, "resultat": "{}",
                            "arguments": {"depart": "Place de Barcelone", "arrivee": "Sidi Bou Saïd"}}])
    assert carte["type"] == "transport" and carte["etapes"][-1]["couleur"] == "#AD1457"
    assert len(carte["etapes"][-1]["coords"]) == 15
    json.dumps(carte, allow_nan=False)


def test_reservation():
    import datetime
    import reservation
    from serveur import offres
    assert {"offres_hotels", "location_voiture"} <= {t["name"] for t in rag.TOOLS}
    arrivee = datetime.date.today() + datetime.timedelta(days=30)
    depart = arrivee + datetime.timedelta(days=3)

    appels = []

    def faux_json(url):  # remplace les appels à Xotelo
        appels.append(url)
        if "/list?" in url:
            return {"result": {"list": [
                {"name": "Hôtel A", "key": "g1-d1", "accommodation_type": "Hotel", "url": "https://exemple/a",
                 "review_summary": {"rating": 4.5, "count": 120}},
                {"name": "Hôtel B", "key": "g1-d2", "url": "https://exemple/b", "review_summary": {}},
                {"name": "Hôtel complet", "key": "g1-d3", "url": "https://exemple/c"}]}}
        tarifs = {"g1-d1": [{"name": "Expedia", "rate": 90}, {"name": "Booking.com", "rate": 80}],
                  "g1-d2": [{"name": "Agoda.com", "rate": 40}], "g1-d3": []}
        return {"result": {"rates": tarifs[url.split("hotel_key=")[1].split("&")[0]]}}

    vrai_json, reservation._json = reservation._json, faux_json
    try:
        r = reservation.offres_hotels("TUN-032", str(arrivee), str(depart))  # Houmt Souk -> Djerba
        assert r["destination"] == "Djerba" and r["nuits"] == 3 and "location_key=g297941" in appels[0]
        assert [(o["nom"], o["prix_nuit_eur"], o["vendeur"]) for o in r["offres"]] == [
            ("Hôtel B", 40, "Agoda.com"), ("Hôtel A", 80, "Booking.com")]  # trié, sans l'hôtel sans tarif
        assert r["offres"][1]["total_sejour_eur"] == 240 and f"checkin={arrivee}" in r["offres"][1]["lien_reservation"]
        assert len(reservation.offres_hotels("djerba", str(arrivee), str(depart), prix_max_eur=50)["offres"]) == 1

        def en_panne(url):
            raise OSError("réseau coupé")
        reservation._json = en_panne
        contenu, erreur = rag.executer_outil("offres_hotels", {"destination": "Tunis", "date_arrivee": str(arrivee),
                                                               "date_depart": str(depart)})
        assert erreur and "rechercher_hotels" in contenu
    finally:
        reservation._json = vrai_json

    # Erreurs sans appel réseau : dates passées ou inversées, zone non couverte
    for arguments, attendu in [(("Tunis", "2020-01-01", "2020-01-03"), "passée"),
                               (("Tunis", str(depart), str(arrivee)), "après"),
                               (("Dougga", str(arrivee), str(depart)), "Pas de prix en direct")]:
        try:
            reservation.offres_hotels(*arguments)
            raise AssertionError("erreur attendue")
        except ValueError as e:
            assert attendu in str(e), e

    voiture = reservation.location_voiture("Douz", str(arrivee), str(depart))
    assert "TOE" in voiture["prise_en_charge"] or "GAE" in voiture["prise_en_charge"]
    assert all(str(arrivee) in lien["url"] for lien in voiture["liens"])
    fiches = offres([{"nom": "location_voiture", "erreur": False, "resultat": json.dumps(voiture)},
                     {"nom": "offres_hotels", "erreur": True, "resultat": "Erreur"},
                     {"nom": "rechercher_lieux", "erreur": False, "resultat": "[]"}])
    assert [f["type"] for f in fiches] == ["location_voiture"]


def test_devises():
    import os
    import devises
    assert "convertir_devise" in [t["name"] for t in rag.TOOLS]
    appels = []

    def faux_json(url, entetes=None):  # remplace ExchangeRate-API et REST Countries
        appels.append((url, entetes))
        if "restcountries" in url:
            if "q=Atlantide" in url:
                return {"data": {"objects": []}}
            return {"data": {"objects": [{"names": {"common": "Canada", "translations": {"fra": {"common": "Canada"}}},
                                          "currencies": [{"code": "CAD", "name": "Canadian dollar"}]}]}}
        base = url.rsplit("/", 1)[1]
        if base not in ("TND", "EUR"):
            return {"result": "error"}
        return {"result": "success", "time_last_update_utc": "Mon, 16 Nov 2026 00:02:31 +0000",
                "rates": {"TND": 1 if base == "TND" else 3.32, "EUR": 0.3 if base == "TND" else 1, "CAD": 0.47}}

    vrai_json, devises._json = devises._json, faux_json
    cle = os.environ.get("RESTCOUNTRIES_API_KEY")
    os.environ["RESTCOUNTRIES_API_KEY"] = "cle-de-test"
    devises._cache_taux.clear(), devises._cache_pays.clear()
    try:
        r = devises.convertir_devise(350, "tnd", "EUR")
        assert (r["resultat"], r["taux"], r["de"], r["vers"]) == (105.0, 0.3, "TND", "EUR")
        nb = len(appels)
        assert devises.convertir_devise(100, "TND", "EUR")["resultat"] == 30.0 and len(appels) == nb  # cache

        canada = devises.convertir_devise(200, "TND", "Canada")  # pays -> devise par REST Countries
        assert canada["vers"] == "CAD" and canada["resultat"] == 94.0 and canada["devise_cible"]["pays"] == "Canada"
        url, entetes = next(a for a in appels if "restcountries" in a[0])
        assert "q=Canada" in url and entetes == {"Authorization": "Bearer cle-de-test"}

        for arguments, attendu in [({"montant": 10, "de": "TND", "vers": "Atlantide"}, "introuvable"),
                                   ({"montant": -5, "de": "TND", "vers": "EUR"}, "positif")]:
            contenu, erreur = rag.executer_outil("convertir_devise", arguments)
            assert erreur and attendu in contenu, contenu
        assert "cle-de-test" not in json.dumps(canada)  # la clé ne part jamais vers le modèle
    finally:
        devises._json = vrai_json
        devises._cache_taux.clear(), devises._cache_pays.clear()
        if cle is None:
            del os.environ["RESTCOUNTRIES_API_KEY"]
        else:
            os.environ["RESTCOUNTRIES_API_KEY"] = cle


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tests = [f for nom, f in sorted(globals().items()) if nom.startswith("test_")]
    for test in tests:
        test()
        print(f"OK  {test.__name__}")
    print(f"\n{len(tests)} tests réussis.")
