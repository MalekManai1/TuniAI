"""Test complet du chatbot : métriques de chaque étape, bout en bout et explicabilité (XAI).

Étapes (chacune met son résultat en cache dans test_complet/, pour pouvoir relancer la suite seule) :
  voix       Whisper-base (même modèle que la page) : WER, CER et latence sur des questions lues par
             la voix française de Windows, en trois conditions (normale, rapide, avec bruit).
  signes     Modèle de langue des signes : Top-1 / Top-3 / Top-5 sur un bloc de test tenu à l'écart
             (quasi-copies du même côté), latence d'inférence et fenêtres par seconde.
  retrieval  Hit@k, Précision@3 (context precision), Rappel@5 (context recall), MRR, nDCG@5.
  chatbot    Les 8 questions annotées, tapées au clavier puis dictées (texte issu de Whisper) :
             exactitude (taux de résolution), fidélité, lieux hors contexte, pertinence, latence
             détaillée (outils et retrieval / modèle de langage) et panneau XAI de chaque réponse.
  rapport    test_complet/rapport_test_complet.html (+ PDF imprimé par Edge).

Usage :  python test_complet.py [étapes...]     (sans argument : toutes)
Le modèle de langage utilisé est celui de l'API Gemini (CHATBOT_MOTEUR=api), pas Gemma en local.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "test_complet"
SORTIE.mkdir(exist_ok=True)
AUDIO = SORTIE / "audio"
os.environ["CHATBOT_MOTEUR"] = "api"  # avant l'import d'agent : l'API Gemini, pas Gemma en local
sys.path.insert(0, str(ICI))

import evaluer_rag  # noqa: E402

QUESTIONS_VOIX = [q for q, _ in evaluer_rag.GENERATION_ANNOTEE] + [
    "Je voudrais visiter Carthage et Sidi Bou Saïd demain matin.",
    "Quels sont les plus beaux sites du sud tunisien ?",
    "Trouve-moi un hôtel pas cher à Hammamet pour trois nuits.",
    "Où manger du poisson à La Goulette ?",
    "Propose un itinéraire de cinq jours entre Tunis, Kairouan et Djerba.",
    "Quel temps fait-il à Tozeur au mois d'avril ?",
    "Combien de temps faut-il pour aller de Sousse à Monastir ?",
    "Je cherche une plage calme près de Nabeul.",
    "Est-ce que le musée du Bardo est ouvert le lundi ?",
    "Comment acheter un ticket de métro à Tunis ?",
    "Je veux louer une voiture à l'aéroport de Djerba.",
    "Quelle est la meilleure saison pour visiter le désert ?",
]
CONDITIONS = {"normale": 0, "rapide": 3, "bruit": 0}  # débit de la voix Windows (-10 à 10)


def ecrire(nom, donnees):
    (SORTIE / nom).write_text(json.dumps(donnees, ensure_ascii=False, indent=1), encoding="utf-8")


def lire(nom):
    p = SORTIE / nom
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ============================================================================ 1. voix (Whisper)
def normaliser_transcription(t: str) -> list[str]:
    t = unicodedata.normalize("NFKC", t).lower().replace("’", "'")
    t = re.sub(r"(\d+)\s*h\b", r"\1 h", t)
    t = re.sub(r"[^\w\s']|_", " ", t).replace("'", " ")
    return t.split()


def distance(a: list, b: list) -> int:
    ligne = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prec, ligne[0] = ligne[0], i
        for j, y in enumerate(b, 1):
            prec, ligne[j] = ligne[j], min(ligne[j] + 1, ligne[j - 1] + 1, prec + (x != y))
    return ligne[-1]


def synthetiser():
    """Questions lues par la voix française de Windows (Hortense), en WAV 16 kHz mono."""
    AUDIO.mkdir(exist_ok=True)
    taches = [{"texte": q, "debit": CONDITIONS[c], "fichier": str(AUDIO / f"{c}_{i:02d}.wav")}
              for c in ("normale", "rapide") for i, q in enumerate(QUESTIONS_VOIX)]
    a_faire = [t for t in taches if not Path(t["fichier"]).exists()]
    if a_faire:
        liste = SORTIE / "synthese.json"
        liste.write_text(json.dumps(a_faire, ensure_ascii=False), encoding="utf-8")
        script = r'''
Add-Type -AssemblyName System.Speech
$taches = Get-Content -Raw -Encoding UTF8 $args[0] | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("Microsoft Hortense Desktop")
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo 16000, ([System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen), ([System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($t in $taches) { $s.Rate = $t.debit; $s.SetOutputToWaveFile($t.fichier, $format); $s.Speak($t.texte) }
$s.SetOutputToNull()
'''
        ps = SORTIE / "synthese.ps1"
        ps.write_text(script, encoding="utf-8-sig")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), str(liste)], check=True)
    # Condition « bruit » : voix normale + bruit blanc à 15 dB de rapport signal / bruit.
    alea = np.random.default_rng(7)
    for i in range(len(QUESTIONS_VOIX)):
        cible = AUDIO / f"bruit_{i:02d}.wav"
        if not cible.exists():
            x = charger(AUDIO / f"normale_{i:02d}.wav")
            bruit = alea.normal(0, 1, len(x)) * np.sqrt(np.mean(x ** 2) / 10 ** (15 / 10))
            enregistrer(cible, np.clip(x + bruit, -1, 1))


def charger(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def enregistrer(p: Path, x: np.ndarray):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def etape_voix():
    synthetiser()
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", "openai/whisper-base", device="cpu")
    options = {"language": "french", "task": "transcribe"}
    asr({"raw": charger(AUDIO / "normale_00.wav"), "sampling_rate": 16000}, generate_kwargs=options)  # chauffe
    lignes = []
    for c in CONDITIONS:
        for i, ref in enumerate(QUESTIONS_VOIX):
            x = charger(AUDIO / f"{c}_{i:02d}.wav")
            debut = time.perf_counter()
            hyp = asr({"raw": x, "sampling_rate": 16000}, generate_kwargs=options)["text"].strip()
            duree = time.perf_counter() - debut
            r, h = normaliser_transcription(ref), normaliser_transcription(hyp)
            rc, hc = list(" ".join(r)), list(" ".join(h))
            lignes.append({"condition": c, "i": i, "reference": ref, "transcription": hyp,
                           "erreurs_mots": distance(r, h), "mots": len(r),
                           "erreurs_car": distance(rc, hc), "caracteres": len(rc),
                           "duree_audio": len(x) / 16000, "latence": duree})
            print(f"  {c:8} WER {lignes[-1]['erreurs_mots'] / len(r):5.1%}  {duree:4.1f} s  {hyp}")
    ecrire("voix.json", lignes)


# ============================================================================ 2. langue des signes
def etape_signes():
    sys.path.insert(0, str(ICI / "outils" / "asl"))
    import torch
    import entrainer as E
    d = np.load(ICI / "outils" / "asl" / "points.npz")
    M, B, noms, sources = d["mains"], d["buste"], d["classes"], d["sources"]
    # Même filtrage que entrainer.main().
    garde = (np.isfinite(B[:, :, 1:3]).all((2, 3)).mean(1) > .5) & np.array(["_aug_" not in n and "_aw" not in n for n in sources])
    garde &= ~np.array([bool(re.search(r"_[a-z]_.{3}_\d+\.mp4$", n)) for n in sources])
    M, B, noms = M[garde], B[garde], noms[garde]
    classes, compte = np.unique(noms, return_counts=True)
    classes = [str(c) for c, n in zip(classes, compte) if n >= 5]
    garde = np.isin(noms, classes)
    M, B, noms = M[garde], B[garde], noms[garde]
    y = np.array([classes.index(n) for n in noms])
    lettres = [i for i, c in enumerate(classes) if len(c) == 1]
    g = E.groupes(E.caracteristiques(M, B), y)
    alea = np.random.default_rng(E.GRAINE)
    bloc = np.zeros(len(y), int)
    for c in range(len(classes)):
        for k, gid in enumerate(alea.permutation(np.unique(g[y == c]))):
            bloc[(g == gid) & (y == c)] = (k + c) % 5
    te, tr = np.where(bloc == 0)[0], np.where(bloc != 0)[0]
    print(f"  {len(tr)} séquences d'entraînement, {len(te)} de test, {len(classes)} classes ; 100 époques sur {E.APPAREIL}")
    debut = time.time()
    net = E.entrainer(M, B, y, tr, len(classes), 100)
    duree_entrainement = time.time() - debut
    z = E.predire(net, M, B, te)
    rang = np.argsort(-z, 1)
    v = y[te]

    def top(k, masque=slice(None)):
        return float((rang[masque, :k] == v[masque, None]).any(1).mean())
    est_lettre = np.isin(v, lettres)
    res = {"n_test": int(len(te)), "n_entrainement": int(len(tr)), "classes": len(classes),
           "top1": top(1), "top3": top(3), "top5": top(5),
           "lettres": {"n": int(est_lettre.sum()), "top1": top(1, est_lettre), "top5": top(5, est_lettre)},
           "mots": {"n": int((~est_lettre).sum()), "top1": top(1, ~est_lettre), "top5": top(5, ~est_lettre)},
           "duree_entrainement_s": duree_entrainement}
    # Latence : une fenêtre de 32 images à la fois, sur processeur (la page calcule sur le processeur).
    net_cpu = net.to("cpu").eval()
    x = torch.tensor(E.caracteristiques(M[te[:1]], B[te[:1]]))
    with torch.no_grad():
        for _ in range(10):
            net_cpu(x)
        t = time.perf_counter()
        for _ in range(200):
            net_cpu(x)
    res["latence_ms"] = (time.perf_counter() - t) / 200 * 1000
    res["fenetres_par_s"] = 1000 / res["latence_ms"]
    print("  ", json.dumps(res))
    ecrire("signes.json", res)


# ============================================================================ 3. retrieval
def etape_retrieval():
    res, _ = evaluer_rag.evaluer_retrieval()
    ecrire("retrieval.json", {"lieux": res["lieux"], "fiches": res["fiches"],
                              "lieux_details": res["lieux_details"],
                              "exactes": [(n, a, ok) for n, a, ok in res["exactes"]]})
    print("  ", res["lieux"], res["fiches"])


# ============================================================================ 4. chatbot de bout en bout
def etape_chatbot():
    import uuid
    import agent
    import serveur
    duree_outils = {"s": 0.0}
    vrai = agent.executer_outil

    def chronometre(nom, arguments):
        t = time.perf_counter()
        try:
            return vrai(nom, arguments)
        finally:
            duree_outils["s"] += time.perf_counter() - t
    agent.executer_outil = chronometre

    voix = {(l["condition"], l["i"]): l for l in (lire("voix.json") or [])}
    resultats = lire("chatbot.json") or []  # on ne refait pas ce qui est déjà mesuré
    faits = {(r["i"], r["mode"]) for r in resultats if not r.get("erreur")}
    resultats = [r for r in resultats if (r["i"], r["mode"]) in faits]
    for i, (question, attendu) in enumerate(evaluer_rag.GENERATION_ANNOTEE):
        entrees = [("clavier", question, 0.0, False)]
        if ("normale", i) in voix:
            v = voix[("normale", i)]
            entrees += [("voix", v["transcription"], v["latence"], False),               # transcription brute
                        ("voix corrigée", v["transcription"], v["latence"], True)]      # + correction des lieux
        for mode, message, latence_voix, corriger in entrees:
            if (i, mode) in faits:
                continue
            duree_outils["s"] = 0.0
            premier = {}

            def evenement(e):
                premier.setdefault(e["type"], time.perf_counter())
            debut = time.perf_counter()
            r = serveur.traiter("test-" + uuid.uuid4().hex[:8], message, evenement=evenement, voix=corriger)
            total = time.perf_counter() - debut
            g = (r.get("explication") or {}).get("generation") or {}
            resultats.append({
                "i": i, "mode": mode, "question": question, "message": r.get("message", message),
                "corrections": r.get("corrections", []), "erreur": r.get("erreur", False),
                "exacte": bool(re.search(attendu, r["texte"])), "texte": r["texte"],
                "latence_voix": latence_voix, "latence_outils": duree_outils["s"],
                "latence_premier_texte": (premier["texte"] - debut) if "texte" in premier else None,
                "latence_chatbot": total, "explication": r.get("explication"), **{f"g_{k}": v for k, v in g.items()}})
            print(f"  {mode:7} {'OK ' if resultats[-1]['exacte'] else 'NON'} {total:5.1f} s  {message}")
            ecrire("chatbot.json", resultats)
            time.sleep(4)  # quota gratuit de l'API
    agent.executer_outil = vrai


# ============================================================================ 5. rapport
def image(fig) -> str:
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(tampon.getvalue()).decode() + '">'


def pct(v):
    return "—" if v is None else f"{100 * v:.0f} %"


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def tableau(entetes, lignes):
    h = "<table><tr>" + "".join(f"<th>{e}</th>" for e in entetes) + "</tr>"
    for l in lignes:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in l) + "</tr>"
    return h + "</table>"


def etape_rapport():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    VERT, VIOLET, SABLE = "#2F7D60", "#7A72D6", "#C9A66B"
    voix, signes, ret, chat = lire("voix.json"), lire("signes.json"), lire("retrieval.json"), lire("chatbot.json")
    p = []

    # --- synthèse
    synthese = []
    if voix:
        n = [l for l in voix if l["condition"] == "normale"]
        import correction_lieux
        wc = sum(distance(normaliser_transcription(l["reference"]), normaliser_transcription(correction_lieux.corriger(l["transcription"])[0]))
                 for l in n) / sum(l["mots"] for l in n)
        synthese.append(("1. Entrée audio", "Whisper-base + correction des lieux",
                         f"WER {sum(l['erreurs_mots'] for l in n) / sum(l['mots'] for l in n):.1%} → {wc:.1%} après correction · "
                         f"CER {sum(l['erreurs_car'] for l in n) / sum(l['caracteres'] for l in n):.1%} · "
                         f"latence {np.mean([l['latence'] for l in n]):.1f} s (voix normale)"))
    if signes:
        synthese.append(("2. Entrée vidéo", "CNN 1D sur points MediaPipe",
                         f"Top-1 {pct(signes['top1'])} · Top-5 {pct(signes['top5'])} · "
                         f"{signes['latence_ms']:.1f} ms par fenêtre ({signes['fenetres_par_s']:.0f} fenêtres/s)"))
    if ret:
        synthese.append(("3. Retrieval", "TF-IDF n-grammes de caractères",
                         f"Précision@3 {ret['lieux']['Précision@3']:.2f} · Rappel@5 {ret['lieux']['Rappel@5']:.2f} · "
                         f"MRR {ret['lieux']['MRR']:.2f} (sites)"))
    if chat:
        cl = [r for r in chat if r["mode"] == "clavier"]
        fid = [r["g_fidelite"] for r in cl if r.get("g_fidelite") is not None]
        synthese.append(("4. Génération", "Gemma 4 (API Gemini)",
                         f"résolution {pct(np.mean([r['exacte'] for r in cl]))} · fidélité {pct(np.mean(fid) if fid else None)} · "
                         f"pertinence {np.mean([r.get('g_pertinence_question') or 0 for r in cl]):.2f}"))
    p.append("<h2>Synthèse</h2>" + tableau(["Étape", "Composant", "Métriques principales"], synthese))

    # --- 1. voix
    if voix:
        import correction_lieux
        lignes, wer, wer_c = [], {}, {}
        for c in CONDITIONS:
            ls = [l for l in voix if l["condition"] == c]
            wer[c] = sum(l["erreurs_mots"] for l in ls) / sum(l["mots"] for l in ls)
            wer_c[c] = sum(distance(normaliser_transcription(l["reference"]),
                                    normaliser_transcription(correction_lieux.corriger(l["transcription"])[0]))
                           for l in ls) / sum(l["mots"] for l in ls)
            lignes.append((c, len(ls), f"{wer[c]:.1%}", f"<b>{wer_c[c]:.1%}</b>",
                           f"{sum(l['erreurs_car'] for l in ls) / sum(l['caracteres'] for l in ls):.1%}",
                           f"{np.mean([l['latence'] for l in ls]):.2f} s",
                           f"{np.mean([l['latence'] / l['duree_audio'] for l in ls]):.2f}"))
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        xs = np.arange(len(wer))
        ax.bar(xs - .2, [100 * v for v in wer.values()], .4, color=VIOLET, label="transcription brute")
        ax.bar(xs + .2, [100 * v for v in wer_c.values()], .4, color=VERT, label="après correction des lieux")
        ax.set_xticks(xs, list(wer)); ax.set_ylabel("WER (%)"); ax.legend(); ax.set_title("Taux d'erreur par mot selon la condition")
        pires = sorted([l for l in voix if l["condition"] == "normale"], key=lambda l: -l["erreurs_mots"] / l["mots"])[:5]
        p.append("<h2>1. Entrée audio : Whisper-base</h2><p>Questions lues par la voix française de Windows (Hortense), 16 kHz ; "
                 "condition « bruit » : bruit blanc ajouté à 15 dB. Modèle exécuté sur processeur, comme dans le navigateur. "
                 "RTF = temps de calcul / durée de l'audio.</p>"
                 + tableau(["Condition", "Questions", "WER brut", "WER corrigé", "CER brut", "Latence moyenne", "RTF"], lignes) + image(fig)
                 + "<h3>Transcriptions les moins bonnes (voix normale)</h3>"
                 + tableau(["Question", "Transcription", "WER"],
                           [(esc(l["reference"]), esc(l["transcription"]), f"{l['erreurs_mots'] / l['mots']:.0%}") for l in pires]))

    # --- 2. signes
    if signes:
        fig, ax = plt.subplots(figsize=(6, 2.6))
        noms = ["Top-1", "Top-3", "Top-5"]
        ax.bar(noms, [100 * signes[k] for k in ("top1", "top3", "top5")], color=VERT); ax.set_ylim(0, 100); ax.set_ylabel("%")
        ax.set_title("Langue des signes : précision sur le bloc de test")
        p.append("<h2>2. Entrée vidéo : langue des signes</h2><p>Bloc de test tenu à l'écart (1 bloc sur 5, quasi-copies du même côté), "
                 f"modèle appris sur les 4 autres ({signes['n_entrainement']} séquences, 100 époques, "
                 f"{signes['duree_entrainement_s'] / 60:.1f} min). Latence : une fenêtre de 32 images, sur processeur.</p>"
                 + tableau(["Sous-ensemble", "n", "Top-1", "Top-5"],
                           [("tout", signes["n_test"], pct(signes["top1"]), pct(signes["top5"])),
                            ("lettres", signes["lettres"]["n"], pct(signes["lettres"]["top1"]), pct(signes["lettres"]["top5"])),
                            ("mots", signes["mots"]["n"], pct(signes["mots"]["top1"]), pct(signes["mots"]["top5"]))])
                 + tableau(["Top-3", "Latence par fenêtre", "Fenêtres par seconde"],
                           [(pct(signes["top3"]), f"{signes['latence_ms']:.2f} ms", f"{signes['fenetres_par_s']:.0f}")])
                 + image(fig) + "<p class='note'>Non mesuré ici : le temps de MediaPipe dans le navigateur (dépend de la webcam et du processeur).</p>")

    # --- 3. retrieval
    if ret:
        noms = ["Hit@1", "Hit@3", "Précision@3", "Rappel@5", "MRR", "nDCG@5"]
        fig, ax = plt.subplots(figsize=(7, 2.8))
        xs = np.arange(len(noms))
        ax.bar(xs - .2, [ret["lieux"][k] for k in noms], .4, label="sites", color=VERT)
        ax.bar(xs + .2, [ret["fiches"][k] for k in noms], .4, label="fiches transport", color=VIOLET)
        ax.set_xticks(xs, noms); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Métriques de retrieval")
        ok = sum(e[2] for e in ret["exactes"])
        p.append("<h2>3. Retrieval</h2><p>Précision@3 = <i>context precision</i>, Rappel@5 = <i>context recall</i>. "
                 f"25 questions annotées (sites), 9 (fiches transport) ; recherches exactes réussies : {ok}/{len(ret['exactes'])}.</p>"
                 + tableau(["Corpus"] + noms, [(c, *[f"{ret[k][m]:.2f}" for m in noms]) for c, k in
                                               (("Sites touristiques", "lieux"), ("Fiches transport", "fiches"))]) + image(fig))

    # --- 4. génération et bout en bout
    if chat:
        def moy(rs, k):
            v = [r.get(k) for r in rs if r.get(k) is not None]
            return float(np.mean(v)) if v else None
        modes = [m for m in ("clavier", "voix", "voix corrigée") if any(r["mode"] == m for r in chat)]
        lignes = []
        for m in modes:
            rs = [r for r in chat if r["mode"] == m]
            lignes.append((m, len(rs), pct(np.mean([r["exacte"] for r in rs])), pct(moy(rs, "g_fidelite")),
                           f"{sum(1 for r in rs if r.get('g_lieux_hors_contexte'))} / {len(rs)}",
                           pct(moy(rs, "g_utilisation_contexte")), f"{moy(rs, 'g_pertinence_question') or 0:.2f}"))
        p.append("<h2>4. Génération et test de bout en bout</h2><p>Les 8 questions annotées, tapées au clavier puis dictées "
                 "(transcription de Whisper, voix normale), puis dictées avec la correction des noms de lieux "
                 "(correction_lieux.py). L'écart avec la ligne « clavier » mesure ce que coûte la reconnaissance vocale. "
                 "Taux de résolution = information attendue présente dans la réponse.</p>"
                 + tableau(["Entrée", "Questions", "Résolution", "Fidélité", "Lieu hors contexte", "Contexte repris", "Pertinence"], lignes))
        # Latence détaillée
        cats, fig = [], None
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        etiquettes, bas = [], None
        for m in modes:
            rs = [r for r in chat if r["mode"] == m]
            v = moy(rs, "latence_voix") or 0
            o = moy(rs, "latence_outils") or 0
            llm = (moy(rs, "latence_chatbot") or 0) - o
            cats.append((m, f"{v:.1f} s", f"{o:.2f} s", f"{llm:.1f} s", f"{v + o + llm:.1f} s"))
            etiquettes.append(m)
            ax.barh(m, v, color=VIOLET, label="Whisper" if m == modes[0] else None)
            ax.barh(m, o, left=v, color=SABLE, label="outils et retrieval" if m == modes[0] else None)
            ax.barh(m, llm, left=v + o, color=VERT, label="modèle de langage" if m == modes[0] else None)
        ax.set_xlabel("secondes"); ax.legend(loc="lower right"); ax.set_title("Latence de bout en bout (moyenne)")
        p.append("<h3>Latence de bout en bout</h3>" + tableau(["Entrée", "Whisper", "Outils et retrieval", "Modèle de langage", "Total"], cats)
                 + image(fig))
        p.append("<h3>Détail par question</h3>" + tableau(
            ["Question", "Entrée", "Texte envoyé", "Résolu", "Fidélité", "Total"],
            [(esc(r["question"]), r["mode"], esc(r["message"]) if r["mode"] != "clavier" else "=", "✅" if r["exacte"] else "❌",
              pct(r.get("g_fidelite")), f"{r['latence_chatbot']:.1f} s") for r in chat]))
        p.append("<p class='note'>CSAT (satisfaction) non mesuré : il faut les notes de vrais utilisateurs.</p>")

        # --- 5. XAI
        p.append("<h2 class='saut'>5. Explicabilité (XAI) : quatre réponses</h2>")
        for i, mode in ((0, "clavier"), (5, "clavier"), (4, "clavier"), (3, "voix corrigée")):
            r = next((x for x in chat if x["i"] == i and x["mode"] == mode), None)
            if not r or not r.get("explication") or "xai" not in r["explication"]:
                continue
            ex = r["explication"]
            dec = [(esc(d["outil"]), esc(d["par"]), esc(d["pourquoi"]), esc(d.get("source") or "")) for d in ex["xai"]["decisions"]]
            docs = [(esc(d.get("titre") or d.get("nom") or ""), f"{d.get('score', 0):.3f}" if isinstance(d.get("score"), (int, float)) else "",
                     esc(", ".join((d.get("mots") or [])[:6]))) for d in ex["xai"]["documents"][:5]]
            chif = [(esc(c["chiffre"]), esc(c["source"])) for c in ex["xai"]["chiffres"]]
            rt, g = ex["retrieval"], ex["generation"]
            corr = (ex["xai"].get("corrections_voix") or [])
            p.append(f"<div class='carte'><p><b>Question :</b> {esc(r['question'])}"
                     + (f" <i>(dictée ; transcription corrigée : {esc(', '.join(c['entendu'] + ' → ' + c['corrige'] for c in corr))})</i>" if corr else "")
                     + "</p>"
                     f"<p><b>Réponse :</b> {esc(r['texte'][:600])}{'…' if len(r['texte']) > 600 else ''}</p>"
                     "<p><b>Décisions</b></p>" + tableau(["Outil", "Lancé par", "Pourquoi", "Source"], dec)
                     + ("<p><b>Documents retrouvés</b></p>" + tableau(["Document", "Score", "Mots en commun"], docs) if docs else "")
                     + ("<p><b>Origine des chiffres</b></p>" + tableau(["Chiffre", "Source"], chif) if chif else "")
                     + "<p><b>Métriques de la réponse</b> : "
                     f"documents {rt.get('documents')}, score max {rt.get('score_max')}, recherches exactes réussies {rt.get('recherches_exactes_reussies')}/{rt.get('recherches_exactes')} · "
                     f"fidélité {pct(g.get('fidelite'))}, lieux hors contexte {len(g.get('lieux_hors_contexte') or [])}, "
                     f"contexte repris {pct(g.get('utilisation_contexte'))}, pertinence {g.get('pertinence_question')}</p></div>")

    html = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Test complet du chatbot</title><style>
@page {{ size: A4; margin: 14mm; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; color: #1d1d1b; line-height: 1.4; }}
h1 {{ font-size: 16pt; margin: 0 0 4px; }} h2 {{ font-size: 12.5pt; margin: 18px 0 6px; color: #1F6B50; }} h3 {{ font-size: 11pt; margin: 12px 0 4px; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0; }} th, td {{ border: 1px solid #bbb; padding: 4px 6px; text-align: left; vertical-align: top; }}
th {{ background: #f2efe8; }} tr {{ break-inside: avoid; }} img {{ max-width: 100%; display: block; margin: 6px auto; }}
.note {{ color: #666; font-size: 9pt; }} .carte {{ border: 1px solid #9CD1BC; border-radius: 8px; padding: 8px 10px; margin: 10px 0; break-inside: avoid; }}
.saut {{ break-before: page; }}
</style></head><body><h1>Test complet du chatbot tourisme Tunisie</h1>
<p class="note">Généré le {time.strftime('%d/%m/%Y %H:%M')} par test_complet.py. Modèle de langage : API Gemini (Gemma 4), pas Gemma en local.</p>
{''.join(p)}</body></html>"""
    cible = SORTIE / "rapport_test_complet.html"
    cible.write_text(html, encoding="utf-8")
    print("  écrit", cible)


ETAPES = {"voix": etape_voix, "signes": etape_signes, "retrieval": etape_retrieval, "chatbot": etape_chatbot, "rapport": etape_rapport}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for nom in sys.argv[1:] or list(ETAPES):
        print(f"== {nom}", flush=True)
        ETAPES[nom]()
