"""Mesure de la latence du chatbot : API Gemini, Gemma local sans MTP, Gemma local avec MTP.

Usage (depuis chatbot/) :
    python outils/mesurer_latence.py decodage        # vitesse de génération pure, local avec/sans MTP
    python outils/mesurer_latence.py agent api local # questions complètes (outils compris)

Écrit les résultats dans outils/resultats_latence.md (à joindre au rapport).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

import agent  # noqa: E402  (charge .env et enregistre les outils)

SORTIE = Path(__file__).with_name("resultats_latence.md")
QUESTIONS = [
    "Cite trois plages de Tunisie, en une phrase chacune.",
    "Je suis à Tunis : un itinéraire d'une journée entre Carthage et Sidi Bou Saïd ?",
    "Comment aller de Tunis Marine à La Marsa en transport en commun ?",
]
TEXTE_LONG = ("Explique en français, en environ 200 mots, l'histoire de Carthage, de sa fondation "
              "phénicienne à sa destruction par Rome.")


def ecrire(lignes: list[str]) -> None:
    texte = "\n".join(lignes) + "\n"
    print(texte)
    with SORTIE.open("a", encoding="utf-8") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')}\n\n" + texte)


def decodage() -> None:
    """Même consigne, sans outils : tokens/s de la cible seule puis avec le brouillon MTP."""
    import gemma_local as gl
    corps = {"contents": [{"role": "user", "parts": [{"text": TEXTE_LONG}]}]}
    gl.charger()
    gl.appeler_local({"contents": [{"role": "user", "parts": [{"text": "Bonjour"}]}]})  # échauffement
    lignes = ["| Mode | Tokens | Durée (s) | Tokens/s | Contexte |", "|---|---|---|---|---|"]
    textes = {}
    for mtp in (False, True, False, True):
        gl.MTP = mtp
        reponse = gl.appeler_local(corps)
        textes.setdefault(mtp, reponse["candidates"][0]["content"]["parts"][0].get("text", ""))
        m = gl.MESURES[-1]
        lignes.append(f"| {'avec MTP' if mtp else 'sans MTP'} | {m['jetons']} | {m['secondes']} | "
                      f"{m['jetons_par_s']} | {m['contexte']} |")
    lignes.append("")
    lignes.append(f"Texte identique avec et sans MTP : {'oui' if textes[True] == textes[False] else 'non'}.")
    ecrire([f"### Décodage pur — {gl.MODELE} ({'4 bits' if gl.QUATRE_BITS else 'bf16'}, "
            f"VRAM max {gl.VRAM_MAX})", ""] + lignes)


def questions(moteurs: list[str]) -> None:
    """Questions complètes (boucle agent + outils), temps total et détail des appels au modèle."""
    lignes = ["| Moteur | Question | Durée totale (s) | Appels modèle | Outils (erreurs) | Détail |",
              "|---|---|---|---|---|---|"]
    for nom in moteurs:
        if nom == "api":
            appeler = agent.appeler_gemini
        else:
            import gemma_local as gl
            gl.MTP = nom == "local"
            appeler = gl.appeler_local
        for q in QUESTIONS:
            outils = []
            a = agent.Agent(appeler)
            debut_mesures = (len(agent.MESURES), len(sys.modules["gemma_local"].MESURES) if "gemma_local" in sys.modules else 0)
            debut = time.monotonic()
            try:
                texte = a.repondre(q, lambda n, args, r, e: outils.append((n, e)))
            except Exception as e:  # noqa: BLE001 (on mesure aussi les échecs)
                texte = f"ÉCHEC : {e}"
            duree = time.monotonic() - debut
            if nom == "api":
                detail = "; ".join(agent.MESURES[debut_mesures[0]:])
                appels = sum("réponse en" in d for d in agent.MESURES[debut_mesures[0]:])
            else:
                mesures = sys.modules["gemma_local"].MESURES[debut_mesures[1]:]
                detail = "; ".join(f"{m['jetons']} tok en {m['secondes']} s (contexte {m['contexte']}, "
                                   f"pic VRAM {m.get('pic_vram_go')} Go)" for m in mesures)
                appels = len(mesures)
            erreurs = sum(e for _, e in outils)
            libelle = {"api": "API Gemini", "local": "local + MTP", "local-sans-mtp": "local sans MTP"}[nom]
            lignes.append(f"| {libelle} | {q[:40]}… | {duree:.1f} | {appels} | {len(outils)} ({erreurs}) | {detail} |")
            print(f"--- {libelle} / {q}\n{texte[:300]}\n", flush=True)
    ecrire(["### Questions complètes", ""] + lignes)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("decodage", "agent"):
        sys.exit(__doc__)
    if sys.argv[1] == "decodage":
        decodage()
    else:
        questions(sys.argv[2:] or ["api", "local-sans-mtp", "local"])
