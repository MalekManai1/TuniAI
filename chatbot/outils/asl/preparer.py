"""Prépare les données du modèle de langue des signes (ASL) : téléchargement puis points du corps.

Jeu : https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset
(108 618 vidéos, 2 207 mots ; `load_dataset` n'en lit que 47, sans étiquettes : on passe par le CSV.)
On ne garde que les 26 lettres et un vocabulaire de voyage.

Usage :  python preparer.py telecharger DOSSIER     (asl.csv et tree.json doivent y être)
         python preparer.py extraire DOSSIER        (hand.task et pose.task doivent y être)

Les vidéos ne servent qu'à extraire les points MediaPipe (points.npz) : seuls ces points entraînent
le modèle, et le navigateur calculera exactement les mêmes.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

JEU = "https://huggingface.co/datasets/ZahidYasinMittha/American-Sign-Language-Dataset/resolve/main/"
LETTRES = list("abcdefghijklmnopqrstuvwxyz")
MOTS = """hello|thankyou|please|yes|no|help|want|need|where|when|how|what|who|hotel|restaurant|beach|desert
mountain|museum|city|travel|trip|visit|vacation|train|bus|car|airplane|boat|money|cheap|expensive|price|eat|drink
water|coffee|family|friend|child|children|today|tomorrow|week|weekend|day|night|month|walk|swim|history|culture
ticket|go|like|one|two|three|four|sun|ocean|room|bed|sleep|bathroom|passport|shop|good|bad|sorry|warm|hot|cold
summer|winter|camping|camel|old|quiet|relax|island|forest|north|south|east|west|arrive|leave|cancel|plan
doctor|hospital|policeman|medicine|me|you|my""".replace("\n", "|").split("|")
IMAGES = 32  # images gardées par vidéo (échantillonnage régulier de la partie où l'on signe)
POSE = [0, 11, 12, 13, 14, 15, 16]  # nez, épaules, coudes, poignets


def selection(dossier: Path) -> list[dict]:
    """Vidéos retenues, sans copies exactes (même empreinte)."""
    import csv
    arbre = json.loads((dossier / "tree.json").read_text(encoding="utf-8"))
    chemins = {c.split("/")[-1]: c for c in arbre}
    par_mot = collections.defaultdict(list)
    with open(dossier / "asl.csv", encoding="utf-8-sig") as f:
        for ligne in csv.DictReader(f):
            par_mot[ligne["word"].strip().lower()].append(ligne["videos"])
    vues, retenues, conflits = {}, [], set()
    for classe in LETTRES + MOTS:
        for nom in par_mot.get(classe, []):
            if nom not in chemins:
                continue
            taille, empreinte = arbre[chemins[nom]]
            if empreinte in vues:
                if vues[empreinte] != classe:
                    conflits.add(empreinte)  # même vidéo sous deux mots : étiquette douteuse
                continue
            vues[empreinte] = classe
            retenues.append({"classe": classe, "chemin": chemins[nom], "empreinte": empreinte, "taille": taille})
    return [r for r in retenues if r["empreinte"] not in conflits and r["taille"] < 8_000_000]


def telecharger(dossier: Path) -> None:
    videos = selection(dossier)
    cible = dossier / "videos"
    cible.mkdir(exist_ok=True)
    print(len(videos), "vidéos,", round(sum(v["taille"] for v in videos) / 1e9, 2), "Go,",
          len({v["classe"] for v in videos}), "classes", flush=True)

    def une(v):
        sortie = cible / (v["empreinte"][:24] + ".mp4")
        if sortie.exists() and sortie.stat().st_size == v["taille"]:
            return True
        for essai in range(6):
            try:
                requete = urllib.request.Request(JEU + quote(v["chemin"]), headers={"User-Agent": "asl-prep/1.0"})
                with urllib.request.urlopen(requete, timeout=60) as r:
                    donnees = r.read()
                if len(donnees) == v["taille"]:
                    sortie.write_bytes(donnees)
                    return True
            except urllib.error.HTTPError as e:
                if e.code == 429:  # limite du service : on attend franchement
                    time.sleep(int(e.headers.get("Retry-After") or 60))
                    continue
            except OSError:
                pass
            time.sleep(2 * (essai + 1))
        return False

    with ThreadPoolExecutor(8) as ex:
        ok = 0
        for i, r in enumerate(ex.map(une, videos), 1):
            ok += r
            if i % 250 == 0:
                print(f"{i}/{len(videos)} ({i - ok} échecs)", flush=True)
    print("terminé", ok, "/", len(videos), flush=True)


def points_video(args):
    """Points d'une vidéo : mains (T,2,21,3) rangées gauche/droite, buste (T,7,2), NaN si absent."""
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    chemin, dossier = args
    try:
        cap = cv2.VideoCapture(chemin)
        images = []
        while len(images) < 300:
            ok, im = cap.read()
            if not ok:
                break
            images.append(im)
        cap.release()
        if len(images) < 6:
            return None
        if len(images) > 90:
            images = [images[i] for i in np.linspace(0, len(images) - 1, 90).astype(int)]
        options = lambda f: BaseOptions(model_asset_buffer=(Path(dossier) / f).read_bytes())  # noqa: E731
        mains = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=options("hand.task"), running_mode=vision.RunningMode.VIDEO, num_hands=2))
        pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=options("pose.task"), running_mode=vision.RunningMode.VIDEO))
        M = np.full((len(images), 2, 21, 3), np.nan, np.float32)
        P = np.full((len(images), len(POSE), 2), np.nan, np.float32)
        for t, im in enumerate(images):
            h, l = im.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy())
            rp = pose.detect_for_video(img, t * 33)
            if rp.pose_landmarks:
                P[t] = [[rp.pose_landmarks[0][i].x * l, rp.pose_landmarks[0][i].y * h] for i in POSE]
            rm = mains.detect_for_video(img, t * 33)
            ms = [np.array([[p.x * l, p.y * h, p.z * l] for p in m]) for m in rm.hand_landmarks]
            # Gauche/droite d'après les poignets du buste (indépendant du miroir).
            if ms and not np.isnan(P[t]).any():
                d = [[np.linalg.norm(m[0, :2] - P[t][5 + c]) for c in (0, 1)] for m in ms]
                if len(ms) == 1:
                    M[t, int(np.argmin(d[0]))] = ms[0]
                else:
                    ordre = (0, 1) if d[0][0] + d[1][1] <= d[0][1] + d[1][0] else (1, 0)
                    M[t, ordre[0]], M[t, ordre[1]] = ms[0], ms[1]
        mains.close(); pose.close()
        visibles = np.where(~np.isnan(M[:, :, 0, 0]).all(axis=1))[0]
        if len(visibles) < 4:
            return None
        a, b = visibles[0], visibles[-1]
        idx = np.linspace(a, b, IMAGES).round().astype(int)
        return M[idx], P[idx]
    except Exception as e:  # noqa: BLE001  (vidéo illisible : on l'écarte)
        return None


def extraire(dossier: Path) -> None:
    import numpy as np
    videos = [v for v in selection(dossier) if (dossier / "videos" / (v["empreinte"][:24] + ".mp4")).exists()]
    mains, buste, classes, empreintes, sources = [], [], [], [], []
    taches = [(str(dossier / "videos" / (v["empreinte"][:24] + ".mp4")), str(dossier)) for v in videos]
    debut = time.time()
    with ProcessPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as ex:
        for i, (v, r) in enumerate(zip(videos, ex.map(points_video, taches, chunksize=4)), 1):
            if r is not None:
                mains.append(r[0]); buste.append(r[1]); classes.append(v["classe"])
                empreintes.append(v["empreinte"]); sources.append(v["chemin"].split("/")[-1])
            if i % 200 == 0:
                print(f"{i}/{len(videos)} gardées {len(mains)} ({time.time() - debut:.0f} s)", flush=True)
    np.savez_compressed(dossier / "points.npz", mains=np.array(mains), buste=np.array(buste), classes=np.array(classes),
                        empreintes=np.array(empreintes), sources=np.array(sources))
    print("terminé :", len(mains), "séquences", flush=True)


if __name__ == "__main__":
    {"telecharger": telecharger, "extraire": extraire}[sys.argv[1]](Path(sys.argv[2]))
