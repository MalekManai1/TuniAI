"""Convertit les poids du CNN de SignFrame AI (PyTorch .pth) en JSON lisible par la page web.

Source du modèle : https://github.com/tayyabastack/signframe-ai (Tayyaba Ilyas), fichier
models/feedback_candidate.pth. Le dépôt n'a pas de licence : modèle cité, usage pédagogique.

PyTorch n'est pas nécessaire : un .pth est une archive zip contenant un pickle et les
tableaux bruts. On dépickle avec une liste blanche stricte (aucun code arbitraire exécuté).

Usage :  python -I outils/convertir_signframe.py chemin/feedback_candidate.pth
Écrit chatbot/signes_cnn.json et affiche les sorties de référence pour le test de la page.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

SORTIE = Path(__file__).resolve().parent.parent / "signes_cnn.json"
LETTRES = "".join(chr(65 + i) for i in range(26) if i not in (9, 25))  # sans J ni Z
FORMES = {
    "features.0.weight": (32, 1, 3, 3), "features.0.bias": (32,),
    "features.3.weight": (64, 32, 3, 3), "features.3.bias": (64,),
    "classifier.1.weight": (128, 3136), "classifier.1.bias": (128,),
    "classifier.4.weight": (24, 128), "classifier.4.bias": (24,),
}


def _reconstruire_tenseur(stockage, decalage, taille, pas, *_):
    taille = tuple(taille)
    attendu = tuple(int(np.prod(taille[i + 1:])) for i in range(len(taille)))
    if tuple(pas) != attendu:
        raise ValueError(f"tenseur non contigu : {taille} {pas}")
    return stockage[decalage:decalage + int(np.prod(taille))].reshape(taille)


class _Stockage:  # marqueur pour torch.FloatStorage
    pass


def charger_pth(chemin: str) -> dict[str, np.ndarray]:
    archive = zipfile.ZipFile(chemin)
    racine = archive.namelist()[0].split("/")[0]

    class Depickleur(pickle.Unpickler):
        def find_class(self, module, nom):
            autorises = {("collections", "OrderedDict"): OrderedDict,
                         ("torch._utils", "_rebuild_tensor_v2"): _reconstruire_tenseur,
                         ("torch", "FloatStorage"): _Stockage}
            if (module, nom) not in autorises:
                raise pickle.UnpicklingError(f"objet refusé : {module}.{nom}")
            return autorises[(module, nom)]

        def persistent_load(self, pid):
            genre, type_stockage, cle, _lieu, _nb = pid
            if genre != "storage" or type_stockage is not _Stockage:
                raise pickle.UnpicklingError(f"stockage refusé : {pid}")
            return np.frombuffer(archive.read(f"{racine}/data/{cle}"), dtype="<f4")

    etat = Depickleur(io.BytesIO(archive.read(f"{racine}/data.pkl"))).load()
    if isinstance(etat, dict) and "model_state_dict" in etat:
        etat = etat["model_state_dict"]
    for nom, forme in FORMES.items():
        if etat[nom].shape != forme:
            raise ValueError(f"{nom} : forme {etat[nom].shape}, attendu {forme}")
    return {nom: np.asarray(etat[nom], dtype=np.float32) for nom in FORMES}


def _conv_relu_pool(x, w, b):
    """x (C, H, W), w (S, C, 3, 3) : convolution padding 1, ReLU, max-pooling 2×2."""
    _, h, l = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    y = np.zeros((w.shape[0], h, l), dtype=np.float32) + b[:, None, None]
    for dy in range(3):
        for dx in range(3):
            y += np.einsum("sc,chw->shw", w[:, :, dy, dx], xp[:, dy:dy + h, dx:dx + l])
    y = np.maximum(y, 0)
    return y.reshape(y.shape[0], h // 2, 2, l // 2, 2).max(axis=(2, 4))


def predire(poids, image28):
    x = _conv_relu_pool(image28.reshape(1, 28, 28).astype(np.float32), poids["features.0.weight"], poids["features.0.bias"])
    x = _conv_relu_pool(x, poids["features.3.weight"], poids["features.3.bias"]).reshape(-1)
    x = np.maximum(poids["classifier.1.weight"] @ x + poids["classifier.1.bias"], 0)
    z = poids["classifier.4.weight"] @ x + poids["classifier.4.bias"]
    e = np.exp(z - z.max())
    return e / e.sum()


def entree_test(k: int) -> np.ndarray:
    """Entrée déterministe, recalculable à l'identique en JavaScript."""
    return np.array([((i * 37 + k * 101) % 256) / 255 for i in range(784)], dtype=np.float32)


def main() -> None:
    poids = charger_pth(sys.argv[1])
    SORTIE.write_text(json.dumps({
        "source": "SignFrame AI, Tayyaba Ilyas, https://github.com/tayyabastack/signframe-ai (feedback_candidate.pth)",
        "lettres": LETTRES,
        "couches": {nom: {"forme": list(t.shape), "donnees": base64.b64encode(t.astype("<f4").tobytes()).decode()}
                    for nom, t in poids.items()},
    }), encoding="utf-8")
    print(f"Écrit {SORTIE} ({SORTIE.stat().st_size // 1024} Ko)")
    for k in range(3):
        p = predire(poids, entree_test(k))
        print(f"référence {k} : {LETTRES[p.argmax()]} {p.max():.6f} somme={p.sum():.4f} "
              f"premières={[round(float(v), 6) for v in p[:4]]}")


if __name__ == "__main__":
    main()
