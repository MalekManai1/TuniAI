"""Entraîne le modèle ASL (lettres + mots de voyage) sur les points extraits par preparer.py.

Usage :  python entrainer.py DOSSIER   -> chatbot/asl_modele.json + resultats_asl.md
         python entrainer.py DOSSIER essai   (peu d'époques, rien n'est écrit)

Protocole : copies exactes déjà retirées ; fichiers « _aug_ » écartés (copies tournées à 90° ou 180°
d'autres vidéos : elles faussent l'apprentissage et le score) ; quasi-copies regroupées, un groupe va
d'un seul côté. Validation croisée à 5 blocs, nombre d'époques fixe (aucun choix fait sur le test),
puis modèle final appris sur toutes les vidéos.
Second test « autre provenance » : entraînement sur une seule source, test sur les autres.
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ICI = Path(__file__).resolve().parent
SORTIE = ICI.parent.parent / "asl_modele.json"
GRAINE = 7
APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ caractéristiques (= index.html)
def caracteristiques(mains, buste):
    """(N,T,2,21,3) + (N,T,7,2), NaN si absent -> (N,T,226). Même calcul que caracteristiquesASL()."""
    epaules = buste[:, :, 1:3]
    centre = np.nanmedian(epaules.mean(2), axis=1)[:, None, None]          # (N,1,1,2)
    echelle = np.nanmedian(np.linalg.norm(epaules[:, :, 0] - epaules[:, :, 1], axis=-1), axis=1)
    echelle = np.maximum(echelle, 1e-3)[:, None, None, None]
    parts = []
    for c in (0, 1):
        m = mains[:, :, c]
        presente = ~np.isnan(m[:, :, 0, 0])
        globale = (m[..., :2] - centre) / echelle
        taille = np.maximum(np.linalg.norm(m[:, :, 9, :2] - m[:, :, 0, :2], axis=-1), 1e-3)[..., None, None]
        locale = (m - m[:, :, :1]) / taille
        parts += [globale.reshape(*m.shape[:2], 42), locale.reshape(*m.shape[:2], 63), presente[..., None]]
    parts.append(((buste - centre) / echelle).reshape(*buste.shape[:2], 14))
    return np.clip(np.nan_to_num(np.concatenate(parts, -1).astype(np.float32)), -6, 6)


def augmenter(mains, buste, alea):
    """Une variante aléatoire : miroir, rotation, échelle, bruit, rythme, images ou main perdues."""
    m, b = mains.copy(), buste.copy()
    T = len(m)
    largeur = np.nanmedian(np.linalg.norm(b[:, 1] - b[:, 2], axis=-1))
    if not np.isfinite(largeur):
        largeur = 100.0
    if alea.random() < .5:  # miroir : signeur gaucher ou webcam retournée
        m, b = m[:, ::-1].copy(), b[:, [0, 2, 1, 4, 3, 6, 5]].copy()
        m[..., 0] *= -1; b[..., 0] *= -1
    if alea.random() < .8:
        t = np.clip(np.linspace(0, 1, T) ** np.exp(alea.normal(0, .25)) * alea.uniform(.85, 1.1) + alea.uniform(-.1, .1), 0, 1)
        i = (t * (T - 1)).round().astype(int)
        m, b = m[i], b[i]
    a = alea.normal(0, .12)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32) * np.exp(alea.normal(0, .08))
    m[..., :2] = m[..., :2] @ R.T; b = b @ R.T
    m[..., :2] += alea.normal(0, .06, 2) * largeur   # mains décalées par rapport au buste
    m += alea.normal(0, .008, m.shape) * largeur
    b += alea.normal(0, .01, b.shape) * largeur
    m[alea.random(T) < .08] = np.nan
    if alea.random() < .1:
        m[:, alea.integers(2)] = np.nan
    return m.astype(np.float32), b.astype(np.float32)


# ------------------------------------------------------------------ modèle (refait en JavaScript)
class Bloc(nn.Module):
    def __init__(self, d, dilatation):
        super().__init__()
        self.conv = nn.Conv1d(d, d, 5, padding=2 * dilatation, dilation=dilatation, bias=False)
        self.norme = nn.BatchNorm1d(d)
        self.perte = nn.Dropout(.2)

    def forward(self, x):
        return x + self.perte(torch.relu(self.norme(self.conv(x))))


class Modele(nn.Module):
    def __init__(self, entree, classes, d=160):
        super().__init__()
        self.entree = nn.Conv1d(entree, d, 1, bias=False)
        self.norme = nn.BatchNorm1d(d)
        self.blocs = nn.ModuleList([Bloc(d, k) for k in (1, 2, 4)])
        self.perte = nn.Dropout(.4)
        self.sortie = nn.Linear(2 * d, classes)

    def forward(self, x):  # (N,T,F)
        x = torch.relu(self.norme(self.entree(x.transpose(1, 2))))
        for b in self.blocs:
            x = b(x)
        return self.sortie(self.perte(torch.cat([x.mean(2), x.amax(2)], 1)))


def entrainer(M, B, y, tr, nb, epoques):
    torch.manual_seed(GRAINE)
    alea = np.random.default_rng(GRAINE)
    net = Modele(226, nb).to(APPAREIL)
    compte = np.bincount(y[tr], minlength=nb)
    # Classes rares (les lettres) vues plusieurs fois par époque, avec des variations différentes.
    tr = np.repeat(tr, np.clip(np.ceil(30 / np.maximum(compte[y[tr]], 1)), 1, 4).astype(int))
    lot = 64
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epoques * (len(tr) // lot + 1))
    perte = nn.CrossEntropyLoss(label_smoothing=.1)
    for ep in range(epoques):
        net.train()
        ordre = alea.permutation(tr)
        paires = [augmenter(M[i], B[i], alea) for i in ordre]
        X = torch.tensor(caracteristiques(np.stack([p[0] for p in paires]), np.stack([p[1] for p in paires]))).to(APPAREIL)
        Y = torch.tensor(y[ordre]).to(APPAREIL)
        for k in range(0, len(ordre), lot):
            opt.zero_grad()
            if len(X[k:k + lot]) > 1:
                perte(net(X[k:k + lot]), Y[k:k + lot]).backward()
                opt.step()
            plan.step()
    return net.eval()


def scores(z, y, masques):
    r = {}
    for nom, classes in masques.items():
        s = np.isin(y, classes)
        zz = np.full_like(z[s], -1e9); zz[:, classes] = z[s][:, classes]
        rang = np.argsort(-zz, 1)
        v = y[s]
        r[nom] = {"n": int(s.sum()), "top1": float((rang[:, 0] == v).mean()),
                  "top3": float((rang[:, :3] == v[:, None]).any(1).mean()),
                  "macro": float(np.mean([(rang[v == c, 0] == c).mean() for c in np.unique(v)]))}
    return r


def predire(net, M, B, idx):
    with torch.no_grad():
        return net(torch.tensor(caracteristiques(M[idx], B[idx])).to(APPAREIL)).cpu().numpy()


def groupes(X, y):
    """Regroupe les quasi-copies (même classe, séquences presque identiques)."""
    parent = list(range(len(y)))

    def racine(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        F = X[idx].reshape(len(idx), -1)
        for a in range(len(idx)):
            d = np.abs(F[a + 1:] - F[a]).mean(1)
            for k in np.where(d < .06)[0]:
                parent[racine(idx[a + 1 + k])] = racine(idx[a])
    return np.array([racine(i) for i in range(len(y))])


def provenance(nom):
    if re.match(r"^\d{8,}-", nom):
        return "A"
    return "B"  # vidéos « mot_7 », « mot_video_2 », dictionnaires en ligne


def exporter(net, classes, masques, fichier, resultats):
    def fusion(conv, norme):
        g = norme.weight / torch.sqrt(norme.running_var + norme.eps)
        return conv.weight * g[:, None, None], norme.bias - norme.running_mean * g
    couches = {}
    couches["entree.w"], couches["entree.b"] = fusion(net.entree, net.norme)
    for i, b in enumerate(net.blocs):
        couches[f"bloc{i}.w"], couches[f"bloc{i}.b"] = fusion(b.conv, b.norme)
    couches["sortie.w"], couches["sortie.b"] = net.sortie.weight, net.sortie.bias
    # Références pour vérifier la version JavaScript (entrée déterministe).
    x = torch.tensor([[((t * 31 + f * 17) % 97) / 48 - 1 for f in range(226)] for t in range(32)], dtype=torch.float32)
    with torch.no_grad():
        p = torch.softmax(net(x[None].to(APPAREIL)), 1)[0].cpu().numpy()
    fichier.write_text(json.dumps({
        "source": "ZahidYasinMittha/American-Sign-Language-Dataset (Hugging Face) ; points MediaPipe",
        "classes": classes, "lettres": masques["lettres"], "mots": masques["mots"], "images": 32, "dilatations": [1, 2, 4],
        "resultats": resultats, "reference": {"classe": int(p.argmax()), "proba": float(p.max())},
        "couches": {n: {"forme": list(t.shape), "donnees": base64.b64encode(
            t.detach().cpu().numpy().astype("<f4").tobytes()).decode()} for n, t in couches.items()}}), encoding="utf-8")
    print("écrit", fichier, fichier.stat().st_size // 1024, "Ko", "référence", classes[int(p.argmax())], float(p.max()))


def main():
    dossier, essai = Path(sys.argv[1]), len(sys.argv) > 2
    d = np.load(dossier / "points.npz")
    M, B, noms, sources = d["mains"], d["buste"], d["classes"], d["sources"]
    garde = (np.isfinite(B[:, :, 1:3]).all((2, 3)).mean(1) > .5) & np.array(["_aug_" not in n and "_aw" not in n for n in sources])
    garde &= ~np.array([bool(re.search(r"_[a-z]_.{3}_\d+\.mp4$", n)) for n in sources])
    M, B, noms, sources = M[garde], B[garde], noms[garde], sources[garde]
    classes, compte = np.unique(noms, return_counts=True)
    classes = [str(c) for c, n in zip(classes, compte) if n >= 5]
    garde = np.isin(noms, classes)
    M, B, noms, sources = M[garde], B[garde], noms[garde], sources[garde]
    y = np.array([classes.index(n) for n in noms])
    masques = {"lettres": [i for i, c in enumerate(classes) if len(c) == 1],
               "mots": [i for i, c in enumerate(classes) if len(c) > 1]}
    masques_eval = {**masques, "tout": list(range(len(classes)))}
    X = caracteristiques(M, B)
    g = groupes(X, y)
    print(len(y), "séquences", len(classes), "classes,", len(y) - len(np.unique(g)), "quasi-copies regroupées", flush=True)
    alea = np.random.default_rng(GRAINE)
    bloc = np.zeros(len(y), int)
    for c in range(len(classes)):
        for k, gid in enumerate(alea.permutation(np.unique(g[y == c]))):
            bloc[(g == gid) & (y == c)] = (k + c) % 5
    epoques = 4 if essai else 100
    z = np.zeros((len(y), len(classes)), np.float32)
    for k in range(5):
        te = np.where(bloc == k)[0]
        z[te] = predire(entrainer(M, B, y, np.where(bloc != k)[0], len(classes), epoques), M, B, te)
        print("bloc", k, scores(z[te], y[te], masques_eval), flush=True)
    res = scores(z, y, masques_eval)
    print("VALIDATION CROISÉE", json.dumps(res, indent=1), flush=True)
    # Autre provenance : on apprend sur A (une seule collecte), on teste sur B, mots seulement.
    prov = np.array([provenance(s) for s in sources])
    mots = np.isin(y, masques["mots"])
    a = np.where(mots & (prov == "A"))[0]; b = np.where(mots & (prov == "B"))[0]
    # B : seulement les mots vus dans A (sinon réussite impossible) et sans quasi-copie d'une vidéo de A.
    dansA = [c for c in masques["mots"] if (y[a] == c).sum() >= 8]
    a = a[np.isin(y[a], dansA)]
    b = b[np.isin(y[b], dansA) & ~np.isin(g[b], g[a])]
    croise = scores(predire(entrainer(M, B, y, a, len(classes), epoques), M, B, b), y[b], {"mots": dansA})["mots"]
    croise["classes"] = len(dansA)
    print("AUTRE PROVENANCE (mots)", croise, flush=True)
    pred = np.array([max(masques["lettres"] if y[i] in masques["lettres"] else masques["mots"], key=lambda c: z[i, c])
                     for i in range(len(y))])
    par_classe = {classes[c]: float((pred[y == c] == c).mean()) for c in range(len(classes))}
    faibles = sorted(par_classe.items(), key=lambda t: t[1])[:20]
    print("plus faibles", faibles)
    if essai:
        return
    net = entrainer(M, B, y, np.arange(len(y)), len(classes), epoques)
    resultats = {"validation_croisee": res, "autre_provenance_mots": croise, "sequences": len(y), "par_classe": par_classe}
    exporter(net, classes, masques, SORTIE, resultats)
    l = ["# Modèle ASL : résultats", "", f"{len(y)} séquences, {len(classes)} classes ({len(masques['lettres'])} lettres, "
         f"{len(masques['mots'])} mots). Validation croisée à 5 blocs ; modèle livré appris sur toutes les séquences.",
         "", "| Test | n | Top 1 | Top 3 | Moyenne par classe |", "|---|---|---|---|---|"]
    for nom, r in list(res.items()) + ([("mots, autre provenance", croise)] if croise else []):
        l.append(f"| {nom} | {r['n']} | {r['top1']:.1%} | {r['top3']:.1%} | {r['macro']:.1%} |")
    l += ["", "Classes les moins bien reconnues : " + ", ".join(f"{c} ({v:.0%})" for c, v in faibles) + ".", "",
          "Les signeurs ne sont pas identifiés dans le jeu : une même personne peut être dans l'entraînement et le test, "
          "ce qui rend le premier score optimiste. « Autre provenance » est l'estimation prudente."]
    (ICI / "resultats_asl.md").write_text("\n".join(l) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
