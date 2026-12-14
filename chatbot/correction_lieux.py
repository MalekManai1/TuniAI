"""Correction des noms de lieux dans une question dictée (sortie de Whisper).

Whisper-base connaît mal les toponymes tunisiens : « Sousse » devient « sauce », « Hammamet »
« amamètre », « Sidi Bouzid » « sidibouside ». Le test de bout en bout (test_complet.py) montre que
ces erreurs font perdre la moitié des réponses dictées.

Méthode : chaque groupe de 1 à 5 mots de la transcription est réduit à une clé phonétique simple
(sons du français : « ou » -> u, « eau » -> o, « c » doux -> s, « e » muets retirés, o/u et v/b
confondus…), comparée aux clés des lieux connus (sites, villes de louage, gares SNCFT). Un groupe
n'est remplacé que s'il ressemble assez à un lieu : très fortement, ou assez fortement juste après
une préposition (« à sauce », « de amamètre »). Les mots du domaine mal entendus (« lorage » ->
louage) sont aussi corrigés. Utilisé seulement pour les questions dictées, pas pour le clavier.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache

import rag

# Mots qui précèdent souvent un lieu (« à sauce », « de amamètre ») ; ils coupent aussi les groupes.
PREPOSITIONS = {"a", "à", "de", "du", "des", "vers", "pour", "entre", "et", "pres", "près", "depuis",
                "jusqu", "jusqua", "visiter", "aller", "venir"}
ELISIONS = {"d", "l", "s"}  # « barre d'eau », « s'idi » : permis dans un groupe, pas en tête
# Mots courants jamais remplacés seuls (sinon « métro » -> Mateur, « mois » -> Mahrès).
COURANTS = set("""metro mois jour jours carte cartes tous toutes tout toute barre heure heures ticket tickets sud nord est
ouest plage plages ville villes hotel hotels musee musees prix train trains taxi taxis temps amphitheatre medina
site sites port ile iles parc gare gares station stations aeroport bus voiture mer desert oasis ksar temple grotte
grottes marche centre route matin soir nuit nuits demain semaine saison chambre euros dinar dinars mai juin
juillet aout avril mars fevrier janvier septembre octobre novembre decembre lundi mardi mercredi jeudi vendredi
samedi dimanche la le les sa son ses mon ma mes ton ta tes leur leurs notre votre une un les des cette ce ces elle
il ils elles nous vous moi toi lui eux bon bonne beau belle beaux belles grand grande petit petite vieux vieille
plus moins tres trop peu cher chere chers pas rien quoi que qui quel quelle quels quelles comment combien
ou quand pourquoi dans avec sans chez apres avant pendant entre loin proche calme poisson repas manger dormir
visite visites voir aller faire prendre louer acheter payer partir arriver rester sortir femme homme enfant
enfants famille ami amis groupe personne personnes argent change banque restaurant restaurants cafe the
""".split())
MOTS_DOMAINE = {"louage": "louage", "louages": "louages", "dinars": "dinars", "dinar": "dinar"}
SEUIL_FORT = 0.88      # remplacement sans contexte (groupe de plusieurs mots)
SEUIL_CONTEXTE = 0.75  # juste après une préposition
SEUIL_EXACT = 0.95     # même prononciation : remplacé partout (« Kérouan » -> Kairouan)
SEUIL_DOMAINE = 0.85


def cle(texte: str) -> str:
    """Clé phonétique approximative du français : deux graphies qui se prononcent pareil -> même clé."""
    t = re.sub(r"[^a-z]", "", rag.normaliser(texte))
    for a, b in (("dj", "j"), ("ph", "f"), ("qu", "k"), ("ck", "k"), ("sh", "x"), ("ch", "x"), ("gh", "g"),
                 ("kh", "k"), ("th", "t"), ("h", ""), ("eau", "o"), ("au", "o"), ("ou", "u"), ("oi", "wa"),
                 ("ai", "e"), ("ei", "e"), ("eu", "e"), ("y", "i")):
        t = t.replace(a, b)
    t = re.sub(r"c(?=[ei])", "s", t)
    t = re.sub(r"g(?=[ei])", "j", t)
    t = t.replace("c", "k").replace("z", "s").replace("v", "b").replace("o", "u")
    t = t[:1] + t[1:].replace("e", "")         # e muets ou très ouverts : peu fiables à l'oral
    return re.sub(r"(.)\1+", r"\1", t)          # lettres doublées


def _variantes(nom: str) -> set[str]:
    """« Amphithéâtre d'El Jem » -> aussi « El Jem » ; « Houmt Souk (Djerba) » -> aussi « Djerba »."""
    nom = nom.strip()
    sortie = {re.sub(r"\s*\(.*?\)", "", nom).strip()}
    sortie |= set(re.findall(r"\((.*?)\)", nom))
    m = re.search(r"\b(?:de|du|des|d')\s*(.+)$", nom, re.I)
    if m and len(m.group(1)) > 2:
        sortie.add(m.group(1).strip())
    return {s for s in sortie if s}


@lru_cache(maxsize=1)
def lieux_connus() -> dict[str, str]:
    """clé phonétique -> nom correct, pour tous les lieux du projet."""
    import donnees_transport
    noms = set()
    for l in rag.LIEUX.values():
        noms |= _variantes(l["nom"]) | _variantes(l["ville"])
    for t in donnees_transport.LOUAGES:
        noms |= {t["de"], t["vers"]}
    for h in donnees_transport.HORAIRES:
        noms |= {h["depart"], h["arrivee"]}
    noms |= {"Djerba", "Sidi Bouzid", "El Jem", "Bardo", "Carthage", "La Goulette", "La Marsa", "Gammarth",
             "Tunis-Carthage", "Enfidha", "Monastir", "Tozeur", "Kairouan", "Sousse", "Bizerte", "Hammamet"}
    table = {}
    # Ordre de priorité (le dernier écrit gagne) : villes de louage et gares, puis sites, puis noms usuels.
    prioritaires = {"Djerba", "Sidi Bouzid", "El Jem", "Bardo", "Carthage", "La Goulette", "La Marsa",
                    "Gammarth", "Enfidha", "Monastir", "Tozeur", "Kairouan", "Sousse", "Bizerte", "Hammamet"}
    sites = set()
    for l in rag.LIEUX.values():
        sites |= _variantes(l["nom"]) | _variantes(l["ville"])
    table = {}
    for groupe in (noms - sites - prioritaires, sites - prioritaires, prioritaires):
        for n in sorted(groupe, key=len):
            k = cle(n)
            if len(k) >= 3:
                table[k] = n.title() if n.isupper() else n
    return table


def _meilleur(k: str, table: dict[str, str]) -> tuple[str | None, float]:
    proches = difflib.get_close_matches(k, table, n=1, cutoff=SEUIL_CONTEXTE)
    if not proches:
        return None, 0.0
    return table[proches[0]], difflib.SequenceMatcher(None, k, proches[0]).ratio()


def _deja_juste(norme: str, avant: str, connus: set[str]) -> bool:
    """Le groupe est déjà un lieu connu, ou la fin d'un lieu dont le début précède (« la » + « goulette »)."""
    if norme in connus:
        return True
    avant = avant.rstrip(" '’-")
    return any(c.endswith(" " + norme) and avant.endswith(c[: -len(norme)].rstrip(" '’-")) for c in connus)


def corriger(texte: str) -> tuple[str, list[dict]]:
    """Renvoie (texte corrigé, [{"entendu": …, "corrige": …, "ressemblance": …}])."""
    jetons = list(re.finditer(r"[^\W\d_]+", texte))
    if not jetons:
        return texte, []
    table = lieux_connus()
    connus = {rag.normaliser(n) for n in table.values()}
    candidats = []  # (début, fin, nom, ressemblance, nb de mots)
    for i in range(len(jetons)):
        mot_i = rag.normaliser(jetons[i].group())
        if mot_i in PREPOSITIONS or mot_i in ELISIONS:
            continue
        apres_prep = i > 0 and rag.normaliser(jetons[i - 1].group()) in PREPOSITIONS | ELISIONS
        for j in range(i, min(i + 5, len(jetons))):
            mot_j = rag.normaliser(jetons[j].group())
            if mot_j in PREPOSITIONS or (j > i and texte[jetons[j - 1].end():jetons[j].start()].strip(" '’-")):
                break  # pas de groupe à cheval sur une préposition ou une ponctuation
            if mot_j in ELISIONS:
                continue
            morceau = texte[jetons[i].start():jetons[j].end()]
            norme = rag.normaliser(morceau)
            if _deja_juste(norme, rag.normaliser(texte[:jetons[i].start()]), connus):
                candidats.append((jetons[i].start(), jetons[j].end(), None, 1.0, j - i + 1))
                continue
            un_mot = i == j
            mots = [rag.normaliser(t.group()) for t in jetons[i:j + 1]]
            if all(m in COURANTS or m in ELISIONS for m in mots):
                continue  # « la mer », « mois » : mots courants, pas un lieu mal entendu
            k = cle(morceau)
            if len(k) < 3:
                continue
            nom, r = _meilleur(k, table)
            if not nom:
                continue
            if un_mot and any(re.search(r"\b" + re.escape(norme) + r"\b", c) for c in connus if c != norme):
                continue  # mot juste qui fait partie d'un nom plus long (« amphithéâtre », « médina »)
            if (apres_prep and r >= SEUIL_CONTEXTE) or (not un_mot and r >= SEUIL_FORT) or r >= SEUIL_EXACT:
                candidats.append((jetons[i].start(), jetons[j].end(), nom, r, j - i + 1))
    # Groupes sans chevauchement : la meilleure ressemblance d'abord, puis le plus de mots.
    retenus, pris = [], set()
    for c in sorted(candidats, key=lambda c: (-c[3], -c[4])):
        zone = set(range(c[0], c[1]))
        if zone & pris:
            continue
        pris |= zone
        retenus.append(c)
    # Mots du domaine (« lorage » -> louage), hors des lieux retenus, seulement si un lieu est cité.
    for m in (jetons if candidats else []):
        if m.start() in pris:
            continue
        mot = rag.normaliser(m.group())
        if mot in MOTS_DOMAINE or mot in COURANTS or len(mot) < 4:
            continue
        for juste in MOTS_DOMAINE:
            r = difflib.SequenceMatcher(None, cle(mot), cle(juste)).ratio()
            if r >= SEUIL_DOMAINE:
                retenus.append((m.start(), m.end(), MOTS_DOMAINE[juste], r, 1))
                break
    corrections, sortie = [], texte
    for debut, fin, nom, r, _ in sorted(retenus, key=lambda c: -c[0]):
        if nom is None or rag.normaliser(texte[debut:fin]) == rag.normaliser(nom):
            continue
        # « s'idi boussaïde » -> « Sidi Bou Saïd » : l'élision fait partie du nom entendu.
        m = re.search(r"\b([^\W\d_])['’]\s*$", texte[:debut])
        if m and nom[:1].lower() == m.group(1).lower():
            debut = m.start(1)
        sortie = sortie[:debut] + nom + sortie[fin:]
        corrections.append({"entendu": texte[debut:fin], "corrige": nom, "ressemblance": round(r, 2)})
    return sortie, corrections[::-1]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for phrase in sys.argv[1:]:
        print(corriger(phrase))
