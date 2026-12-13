# Hékaya TN v3 — Rapport sur les métriques

**Modèle 1 : retrieval (photo + GPS → id) · Modèle 2 : génération (description FR/EN + prompt vidéo)**

> Ce document explique **comment** chaque chiffre est produit, pas seulement sa
> valeur. Il répond à une question simple : *avec quel procédé évalue-t-on les
> deux modèles ?* Toutes les métriques sont calculées par code, sur des données
> réelles, avec `n` et `n_ids` publiés. Aucun chiffre n'est estimé.

---

## 1. Principe commun

Les deux modèles ne se mesurent pas de la même façon :

| Modèle | Type de tâche | Famille de métriques |
|---|---|---|
| **1 — Retrieval** | classer 578 monuments pour une photo | métriques de **classement** (top-k, recall, MRR, nDCG, mAP, IC bootstrap) |
| **2 — Génération** | produire un texte conforme au CSV | **grille binaire pondérée** (rubric) + audit d'invention + couverture |

Règles valables pour les deux :

1. **Tout est déterministe et reproductible** : pas de notation humaine, pas de
   juge LLM. Les mêmes entrées donnent les mêmes scores.
2. **La vérité vient du CSV ou du manifest**, jamais d'une supposition.
3. **On publie toujours l'incertitude ou la couverture** : IC 95 % pour le
   retrieval, `n` / `n_ids` pour la génération.
4. **v1 et v3 passent dans la même grille** : le gain mesure le levier ajouté,
   pas un changement de barème.

---

## 2. Protocole commun (modèle 1)

| Élément | Valeur |
|---|---|
| Catalogue | **578 ids** |
| Photos listées | 1 125 → **1 091** après dédup (md5 puis dHash ≤ 6) |
| Split **par id** (jamais par photo) | **205 train / 23 val / 39 test** |
| Photos train / val / test | **785 / 124 / 182** |
| Galerie servie (plafond 7 photos/id) | **1 070 photos / 267 ids** |
| Photos géotaguées dans la galerie | **76 / 30 ids** (96 dans le bundle) |
| Test *unseen* réellement évalué | **178 photos / 39 ids** (4 perdues par le plafond) |
| Seen LOO évalué | **841 photos / 177 ids** |

- **Requête** = une photo. **Vérité** = l'id du monument.
- **Leave-one-out strict** : la photo requête est retirée de la galerie **et** de
  ses propres centres GPS avant de scorer.
- **Position d'évaluation** : jamais le GPS réel de la photo requête ; on
  simule une position à **50 m** autour d'un centre LOO (`sample_positions`).
- **Sélection du checkpoint** sur la **validation** uniquement ; le test ne
  participe ni à l'entraînement ni au réglage.

---

## 3. Modèle 1 — métriques de retrieval

### 3.1 Définitions et formules

Pour `N` requêtes, `rank_i` = rang du vrai id pour la requête `i`.

| Métrique | Définition | Formule | Ce qu'elle prouve | Ce qu'elle ne dit pas |
|---|---|---|---|---|
| `top-1` | le vrai id est 1er | `1/N · Σ 1[rank_i = 1]` | exactitude stricte | rien sur les candidats suivants |
| `top-5`, `top-10` | vrai id dans les 5 / 10 premiers | `1/N · Σ 1[rank_i ≤ k]` | qualité de la short-list | pas la position exacte |
| `recall@20` | vrai id dans les 20 premiers | `1/N · Σ 1[rank_i ≤ 20]` | **objectif d'entraînement** ; le RAG tranche ensuite | ne dit pas si le 1er est bon |
| `MRR` | moyenne de l'inverse du rang | `1/N · Σ 1/rank_i` | récompense le classement fin | sensible aux extrêmes |
| `nDCG@10` | gain gradué : 2 = id vrai, 1 = id du **même site** | `DCG@10 / IDCG@10` | cohérence archéologique | dépend de la définition du « même site » |
| `mAP-site` | tous les ids du même site sont pertinents | moyenne des précisions moyennes | cohérence à l'échelle du site | dilue l'id exact |
| `macro top-1` | top-1 moyenné **par id** | `1/|I| · Σ_id top1_id` | neutralise les ids à beaucoup de photos | peut masquer un échec minoritaire |
| `IC 95 %` | bootstrap **par id**, 1 000 tirages | percentiles 2,5 / 97,5 | incertitude | suppose les ids échangeables |

**Micro vs macro.** Micro = moyenne sur les photos (un id à 50 photos pèse 50×).
Macro = moyenne par id (chaque monument pèse 1). Toujours lire les deux : un
écart fort signale un déséquilibre du catalogue.

**Bootstrap par id.** On retire avec remise des **ids** (pas des photos), on
recalcule la métrique 1 000 fois, et on prend les percentiles 2,5 % et 97,5 %.
C'est la seule façon honnête de donner un intervalle quand le test ne contient
que 39 ids.

### 3.2 Régimes et modes

| Régime | Requêtes | Sens |
|---|---|---|
| `unseen (test)` | 178 photos / 39 ids | monuments **jamais vus** → généralisation |
| `seen (LOO)` | 841 photos / 177 ids | monuments vus, photo retirée → reconnaissance |
| `gps réel` | 76 photos / 30 ids | position **réellement mesurée** (10 photos / 4 ids en unseen) |
| `bruit GPS` | test unseen | 5 m → 1 km de bruit ajouté |

| Mode | Ce qu'il lit | Statut |
|---|---|---|
| `image seul` | image | plancher de comparaison |
| `image+GPS` | image + position | **produit** (`use_meta=False`) |
| `image+GPS+métadonnées` | + nom de fichier (BM25, ancrage) | **ingestion seulement** |

### 3.3 Résultats de référence — test unseen (n = 178 / 39 ids)

| Modèle | Mode | top-1 | top-5 | top-10 | recall@20 | MRR | nDCG@10 | mAP-site | macro | IC 95 % top-1 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| zero-shot | image seul | 0,163 | 0,478 | 0,792 | 0,854 | 0,329 | 0,797 | 0,301 | 0,152 | [0,084 ; 0,249] |
| zero-shot | image+GPS | 0,588 | 0,884 | 0,927 | 0,987 | 0,729 | 1,000 | 0,667 | 0,610 | [0,489 ; 0,723] |
| zero-shot | + métadonnées | 0,650 | 0,910 | 0,964 | 0,996 | 0,768 | 0,997 | 0,663 | 0,663 | [0,542 ; 0,765] |
| fine-tuné | image seul | 0,180 | 0,483 | 0,798 | 0,843 | 0,337 | 0,797 | 0,303 | 0,172 | [0,095 ; 0,276] |
| **fine-tuné** | **image+GPS** (produit) | **0,582** | **0,878** | **0,921** | **0,989** | **0,721** | **1,000** | **0,667** | **0,599** | **[0,477 ; 0,710]** |
| fine-tuné | + métadonnées (ingestion) | 0,646 | 0,904 | 0,963 | 0,996 | 0,764 | 0,997 | 0,664 | 0,653 | [0,526 ; 0,757] |

**Lecture.** Le `zero-shot + GPS` (0,588) dépasse le fine-tuné + GPS (0,582) :
les IC se recouvrent, le GPS porte l'essentiel du signal. Le fine-tuning reste
utile pour le ranking fin et l'ingestion. La métadonnée ajoute ~6 points de
top-1, mais elle est **interdite en produit** (elle lit le nom du fichier).

### 3.4 Autres régimes

| Régime | n / ids | top-1 | top-5 | recall@20 | MRR |
|---|---|--:|--:|--:|--:|
| Seen LOO, fine-tuné + GPS | 841 / 177 | 0,759 | 0,946 | 0,994 | 0,843 |
| GPS réel (tous), fine-tuné + GPS | 76 / 30 | 0,592 | 0,868 | 0,987 | 0,713 |
| GPS réel *unseen* | 10 / 4 | 0,200 | 0,700 | **1,000** | 0,441 |
| GPS réel *seen* | 66 / 26 | 0,652 | 0,894 | 0,985 | 0,754 |

**Attention.** `gps réel unseen` = 10 photos / 4 ids : un seul échec pèse
10 points de top-1. Le **recall@20 = 1,000** est la lecture utile — le bon id
est toujours dans la short-list.

### 3.5 Robustesse au bruit GPS (test unseen, fine-tuné + GPS)

| Bruit ajouté | top-1 | recall@20 | MRR | nDCG@10 |
|---|--:|--:|--:|--:|
| 5 m | 0,609 | 0,989 | 0,740 | 1,000 |
| 10 m | 0,603 | 0,993 | 0,737 | 1,000 |
| 50 m | 0,582 | 0,989 | 0,721 | 1,000 |
| 200 m | 0,539 | 0,961 | 0,685 | 1,000 |
| 500 m | 0,380 | 0,888 | 0,510 | 0,953 |
| 1 km | 0,200 | 0,845 | 0,353 | 0,876 |

Stable jusqu'à **200 m**, dégradation propre ensuite : une position aberrante
**pénalise** mais ne **supprime** jamais le bon candidat (plancher `1e-3`).

### 3.6 Ablation des canaux (test unseen, fine-tuné)

| Canal ajouté | top-1 | top-5 | recall@20 | MRR | nDCG@10 | mAP-site | macro |
|---|--:|--:|--:|--:|--:|--:|--:|
| CLIP seul | 0,011 | 0,124 | 0,230 | 0,065 | 0,494 | 0,245 | 0,009 |
| + galerie (vote) | 0,180 | 0,483 | 0,843 | 0,337 | 0,797 | 0,303 | 0,172 |
| + GPS | **0,582** | **0,878** | **0,989** | **0,721** | **1,000** | **0,667** | **0,599** |
| + BM25 (ingestion) | 0,665 | 0,904 | 0,996 | 0,774 | 1,000 | 0,669 | 0,672 |
| + ancrage titre (ingestion) | 0,646 | 0,904 | 0,996 | 0,764 | 0,997 | 0,664 | 0,653 |

Le CLIP seul à **0,011** montre que l'encodeur n'est pas un classifieur : c'est
un **générateur de candidats**. La galerie fait passer à 0,180, le GPS à 0,582.

### 3.7 Ce que les métriques du modèle 1 ne disent pas

- **Pas de latence ni de coût** mesurés.
- **Pas de généralisation géographique** : le test géotagué ne couvre que
  4 ids / 10 photos ; les IC restent larges.
- **top-1 à 50 m** : deux monuments distants de moins de 50 m (85/86 = 37 m,
  263/280 = 43 m) restent ambigus ; le top-5 est la bonne lecture.
- **Le mode produit ne lit pas le nom de fichier** : BM25 et ancrage mesurent
  l'ingestion, pas le produit.

---

## 4. Modèle 2 — métriques de génération

### 4.1 Principe : une grille binaire pondérée

Chaque critère vaut **0 ou 1**, vérifié par une règle explicite (regex,
tokens du CSV, liste de mots). Le score global est la **moyenne pondérée** :

```
score = Σ (poids_c × critère_c)        avec Σ poids_c = 1
```

On fait ensuite la moyenne sur les **578 ids**. v1 et v3 sont générés puis
notés par **exactement la même grille**. Ce n'est ni une notation humaine ni un
juge LLM : c'est une **mesure de conformité**, reproductible.

### 4.2 Prompt vidéo — 9 critères

| # | Critère | Poids | Règle codée |
|--:|---|--:|---|
| 1 | Période correcte | 0,18 | siècle annoncé (`\b(\d+)(st|nd|rd|th) century`) comparé au siècle du CSV ; « antiquity » interdit si l'ère est islamique/moderne |
| 2 | Localisation latine | 0,14 | tous les tokens (≥3 lettres, hors stopwords) du **site** et du **gouvernorat** sont présents |
| 3 | Type correct | 0,10 | le 1er mot du `type_en` du CSV apparaît |
| 4 | Négatif spécifique | 0,14 | au moins une erreur de la liste `SPECIFIC_NEG` **propre à la famille** (ex. mosquée : pas de clocher) |
| 5 | Plan ancré | 0,10 | si des dimensions sont citées, elles doivent figurer dans les dimensions sources de l'id (seul 578 en a : 148×122 m, arène 65×39 m) |
| 6 | Sans contradiction | 0,12 | la phrase de cadrage interdit « exact opening frame » + « do not keep the original crop » |
| 7 | Sans métadiscours | 0,06 | blacklist : museum, mosaic, guild, notable, catalogue, bibliography, metadata… |
| 8 | Budget texte | 0,06 | `len(prompt) ≤ 1600` caractères |
| 9 | POV continu | 0,10 | présence de « one continuous », « first-person POV » ; absence de « third-person » et « abrupt cuts » |

Critères 2, 3, 5, 7, 9 = **garde-fous** (déjà respectés en v1). Les gains v3
portent sur la **période**, le **site**, le **négatif**, la **contradiction** et
le **budget**.

### 4.3 Description FR + EN — 6 critères

| Critère | Poids | Règle codée |
|---|--:|---|
| Structure 3 temps | 0,20 | ≥ 3 paragraphes non vides **en FR et en EN** |
| Voyage vers le passé | 0,20 | mots-clés de bascule dans les deux langues (« vous allez », « imaginez », « sous vos yeux » / « you will », « journey », « before your eyes »…) |
| **Non-invention** | 0,20 | tous les **chiffres** du texte ∈ source (insensible à la casse) **et** tous les **siècles en chiffres romains** ∈ texte source **brut** (capitales) |
| Ancrage | 0,20 | les 2 premiers tokens (≥4 lettres) du nom + un token (≥4 lettres) du site/gouvernorat sont présents |
| Langue FR/EN | 0,10 | ratio de stopwords : FR ≥ 25 % et EN < 20 % pour le FR (inversement pour l'EN) |
| Budget description | 0,10 | 300 ≤ longueur FR ≤ 2 500 **et** 300 ≤ longueur EN ≤ 2 500 |

### 4.4 Audit d'invention (mesure séparée de la grille)

La grille mesure la **conformité** ; l'audit mesure l'**invention factuelle**,
id par id :

1. extraction des **chiffres** et des **siècles en chiffres romains** du texte
   produit ;
2. comparaison aux lignes sources du CSV (nom, type, site, description) ;
3. contrôle **nom/site-aware** : un nom ou un site qui contient légitimement
   « amphithéâtre » ou « El Jem / Thysdrus » n'est pas un flag.

Résultat : **0 problème / 578**. Les flags 51, 176, 320, 408 et 578 étaient des
**faux positifs** corrigés (audit nom/site-aware + `ELJEM_IDS` dérivé des noms
et du site arabe `الجم`).

> **Deux bugs de mesure corrigés avant publication.**
> 1. La regex `\b[IVXL]{1,6}e\b` matchait l'article français « **Le** » →
>    321 faux échecs. Remplacée par
>    `\b(?!Le\b)[IVXLCDM]{1,7}(?:e|er|ème|eme)?\b`.
> 2. Les siècles sont en **capitales** dans la source (« IIIe »). Comparer les
>    chiffres romains à une version **minuscule** faisait échouer tous les
>    siècles. La comparaison se fait sur le texte **brut**.

### 4.5 Couverture du catalogue (578 ids)

| Indicateur | Valeur |
|---|---:|
| Type précis (famille ≠ `building` / `monument`) | **88,1 %** |
| Ère `antique` | 37,0 % |
| Ère `islamique` | 29,2 % |
| Ère `moderne` | 1,0 % |
| Ère `inconnue` | **32,7 %** |
| Siècle explicite | **0,17 %** (1 id) |
| Prompt ≤ budget | **96,9 %** |
| Audit d'invention | **0 / 578** |

Les familles les moins datées (n ≥ 5) : `public_space` 0 % (5), `building` 5,7 %
(35), `house` 19,4 % (62), `tower` 20,0 % (15), `wall` 20,0 % (10). Les mieux
datées : `aqueduct`, `arch`, `baths`, `madrasa`, `mosque` **100 %** ;
`church` 96,4 % ; `fort` 94,6 %.

### 4.6 Résultats v1 vs v3

**Prompt — 9 critères.**

| Critère | Poids | v1 | v3 | Δ |
|---|--:|--:|--:|--:|
| Période | 0,18 | 0,697 | 1,000 | +0,303 |
| Localisation | 0,14 | 0,670 | 1,000 | +0,330 |
| Type | 0,10 | 1,000 | 1,000 | 0 |
| Négatif | 0,14 | 0,002 | 1,000 | +0,998 |
| Plan | 0,10 | 1,000 | 1,000 | 0 |
| Sans contradiction | 0,12 | 0,000 | 1,000 | +1,000 |
| Sans métadiscours | 0,06 | 0,934 | 0,934 | 0 |
| Budget | 0,06 | 0,000 | 0,969 | +0,969 |
| POV | 0,10 | 1,000 | 1,000 | 0 |
| **Global** | | **0,576** | **0,994** | **+0,419** |

Longueur moyenne : **2 114 → 1 530 caractères**.

**Ablation cumulée** : v1 **0,576** → +période 0,630 → +site 0,676 → +négatif
0,816 → +cadrage 0,936 → +compacité **0,994**.

**Description FR+EN — 6 critères.**

| Critère | Poids | v1 | v3 | Δ |
|---|--:|--:|--:|--:|
| Structure 3 temps | 0,20 | 0,000 | 1,000 | +1,000 |
| Voyage vers le passé | 0,20 | 0,000 | 1,000 | +1,000 |
| Non-invention | 0,20 | 1,000 | 1,000 | 0 |
| Ancrage | 0,20 | 0,986 | 0,988 | +0,002 |
| Langue FR/EN | 0,10 | 0,000 | 1,000 | +1,000 |
| Budget | 0,10 | 0,000 | 1,000 | +1,000 |
| **Global** | | **0,397** | **0,998** | **+0,600** |

Longueurs : **457 → 1 071 car (FR)**, **0 → 1 002 car (EN)**.

La **non-invention est 1,000 en v1 comme en v3** : la v1 n'invente pas, elle est
seulement incomplète (pas de récit, pas d'anglais, pas de structure).

### 4.7 Service réel

| Sortie (id 396, sans GPS) | Valeur |
|---|---:|
| Description FR | 1 068 car |
| Description EN | 1 079 car |
| Prompt EN | 1 553 car |
| Score rubric description | **1,000** |
| Score rubric prompt | **1,000** |

L'id 578 (El Jem) produit **1 613 car** : au-dessus du budget de 1 600, score
**0,88** — seul id sous 0,94. La grille sanctionne correctement un dépassement.

### 4.8 Ce que les métriques du modèle 2 ne disent pas

- **Pas de jugement littéraire** : la grille vérifie des critères explicites,
  pas le style, l'émotion ou la fluidité.
- **Pas de BLEU / ROUGE** : la description est ancrée sur le CSV, pas comparée à
  une référence unique.
- **Non-invention limitée** aux chiffres et aux siècles : une invention sans
  chiffre pourrait passer la grille ; l'audit nom/site-aware la couvre en partie.
- **La grille peut être « jouée »** : un texte peut satisfaire les mots-clés
  sans être excellent — d'où l'ablation, la couverture et l'audit.

---

## 5. Tableau de synthèse

| Modèle | Métrique | Rôle | Valeur v3 | Ce qu'elle ne dit pas |
|---|---|---|---|---|
| 1 | top-1 | exactitude stricte | 0,582 | candidats suivants |
| 1 | top-5 | short-list | 0,878 | position exacte |
| 1 | recall@20 | objectif d'entraînement | 0,989 | qualité du 1er |
| 1 | MRR | classement fin | 0,721 | extrêmes |
| 1 | nDCG@10 | même site pertinent | 1,000 | id exact |
| 1 | mAP-site | cohérence archéologique | 0,667 | id exact |
| 1 | macro top-1 | équilibre par id | 0,599 | échec minoritaire |
| 1 | IC 95 % | incertitude | [0,477 ; 0,710] | ids non échangeables |
| 2 | rubric prompt | conformité 9 critères | 0,994 | style, sémantique |
| 2 | rubric description | conformité 6 critères | 0,998 | style, sémantique |
| 2 | non-invention | chiffres + siècles | 1,000 | faits sans chiffre |
| 2 | audit | invention par id | 0 / 578 | invention hors chiffres |
| 2 | couverture | ce que le CSV permet | 88,1 % type | qualité du texte |
| 2 | budget | longueur | 96,9 % | contenu |

---

## 6. Reproductibilité

| Chiffre | Source |
|---|---|
| Retrieval (top-k, MRR, IC) | `metrics_retrieval_v3.csv` |
| Ablation des canaux | `metrics_rag_v3.csv` |
| Bruit GPS | `metrics_gps_v3.csv` |
| Génération (rubrics, longueurs) | `metrics_generation.csv` |
| Vue d'ensemble | `resume_v3.json` |
| Génération des textes | `01_clip_rag_v3.ipynb` (retrieval) et `02_video_export_v3.ipynb` (génération) |

Pour recopier les chiffres du modèle 1 :

```python
import pandas as pd
df = pd.read_csv("metrics_retrieval_v3.csv")
keep = ["model", "mode", "top1", "top5", "top10", "r20", "mrr", "ndcg10",
        "map_site", "macro_top1", "top1_ic95"]
print(df[df.regime == "unseen (test)"][keep]
      .to_markdown(index=False, floatfmt=".3f"))
```

---

## 7. Annexes — règles exactes

### 7.1 Regex et seuils

| Élément | Règle |
|---|---|
| Siècle anglais | `\b(\d+)(?:st|nd|rd|th)\s+century\b` |
| Siècle romain (mesure) | `\b(?!Le\b)[IVXLCDM]{1,7}(?:e|er|ème|eme)?\b` |
| Dimensions | `\b\d+(?:[.,]\d+)?\s*(?:by|x|×)\s*\d+(?:[.,]\d+)?\s*(?:metres|meters|m)\b` |
| Langue FR | stopwords FR ≥ max(3 ; 25 % des tokens) **et** stopwords EN < max(2 ; 20 %) |
| Langue EN | symétrique |
| Budget prompt | ≤ 1 600 caractères |
| Budget description | 300–2 500 caractères par langue |

### 7.2 Formules

```
top-k        = (1/N) · Σ 1[rang_i ≤ k]
recall@20    = (1/N) · Σ 1[rang_i ≤ 20]
MRR          = (1/N) · Σ 1/rang_i
DCG@10       = Σ_{j=1..10} gain_j / log2(j+1)      gain = 2 (id vrai), 1 (même site)
nDCG@10      = DCG@10 / IDCG@10
macro top-1  = (1/|I|) · Σ_{id ∈ I} top1_id
IC 95 %      = percentiles 2,5 / 97,5 de 1 000 bootstraps par id
score rubric = Σ_c poids_c · critère_c             critère ∈ {0, 1}
```

### 7.3 Fichiers liés

| Fichier | Contenu |
|---|---|
| `RAPPORT_V3.md` | rapport consolidé (retrieval + génération + service + démo) |
| `VALIDATION_V3.md` | protocole complet, tableaux, audit, décision dataset |
| `FICHE_TECHNIQUE_V3.md` / `.pdf` | schéma + tableau des choix techniques |
| `GUIDE_MODELES_V3.md` | guide de maîtrise |
| `architecture_v3.png` | schéma du pipeline |
