# Dataset — Chatbot RAG d'itinéraires touristiques en Tunisie

## Contenu

| Fichier | Contenu | État |
|---|---|---|
| `data/lieux_tunisie.json` / `.csv` | 48 lieux couvrant tout le pays (Nord, Cap Bon, Sahel, Centre, Djerba, Sud, oasis), avec catégories, durée de visite, saison, budget, public cible, tags | **Prêt** (coordonnées approximatives, à affiner avec OSM) |
| `data/lieux_chunks.jsonl` | Les mêmes lieux en chunks texte + métadonnées, prêts à indexer dans une base vectorielle | **Prêt** |
| `data/matrice_distances.csv` | Distances et durées estimées entre toutes les paires de lieux (1 128 paires) | **Prêt** (estimation ; relancer avec `--osrm` pour du routier réel) |
| `scripts/01_collect_osm_poi.py` | Tous les POI touristiques de Tunisie depuis OpenStreetMap (sites, musées, plages, hôtels, réserves…) | À lancer |
| `scripts/02_collect_wikivoyage.py` | Textes de guides de voyage Wikivoyage FR + EN (≈35 destinations), découpés en chunks par section (Voir, Faire, Manger, Dormir…) | À lancer |
| `scripts/03_collect_reviews_tripadvisor_api.py` | Avis voyageurs via l'API officielle TripAdvisor | À lancer (clé API) |
| `scripts/04_collect_reviews_google_places.py` | Avis + note moyenne + horaires via Google Places API | À lancer (clé API) |
| `scripts/05_build_distance_matrix.py` | Régénère la matrice des distances | Déjà exécuté |
| `scripts/06_collect_hebergements_restaurants.py` | Hébergements et restaurants OSM avec téléphone, e-mail, site, Facebook, Instagram, horaires | À lancer (gratuit) |
| `data/hotels_tunisiebooking_propre.csv` | 223 hôtels TunisieBooking dédoublonnés, prix imputés retirés, gamme de prix | **Prêt** |
| `scripts/07_fusion_tunisiebooking_osm.py` | Rattache ces hôtels à OSM (coordonnées, contacts, Facebook) ; liste les cas douteux à valider | À lancer après 06 (gratuit) |

Ordre conseillé, 100 % gratuit : `01` → `02` → `05 --osrm` → `06` → `07`.
Les scripts `03` (TripAdvisor) et `04` (Google Places) sont optionnels : ils demandent une carte bancaire.

### Hôtels TunisieBooking
Source : [dépôt de Hiba Zormati](https://github.com/hibazormati/tunisia-hotel-data-analysis), données collectées sur TunisieBooking en mars-avril 2025. Le dépôt n'a pas de licence : demande l'accord de l'autrice et cite-la.
- 624 lignes brutes → 223 hôtels uniques (collectes répétées à plusieurs dates).
- 35 hôtels n'ont pas de prix réel : l'autrice avait remplacé les prix manquants par la médiane (444,5 TND), ils sont mis à vide.
- Les notes manquantes avaient aussi été remplacées par la médiane (4,0), mais on ne peut pas les repérer : traite `note_tb` comme indicative.
- `gamme_prix` (TND/nuit, avril 2025) : economique < 331, moyen 331-459, confort 459-619, haut_de_gamme ≥ 619.

```bash
pip install requests pandas mwparserfromhell
python scripts/01_collect_osm_poi.py
python scripts/02_collect_wikivoyage.py
python scripts/05_build_distance_matrix.py --osrm
```

## Schéma d'un lieu

```json
{
  "id": "TUN-012", "nom": "Dougga", "ville": "Téboursouk", "gouvernorat": "Béja",
  "region": "Nord-Ouest", "lat": 36.423, "lon": 9.219,
  "categories": ["histoire", "culture", "randonnee"],
  "description": "…", "duree_visite_h": 3,
  "meilleure_saison": ["printemps", "automne"], "budget": "faible",
  "public": ["culture", "couple", "famille"], "tags": ["unesco", "romain"], "unesco": true
}
```

Valeurs utilisées pour le filtrage par préférences :
- `budget` : gratuit, faible, moyen, eleve
- `public` : solo, couple, famille, culture, nature, sportif, aventure, photo
- `region` : Nord-Est, Nord, Nord-Ouest, Cap Bon, Centre-Est, Centre, Centre-Ouest, Sud, Sud-Est, Sud-Ouest

Les prix et horaires ne sont volontairement **pas** saisis à la main : ils changent souvent. Le script Google Places récupère les horaires à jour.

## Avis des touristes : ce qui est faisable légalement

Je n'ai **pas** aspiré les avis de TripAdvisor, Booking, GetYourGuide ou des blogs :
leurs CGU interdisent le scraping, les textes sont protégés par le droit d'auteur, et les avis contiennent des données personnelles (loi tunisienne n° 2004-63 / INPDP, RGPD pour les auteurs européens). Pour un projet présenté à l'école, mieux vaut une collecte défendable :

1. **APIs officielles** (scripts 03 et 04) : quelques avis récents par lieu, suffisants pour donner au chatbot un "ressenti voyageur". Ne pas stocker le nom des auteurs.
2. **Datasets publiés sous licence ouverte** (voir ci-dessous) : à télécharger manuellement.
3. **Blogs** : demander l'autorisation à 3-5 blogueurs tunisiens ou étrangers (beaucoup acceptent pour un projet étudiant, avec un lien vers leur article), ou se limiter à indexer le titre, un résumé et le lien.
4. **Collecte propre** : un formulaire (Google Forms) auprès d'étudiants, familles et touristes, avec consentement explicite.

## Sources externes à télécharger manuellement

L'environnement où ces fichiers ont été préparés n'a pas accès à Kaggle, Hugging Face, OSM ou data.gov.tn ; ces jeux de données sont à récupérer depuis ton PC.

**Avis voyageurs**
- *Dataset of Tourist Sentiments and Satisfaction in African Destinations* (Mendeley Data, CC BY 4.0) — 5 043 avis TripAdvisor sur 10 destinations africaines (2018-2023). Vérifie si la Tunisie en fait partie : https://data.mendeley.com/datasets/6tyv663nrs/1
- *HARD* — avis d'hôtels en arabe issus de Booking.com (Hugging Face) : https://huggingface.co/datasets/hard — utile pour un chatbot arabophone ; filtrer les hôtels tunisiens si l'information de pays est disponible.
- *TSAC* — corpus de sentiment en dialecte tunisien (Hugging Face) : https://huggingface.co/datasets/fbougares/tsac — pour entraîner/évaluer l'analyse de sentiment en darija.
- *TUNIZI* — sentiment en arabizi tunisien : https://huggingface.co/datasets/chaymafourati/tunizi
- *Tourists reviews dataset* (IEEE DataPort) : https://ieee-dataport.org/documents/tourists-reviews-dataset

**Lieux et territoire**
- OpenStreetMap Tunisie (Geofabrik, fichier complet) : https://download.geofabrik.de/africa/tunisia.html
- Rapport MEDUSA *Attractions, Inventory and Mapping of Adventure Tourism in Tunisia* (UE / ENI CBC Med) : parcs nationaux, réserves, sites Ramsar et activités d'aventure par région — excellente source de texte pour le RAG : https://www.enicbcmed.eu/sites/default/files/2024-05/MEDUSA%20Attractions%2C%20Inventory%20and%20Mapping%20of%20Adventure%20Tourism%20in%20Tunisia.pdf
- Ministère du Tourisme (listes officielles, PDF) : https://www.tourisme.gov.tn
- Portail open data tunisien : https://data.gov.tn (rechercher "hôtels", "tourisme", "festivals")

## Licences à citer dans le rapport
- OpenStreetMap : ODbL — « © OpenStreetMap contributors »
- Wikivoyage : CC BY-SA 4.0 — lien vers chaque page source (champ `source` des chunks)
- TripAdvisor / Google : conditions des API respectives, attribution obligatoire à l'affichage
- `lieux_tunisie.json` : descriptions rédigées pour ce projet, librement réutilisables
