# Évaluation du RAG

Date : 2026-12-07 16:50

## 1. Métriques de retrieval

| Corpus | Requêtes | Hit@1 | Hit@3 | Précision@3 | Rappel@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|---|
| Sites touristiques (TF-IDF) | 25 | 1.00 | 1.00 | 0.52 | 1.00 | 1.00 | 0.99 |
| Fiches pratiques de transport | 9 | 1.00 | 1.00 | 0.93 | 0.87 | 1.00 | 1.00 |

**Recherches exactes** (tarifs de louage, horaires de train, trajet en métro) : **8 / 8** correctes.

- ✅ tarif_louage(Tunis, Sousse)
- ✅ tarif_louage(Tunis, Sidi Bouzid)
- ✅ tarif_louage(Tunis, Djerba)
- ✅ tarif_louage(سوسة, تونس)
- ✅ tarif_louage(Hammamet, Bizerte)
- ✅ horaires_train(Tunis, Sousse, 14:00)
- ✅ horaires_train(Tunis, Béja)
- ✅ trajet_transport_commun(Bardo, Sidi Bou Saïd)

### Détail : sites touristiques

| Requête | 3 premiers résultats | Rang du 1er bon site |
|---|---|---|
| amphithéâtre romain colisée | Amphithéâtre d'El Jem, Dougga, Makthar | 1 |
| désert dunes dromadaire | Ksar Ghilane, Douz, Ong Jemel et décors de cinéma | 1 |
| mosaïques romaines musée | Bulla Regia, Musée national du Bardo, Médina de Sousse | 1 |
| village berbère perché | Takrouna, Chenini, Matmata | 1 |
| habitations troglodytes | Matmata, Chenini, Hammamet | 1 |
| plongée et corail | Tabarka, Hammamet, Ong Jemel et décors de cinéma | 1 |
| forêt montagne randonnée fraîcheur | Aïn Draham et la Kroumirie, Chebika, Temple des Eaux de Zaghouan | 1 |
| oiseaux zone humide | Parc national de l'Ichkeul, Grottes d'El Haouaria, Makthar | 1 |
| poterie artisanat | Guellala, Nabeul, Médina de Tunis | 1 |
| cascade oasis de montagne | Chebika, Tamerza, Oasis de Gabès | 1 |
| canyon | Canyon de Midès, Chebika, Hammamet | 1 |
| street art | Djerbahood, Le Kef, Guellala | 1 |
| sources chaudes thermes | Korbous, Ksar Ghilane, Makthar | 1 |
| lac salé mirage | Chott el-Jérid, Parc national de l'Ichkeul, Mahdia | 1 |
| ruines puniques au bord de la mer | Kerkouane, Site archéologique de Carthage, Musée national du Bardo | 1 |
| grande mosquée ville sainte tapis | Kairouan, Médina de Sousse, Tamerza | 1 |
| village blanc et bleu café vue mer | Sidi Bou Saïd, Chenini, Takrouna | 1 |
| aqueduc romain | Temple des Eaux de Zaghouan, Makthar, Site archéologique de Carthage | 1 |
| synagogue pèlerinage | Synagogue de la Ghriba, Port El Kantaoui, Guellala | 1 |
| train touristique dans les gorges | Lézard rouge et gorges de Selja, Médina de Sfax, Tamerza | 1 |
| île calme pêche | Îles Kerkennah, Mahdia, Médina et palmeraie de Tozeur | 1 |
| ribat | Ribat et médina de Monastir, Médina de Sousse, Synagogue de la Ghriba | 1 |
| marina golf vie nocturne | Port El Kantaoui, Médina de Tunis, Sidi Bou Saïd | 1 |
| décors de cinéma star wars | Ong Jemel et décors de cinéma, Matmata, Ksar Ouled Soltane | 1 |
| cité romaine théâtre panorama unesco | Dougga, Amphithéâtre d'El Jem, Takrouna | 1 |

## 2. Métriques de génération

| Mesure | Valeur |
|---|---|
| Exactitude (information attendue présente) | 100 % |
| Fidélité moyenne (chiffres justifiés par les outils) | 99 % |
| Réponses avec un lieu hors contexte | 0 / 8 |
| Utilisation du contexte | 88 % |
| Pertinence question / réponse | 0.35 |
| Longueur moyenne | 211 mots |
| Temps de réponse moyen | 72 s |

| Question | Exacte | Fidélité | Hors contexte | Chiffres non justifiés |
|---|---|---|---|---|
| Combien coûte le louage de Tunis à Sousse ? | ✅ | 100 % | — | — |
| le prix de louage de tunis a sidi bouzid | ✅ | 100 % | — | — |
| Quels sont les horaires du train de Tunis à Sousse après 14h ? | ✅ | 100 % | — | — |
| louage de Hammamet à Bizerte | ✅ | — | — | — |
| Parle-moi de l'amphithéâtre d'El Jem | ✅ | 91 % | — | 6 h |
| Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars | ✅ | 100 % | — | — |
| Comment aller du Bardo à Sidi Bou Saïd en métro ? | ✅ | 100 % | — | — |
| Combien font 300 euros en dinars tunisiens ? | ✅ | 100 % | — | — |