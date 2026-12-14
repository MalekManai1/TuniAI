# Test utilisateur dans le navigateur (29/11/2026)

Le scénario de `SCENARIO_TEST.md` a été rejoué à la main dans l'interface web (http://localhost:8000), avec le vrai modèle **Gemma 4 E2B en local**, comme un voyageur. Les défauts trouvés ont été corrigés, puis les étapes concernées rejouées.

## Résultats

| Étape | Question | Résultat | Remarque |
|---|---|---|---|
| A | Bonjour ! | ✅ | Accueil, puis questions utiles sur le voyage. |
| B | 5 jours dans le Sud en automne, désert et villages berbères | ✅ | Itinéraire de 5 jours (Douz, Ong Jemel, Ksar Ghilane, Matmata, Chenini) tracé sur la carte. |
| D | Réserver un hôtel à Djerba du 10 au 14/12/2026 pour 2 adultes | ✅ corrigé | 5 offres du moment (35 à 88 € la nuit) avec boutons « Réserver ». Le modèle disait que ces prix dataient d'avril 2025 : la consigne précise maintenant que ce sont des prix relevés à l'instant. |
| E | Louer une voiture à Djerba aux mêmes dates | ✅ | Fiche de location (aéroport Djerba-Zarzis, Skyscanner, Kayak). |
| F | Combien font 300 euros en dinars tunisiens ? | ✅ corrigé | **Avant** : le modèle redemandait « EUR » et « TND ». **Après** : « 300 euros équivalent à 1010.60 dinars tunisiens, selon le taux du jour », la conversion étant lancée d'office. |
| G | Du Bardo à Sidi Bou Saïd en métro | ✅ | Métro 4 jusqu'à Tunis Marine, puis TGM, 76 min, fiche et tracé. |
| H | Taxi aéroport → Sidi Bou Saïd à 23 h, le chauffeur demande 40 DT | ✅ | 21,171 à 22,068 DT au compteur, tarif de nuit, verdict « Abus probable », course animée. |
| J | Prix du louage de Tunis à Sidi Bouzid | ✅ | 18,550 DT, fiche et PDF officiel, gare de Moncef Bey. |
| K | Louage de Hammamet à Bizerte | ✅ corrigé | **Avant** : « aucun tarif », puis un vieux « 7 dinars par heure » repris d'une fiche. **Après** : aucun prix inventé ; les gares de départ sont indiquées (Bab Alioua, Bab Saadoun). |
| L | Train de Tunis à Sousse après 14 h | ✅ | Tableau : 14 h 45, 17 h 20, 21 h 15. |
| M | Comment prendre le bac pour Kerkennah ? | ✅ corrigé | **Avant** : seulement un lien. **Après** : île à 15 km de Sfax, le bac est le seul moyen d'y aller, suivre les panneaux « Bac Kerkennah », puis le lien. |
| O | How much is a louage from Tunis to Sousse? | ✅ corrigé | **Avant** : prix exact mais réponse en français. **Après** : réponse en anglais (10.35 DT, source officielle). |
| Q | Nouvelle conversation, puis 2 jours au Cap Bon | ✅ | Mémoire vide, propositions limitées au Cap Bon. |

Les étapes C (alternatives), I (taxi « Gourguiba »), N (restaurants) et P (pièce jointe) sont couvertes par le scénario automatique (`python scenario_complet.py`, 19/19 OK). L'étape I a aussi été vérifiée plus tôt dans le navigateur.

## Défaut de performance corrigé

Au fil de la conversation, l'historique envoyé à Gemma a dépassé 17 000 tokens. La génération est tombée à 0,3 token/s, soit plus de 10 minutes pour une réponse. Désormais, seuls les 3 derniers échanges sont envoyés en entier ; les plus anciens sont réduits à la question et à la réponse. La mémoire du voyage reste dans les instructions du modèle. Résultat : une réponse en **moins d'une minute** au lieu de 5 à 10.

## Défauts restants (mineurs)

- Le modèle écrit les prix avec un point (18.55 DT) ; les fiches affichent les montants exacts (18,550 DT).
- En anglais, « louage » est parfois traduit par « rental ».
- Certaines réponses se terminent encore par une question de relance (itinéraire, Kerkennah).
- La durée de visite de Hammamet est indiquée comme « 24 h » dans la base de lieux.
