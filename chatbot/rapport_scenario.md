# Rapport du scénario de test complet

- Date : 2026-12-09 01:16
- Mode : hors ligne, modèle simulé, réseau coupé
- Durée : 2 s
- Résultat : **19 OK, 0 à revoir, 0 échec(s)** sur 19 vérifications

| Étape | Fonctionnalité | Statut | Détail |
|---|---|---|---|
| 0 | Page, 48 lieux de la carte, modèles de langue des signes | OK | — |
| A | Salutation | OK | — |
| B | Itinéraire proposé d'office | OK | — |
| C | Choix d'une alternative | OK | — |
| D | Hôtels et prix en direct | OK | — |
| E | Location de voiture | OK | — |
| F | Conversion de devises (lancée d'office) | OK | — |
| G | Transport en commun du Grand Tunis | OK | — |
| H | Simulateur de taxi, nuit et prix abusif | OK | — |
| I | Taxi vers une adresse mal orthographiée | OK | — |
| J | Tarif officiel du louage | OK | — |
| K | Louage sans tarif publié (aucune estimation) | OK | — |
| L | Horaires de train SNCFT | OK | — |
| M | Fiche pratique (bac de Kerkennah) | OK | — |
| N | Restaurants (outil appelé par le modèle) | OK | — |
| O | Question en anglais | OK | — |
| P | Pièce jointe (programme en texte) | OK | — |
| Q | Nouvelle conversation : mémoire vide | OK | — |
| Z | Requêtes invalides (400, 404, 413, fichier refusé) | OK | — |

## Détail des échanges

### A. Salutation — OK (0 s)

**Message :** Bonjour !

**Outils :** aucun · **Carte :** aucune

**Réponse :**

> Bonjour, où voulez-vous aller en Tunisie ?

### B. Itinéraire proposé d'office — OK (0 s)

**Message :** 5 jours dans le Sud en automne, désert et villages berbères

**Outils :** rechercher_lieux, rechercher_lieux, rechercher_lieux, planifier_itineraire, rechercher_hotels · **Carte :** route

**Réponse :**

> Alternative 1 : Désert et ksour
> Alternative 2 : Oasis de montagne

### C. Choix d'une alternative — OK (0 s)

**Message :** Je prends l'alternative 1

**Outils :** aucun · **Carte :** aucune

**Réponse :**

> D'accord.

### D. Hôtels et prix en direct — OK (0 s)

**Message :** Je veux réserver un hôtel à Djerba du 10 au 14 décembre 2026 pour 2 adultes

**Outils :** rechercher_lieux, planifier_itineraire, rechercher_hotels, offres_hotels · **Carte :** route

**Réponse :**

> D'accord.

### E. Location de voiture — OK (0 s)

**Message :** Je veux aussi louer une voiture à Djerba du 10 au 14 décembre 2026

**Outils :** location_voiture · **Carte :** aucune

**Réponse :**

> D'accord.

### F. Conversion de devises (lancée d'office) — OK (0 s)

**Message :** Combien font 300 euros en dinars tunisiens ?

**Outils :** convertir_devise · **Carte :** aucune

**Réponse :**

> D'accord.

### G. Transport en commun du Grand Tunis — OK (0 s)

**Message :** Comment aller du Bardo à Sidi Bou Saïd en métro ?

**Outils :** rechercher_infos_transport, trajet_transport_commun · **Carte :** transport

**Réponse :**

> D'accord.

### H. Simulateur de taxi, nuit et prix abusif — OK (0 s)

**Message :** Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars

**Outils :** estimer_taxi · **Carte :** taxi

**Réponse :**

> D'accord.

### I. Taxi vers une adresse mal orthographiée — OK (0 s)

**Message :** taxi jaune partant de l'aéroport de Carthage à l'avenue Habib Gourguiba à 12h00

**Outils :** estimer_taxi · **Carte :** taxi

**Réponse :**

> D'accord.

### J. Tarif officiel du louage — OK (0 s)

**Message :** le prix de louage de tunis a sidi bouzid

**Outils :** tarif_louage, rechercher_infos_transport · **Carte :** aucune

**Réponse :**

> D'accord.

### K. Louage sans tarif publié (aucune estimation) — OK (0 s)

**Message :** louage de Hammamet à Bizerte

**Outils :** tarif_louage, rechercher_infos_transport · **Carte :** aucune

**Réponse :**

> D'accord.

### L. Horaires de train SNCFT — OK (0 s)

**Message :** Quels sont les horaires du train de Tunis à Sousse après 14h ?

**Outils :** horaires_train, rechercher_infos_transport · **Carte :** aucune

**Réponse :**

> D'accord.

### M. Fiche pratique (bac de Kerkennah) — OK (0 s)

**Message :** Comment prendre le bac pour Kerkennah ?

**Outils :** rechercher_infos_transport · **Carte :** aucune

**Réponse :**

> D'accord.

### N. Restaurants (outil appelé par le modèle) — OK (0 s)

**Message :** Des restaurants près du site de Carthage ?

**Outils :** rechercher_lieux, rechercher_lieux, rechercher_lieux, planifier_itineraire, rechercher_hotels, offres_hotels, rechercher_restaurants · **Carte :** route

**Réponse :**

> D'accord.

### O. Question en anglais — OK (0 s)

**Message :** How much is a louage from Tunis to Sousse?

**Outils :** tarif_louage, rechercher_infos_transport · **Carte :** aucune

**Réponse :**

> D'accord.

### P. Pièce jointe (programme en texte) — OK (0 s)

**Message :** Que penses-tu de mon programme ? (+ 1 pièce(s) jointe(s))

**Outils :** aucun · **Carte :** aucune

**Réponse :**

> D'accord.

### Q. Nouvelle conversation : mémoire vide — OK (0 s)

**Message :** Bonjour

**Outils :** aucun · **Carte :** aucune

**Réponse :**

> D'accord.
