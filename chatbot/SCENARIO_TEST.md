# Scénario de test complet du chatbot (A → Z)

Ce cahier de recette teste toutes les fonctionnalités du chatbot de tourisme en Tunisie. Il a deux parties :

1. **Le scénario automatique** (`scenario_complet.py`). Il joue une conversation complète à travers le vrai serveur HTTP : la page, l'API, le flux NDJSON, les outils, les cartes, les fiches et les erreurs.
2. **Les vérifications manuelles** dans le navigateur. Elles couvrent ce qu'un script ne peut pas voir : la voix, la caméra, l'animation et l'affichage.

## 1. Lancer le scénario automatique

Commandes, depuis le dossier `chatbot/` :

| Commande | Ce qui est testé | Durée |
|---|---|---|
| `python scenario_complet.py` | L'application seule. Le modèle est simulé (réponses et appels d'outils écrits d'avance) et le réseau est coupé, ce qui teste aussi les replis hors ligne. | ~1 min |
| `python scenario_complet.py --reseau` | Comme le précédent, mais avec les services en ligne : OSRM, Nominatim, Xotelo, taux de change. | ~1 min |
| `python scenario_complet.py --reel` | Le même scénario envoyé au serveur déjà lancé (`python serveur.py`), avec le vrai modèle (Gemma local ou Gemini). | 30–40 min avec Gemma local |

Chaque exécution écrit **`rapport_scenario.md`** : un tableau des résultats, puis chaque message, les outils lancés, la carte et la réponse complète.

Il y a trois statuts :
- **OK** : tout est conforme.
- **ÉCHEC** : un défaut de l'application, par exemple un mauvais outil, une mauvaise carte, un mauvais prix, une consigne absente, une erreur HTTP ou un détail interne visible dans la réponse.
- **À REVOIR** : en mode réel seulement. Le texte du vrai modèle n'a pas la forme attendue : prix absent, question de relance en fin de réponse, ou outil que le modèle n'a pas appelé. L'application a fait son travail, c'est la rédaction du modèle qui est à juger.

Les tests unitaires restent dans `test_prototype.py` (`python test_prototype.py`).

## 2. Déroulé du scénario

La conversation se déroule dans une seule session, de A à P, comme un vrai voyageur. Q ouvre une nouvelle conversation.

| Étape | Message du voyageur | Fonctionnalité | Attendu (vérifié par le script) |
|---|---|---|---|
| 0 | *(ouverture de la page)* | Page, carte, langue des signes | La page s'affiche avec les fiches (taxi, louage, train). `/api/lieux` renvoie les 48 sites. Les modèles de langue des signes sont servis. |
| A | Bonjour ! | Conversation simple | Réponse sans aucune recherche. |
| B | 5 jours dans le Sud en automne, désert et villages berbères | Recherche RAG + itinéraire proposé d'office | Recherche de lieux, puis itinéraire de 5 jours au plus et carte de type route. La durée est mémorisée. |
| C | Je prends l'alternative 1 | Mémoire des alternatives | Le modèle est informé de l'alternative choisie. |
| D | Je veux réserver un hôtel à Djerba du 10 au 14 décembre 2026 pour 2 adultes | Catalogue d'hôtels + prix en direct | Hôtels de Djerba et offres du moment. Les dates sont mémorisées et le modèle reçoit l'ordre de ne pas les redemander. |
| E | Je veux aussi louer une voiture à Djerba du 10 au 14 décembre 2026 | Location de voiture | Fiche de location avec ses liens. |
| F | Combien font 300 euros en dinars tunisiens ? | Convertisseur de devises | Le modèle appelle le convertisseur. |
| G | Comment aller du Bardo à Sidi Bou Saïd en métro ? | Transport en commun (métro, TGM, RFR) | Trajet étape par étape et carte de type transport. |
| H | Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars | Simulateur de taxi anti-arnaque | Tarif de nuit, prise en charge à l'aéroport, verdict « abus », tracé et compteur animé. Réponse directe, sans hôtels ni lieux. |
| I | taxi jaune partant de l'aéroport de Carthage à l'avenue Habib Gourguiba à 12h00 | Adresse mal orthographiée | « Gourguiba » est corrigé en avenue Habib-Bourguiba, au centre de Tunis, entre 5 et 15 km. |
| J | le prix de louage de tunis a sidi bouzid | Tarif officiel du louage | **18,550 DT** (transport.tn). Ce n'est pas une course de taxi, et ce n'est pas Sidi Bou Saïd. |
| K | louage de Hammamet à Bizerte | Louage sans tarif publié | « Aucun tarif publié », et aucun prix estimé. |
| L | Quels sont les horaires du train de Tunis à Sousse après 14h ? | Horaires SNCFT | Départs à partir de 14 h 45, avec la date du relevé. |
| M | Comment prendre le bac pour Kerkennah ? | Fiches pratiques de transport | La fiche du bac Sfax–Kerkennah, avec son lien. |
| N | Des restaurants près du site de Carthage ? | Restaurants | Le modèle appelle la recherche de restaurants. |
| O | How much is a louage from Tunis to Sousse? | Question en anglais | Louage Tunis → Sousse à 10,35 DT. |
| P | Que penses-tu de mon programme ? + `programme.txt` | Pièce jointe | Le contenu du fichier est transmis au modèle. |
| Q | Bonjour *(nouvelle conversation)* | Remise à zéro | Mémoire vide, aucune recherche héritée. |
| Z | *(requêtes fautives)* | Robustesse | Message vide → 400, adresse inconnue ou `/../serveur.py` → 404, requête de 50 Mo → 413, fichier `.exe` → refus lisible. |

À chaque étape, le script vérifie aussi trois points :
- le texte et les outils arrivent en flux ;
- aucun identifiant interne (`TUN-012`), nom d'outil ou bloc de contexte n'apparaît dans la réponse ;
- en mode simulé, la consigne attendue figure bien dans le message envoyé au modèle.

## 3. Vérifications manuelles dans le navigateur

Lancer `python serveur.py`, puis ouvrir http://localhost:8000. Cocher chaque ligne.

### Page et carte
- [ ] La page s'ouvre sans erreur dans la console (F12). Les 48 sites apparaissent sur la carte.
- [ ] Un clic sur un site de la carte l'ajoute au voyage.
- [ ] Les boutons d'exemple (« Week-end antique depuis Tunis », « Une journée à Djerba », « Du Bardo à Sidi Bou Saïd en métro »…) envoient leur question.
- [ ] Le bandeau « Votre voyage » affiche ce que l'assistant a retenu : région, durée, dates, voyageurs, budget.
- [ ] « Nouvelle conversation » vide l'échange et la mémoire.
- [ ] En largeur mobile (375 px), rien ne déborde et la carte reste utilisable.

### Itinéraire et réservation (étapes B à E)
- [ ] L'itinéraire est tracé sur la carte, jour par jour.
- [ ] « Vérifié dans la base : N recherches » se déplie et liste les recherches en français.
- [ ] Les fiches d'hôtels montrent un prix par nuit et un bouton de réservation qui ouvre le site du vendeur.
- [ ] La fiche de location de voiture propose l'aéroport le plus proche avec des liens de recherche.

### Transports (étapes G à O)
- [ ] **Métro** : fiche du trajet (ligne, direction, arrêts) et tracé coloré sur la carte.
- [ ] **Taxi** : la fiche montre les prix du taxi jaune et du taxi touristique, et le taxi roule sur le tracé pendant environ 15 s avec un compteur qui défile. Un clic sur la carte rejoue la course.
- [ ] **Taxi** : changer l'heure (par exemple 23 h), les bagages ou le type de taxi recalcule les prix. Taper « 16,5 » dans « Prix demandé par le chauffeur » donne un verdict coloré (vert, orange ou rouge).
- [ ] **Louage** : la fiche affiche le prix officiel en gros (18,550 DT la place) et le lien vers le PDF officiel. Pour Hammamet → Bizerte : « aucun tarif officiel publié ».
- [ ] **Train** : tableau départ, arrivée, durée, avec la mention « horaires SNCFT relevés pour le 01/12/2026 ».
- [ ] **Fiche pratique** : la réponse cite le lien destination-tunis.fr.

### Pièces jointes
- [ ] 📎 → une photo (par exemple une porte de Sidi Bou Saïd) : le modèle décrit le lieu.
- [ ] 📎 → un PDF de programme : le texte est lu (pdf.js) et commenté.
- [ ] Un fichier non pris en charge donne un message d'erreur clair.

### Voix
- [ ] 🎤 : dicter « Un week-end à Tozeur ». Le texte reconnu (Whisper) arrive dans le champ.
- [ ] « Écouter » sous une réponse la lit à voix haute (Piper). Un second clic arrête la lecture.
- [ ] Le choix de la langue parlée (Français, العربية, English) change la reconnaissance et la synthèse.

### Langue des signes (webcam)
- [ ] Le bouton « Langue des signes » ouvre la caméra et la main est détectée (points MediaPipe).
- [ ] Mode **Mots (voyage)** : faire un signe pendant « Enregistrer (3 s) ». Des mots sont proposés et « Ajouter le signe » les ajoute.
- [ ] Modes **Lettres** (SignFrame, mes signes, les deux) : épeler un mot, puis « Espace » et « Effacer ».
- [ ] « Mettre dans le message » copie le texte signé dans le champ. « Fermer la caméra » éteint la webcam.

### Robustesse
- [ ] Couper le Wi-Fi puis demander un taxi : la course est estimée à vol d'oiseau. L'interface ne plante pas.
- [ ] Envoyer deux messages très vite : les réponses restent dans l'ordre.
- [ ] Recharger la page pendant une réponse : la conversation suivante fonctionne.

## 4. Limites connues

- Avec Gemma en local, chaque réponse met environ 2 minutes.
- Le petit modèle écrit parfois les prix avec un point (18.55) et fait de petites fautes. Les fiches affichent toujours les montants exacts.
- Les horaires de train viennent d'un seul relevé (01/12/2026). Les grilles Transtu sont des images : le chatbot donne le lien, pas les heures.
- Les embouteillages sont estimés selon l'heure, sans trafic en direct.
