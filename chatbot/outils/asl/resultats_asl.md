# Modèle ASL : résultats

5445 séquences, 123 classes (26 lettres, 97 mots). Validation croisée à 5 blocs ; modèle livré appris sur toutes les séquences.

| Test | n | Top 1 | Top 3 | Moyenne par classe |
|---|---|---|---|---|
| lettres | 234 | 76.5% | 88.0% | 76.6% |
| mots | 5211 | 87.4% | 94.6% | 87.2% |
| tout | 5445 | 86.0% | 93.9% | 82.5% |
| mots, autre provenance | 1285 | 66.3% | 78.2% | 69.1% |

Classes les moins bien reconnues : s (10%), u (44%), good (48%), n (50%), winter (53%), cold (56%), price (57%), x (60%), my (64%), go (66%), m (67%), z (67%), j (69%), leave (72%), k (73%), r (73%), child (74%), thankyou (74%), beach (74%), g (75%).

Les signeurs ne sont pas identifiés dans le jeu : une même personne peut être dans l'entraînement et le test, ce qui rend le premier score optimiste. « Autre provenance » est l'estimation prudente.
