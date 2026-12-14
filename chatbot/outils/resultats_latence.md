
## 2026-11-18 01:19

### Décodage pur — google/gemma-4-E2B-it (4 bits, VRAM max 3.3GiB)

| Mode | Tokens | Durée (s) | Tokens/s | Contexte |
|---|---|---|---|---|
| sans MTP | 354 | 32.67 | 10.8 | 42 |
| avec MTP | 354 | 25.77 | 13.7 | 42 |
| sans MTP | 354 | 32.82 | 10.8 | 42 |
| avec MTP | 354 | 25.88 | 13.7 | 42 |

Texte identique avec et sans MTP : oui.

## 2026-11-18 01:35

### Questions complètes

| Moteur | Question | Durée totale (s) | Appels modèle | Outils (erreurs) | Détail |
|---|---|---|---|---|---|
| API Gemini | Cite trois plages de Tunisie, en une phr… | 32.3 | 2 | 1 (0) | gemma-4-31b-it : réponse en 24.2 s (essai 1); gemma-4-31b-it : HTTP 503 après 1.1 s (essai 1); gemma-4-26b-a4b-it : réponse en 3.0 s (essai 2) |
| API Gemini | Je suis à Tunis : un itinéraire d'une jo… | 92.7 | 3 | 3 (0) | gemma-4-31b-it : réponse en 21.5 s (essai 1); gemma-4-31b-it : réponse en 13.1 s (essai 1); gemma-4-31b-it : réponse en 58.1 s (essai 1) |
| API Gemini | Comment aller de Tunis Marine à La Marsa… | 23.2 | 2 | 1 (0) | gemma-4-31b-it : réponse en 3.9 s (essai 1); gemma-4-31b-it : HTTP 429 après 0.5 s (essai 1); gemma-4-26b-a4b-it : HTTP 503 après 0.7 s (essai 2); gemma-4-31b-it : HTTP 503 après 0.8 s (essai 3); gemma-4-26b-a4b-it : réponse en 5.3 s (essai 4) |
| local sans MTP | Cite trois plages de Tunisie, en une phr… | 70.9 | 1 | 0 (0) | 77 tok en 20.36 s |
| local sans MTP | Je suis à Tunis : un itinéraire d'une jo… | 260.9 | 3 | 4 (2) | 276 tok en 67.13 s; 733 tok en 125.46 s; 698 tok en 68.3 s |
| local sans MTP | Comment aller de Tunis Marine à La Marsa… | 26.2 | 2 | 1 (0) | 72 tok en 8.32 s; 178 tok en 17.84 s |
| local + MTP | Cite trois plages de Tunisie, en une phr… | 8.4 | 1 | 0 (0) | 77 tok en 8.37 s |
| local + MTP | Je suis à Tunis : un itinéraire d'une jo… | 342.9 | 3 | 4 (2) | 276 tok en 31.82 s; 733 tok en 138.69 s; 698 tok en 172.39 s |
| local + MTP | Comment aller de Tunis Marine à La Marsa… | 61.7 | 2 | 1 (0) | 72 tok en 18.71 s; 178 tok en 42.97 s |

## 2026-11-18 01:40

### Questions complètes

| Moteur | Question | Durée totale (s) | Appels modèle | Outils (erreurs) | Détail |
|---|---|---|---|---|---|
| local + MTP | Cite trois plages de Tunisie, en une phr… | 43.6 | 1 | 0 (0) | 77 tok en 9.11 s (contexte 3481, pic VRAM 2.92 Go) |
| local + MTP | Je suis à Tunis : un itinéraire d'une jo… | 55.7 | 2 | 2 (0) | 273 tok en 19.09 s (contexte 3490, pic VRAM 2.92 Go); 551 tok en 36.61 s (contexte 4237, pic VRAM 3.11 Go) |
| local + MTP | Comment aller de Tunis Marine à La Marsa… | 22.0 | 2 | 1 (0) | 72 tok en 7.49 s (contexte 3484, pic VRAM 2.92 Go); 178 tok en 14.53 s (contexte 3797, pic VRAM 3.0 Go) |
| local sans MTP | Cite trois plages de Tunisie, en une phr… | 8.3 | 1 | 0 (0) | 77 tok en 8.26 s (contexte 3481, pic VRAM 2.45 Go) |
| local sans MTP | Je suis à Tunis : un itinéraire d'une jo… | 162.2 | 3 | 4 (2) | 276 tok en 26.47 s (contexte 3490, pic VRAM 2.45 Go); 733 tok en 69.79 s (contexte 4237, pic VRAM 2.54 Go); 698 tok en 65.87 s (contexte 4425, pic VRAM 2.56 Go) |
| local sans MTP | Comment aller de Tunis Marine à La Marsa… | 25.4 | 2 | 1 (0) | 72 tok en 7.77 s (contexte 3484, pic VRAM 2.45 Go); 178 tok en 17.57 s (contexte 3797, pic VRAM 2.49 Go) |
