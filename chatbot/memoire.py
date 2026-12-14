"""Mémoire structurée d'un voyage et recherches automatiques.

Pourquoi : l'historique brut ne suffit pas au modèle (surtout aux petits modèles) pour retenir
« Nord-Ouest, du 20 au 25 novembre, randonnée, luxe » d'un tour à l'autre ; il redemandait ces
valeurs et attendait parfois une confirmation avant de chercher. Ici :

1. après CHAQUE message du voyageur, `EtatVoyage.mettre_a_jour` extrait par règles (sans appel
   au modèle) région, destination, dates, durée, voyageurs, budget, gamme d'hébergement,
   centres d'intérêt et le choix d'une alternative déjà proposée ;
2. `recherches_automatiques` lance tout de suite les recherches utiles (lieux, hôtels, prix en
   direct, plan de l'alternative choisie) dès que l'état le permet, élargit aux régions voisines
   s'il y a trop peu de résultats, et ne relance pas une recherche identique ;
3. l'agent réinjecte le résumé de l'état dans les consignes à chaque appel et les résultats
   réels dans le message du voyageur : le modèle part de faits vérifiés.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field

import rag
from rag import LIEUX, normaliser

# --------------------------------------------------------------------------------------------
# Vocabulaire (français et anglais, sur du texte normalisé : minuscules, sans accents).
# --------------------------------------------------------------------------------------------
MOIS = {"janvier": 1, "january": 1, "jan": 1, "fevrier": 2, "february": 2, "fev": 2, "feb": 2,
        "mars": 3, "march": 3, "avril": 4, "april": 4, "apr": 4, "mai": 5, "may": 5, "juin": 6,
        "june": 6, "juillet": 7, "july": 7, "aout": 8, "august": 8, "aug": 8, "septembre": 9,
        "september": 9, "sept": 9, "sep": 9, "octobre": 10, "october": 10, "oct": 10,
        "novembre": 11, "november": 11, "nov": 11, "decembre": 12, "december": 12, "dec": 12}
_M = "(" + "|".join(sorted(MOIS, key=len, reverse=True)) + r")\.?(?![a-z])"
NOMBRES = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
           "huit": 8, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7, "eight": 8}
_N = r"(\d{1,2}|" + "|".join(NOMBRES) + ")"
ORDINAUX = {"premier": 1, "premiere": 1, "1er": 1, "first": 1, "deuxieme": 2, "second": 2,
            "seconde": 2, "troisieme": 3, "third": 3, "quatrieme": 4, "fourth": 4}

REGIONS = [  # ordre important : les noms composés avant les simples
    ("Nord-Ouest", r"nord[\s-]?ouest|north[\s-]?west|kroumirie"),
    ("Nord-Est", r"nord[\s-]?est|north[\s-]?east"),
    ("Sud-Ouest", r"sud[\s-]?ouest|south[\s-]?west"),
    ("Sud-Est", r"sud[\s-]?est|south[\s-]?east"),
    ("Centre-Ouest", r"centre[\s-]?ouest|cent(?:er|ral)[\s-]?west"),
    ("Centre-Est", r"centre[\s-]?est|sahel|cent(?:er|ral)[\s-]?east"),
    ("Cap Bon", r"cap[\s-]?bon"),
    ("Sud", r"\bsud\b|\bsouth\b|\bsahara\b"),
    ("Nord", r"\bnord\b|\bnorth\b"),
    ("Centre", r"\bcentre\b(?![\s-]ville)|\bcenter\b"),
]
# Régions voisines, pour élargir quand la région demandée a peu de résultats.
VOISINES = {
    "Nord-Ouest": ["Nord", "Centre-Ouest"], "Nord": ["Nord-Ouest", "Nord-Est"],
    "Nord-Est": ["Nord", "Cap Bon"], "Cap Bon": ["Nord-Est", "Centre-Est"],
    "Centre-Est": ["Cap Bon", "Centre"], "Centre": ["Centre-Est", "Centre-Ouest"],
    "Centre-Ouest": ["Nord-Ouest", "Centre"], "Sud-Ouest": ["Sud", "Centre-Ouest"],
    "Sud": ["Sud-Ouest", "Sud-Est"], "Sud-Est": ["Sud", "Centre-Est"],
}
INTERETS = {
    "randonnee": r"randonn|\brando|hiking|\bhike|trek|balade|walking|sentier|\btrail",
    "plage": r"plage|beach|baignade|seaside|\bmer\b|\bsea\b",
    "desert": r"desert|dunes?\b|sahara|oasis|chott",
    "histoire": r"histoi|history|histori|ruines?|ruins|romain|\broman|antique|ancient|archeolog|punique",
    "culture": r"culture|cultural|medina|patrimoine|heritage|unesco",
    "musee": r"musee|museum",
    "nature": r"nature|foret|forest|\blacs?\b|\blake|oiseaux|birds?|parc national|national park|montagne|mountain|cascade",
    "plongee": r"plongee|diving|snorkel",
    "gastronomie": r"gastronom|cuisine|\bfood|culinaire",
    "detente": r"detente|relax|farniente",
    "bien_etre": r"\bspa\b|thalasso|hammam|bien[\s-]?etre|wellness",
    "shopping": r"shopping|souks?\b|artisanat|crafts",
    "aventure": r"aventure|adventure|\bquad|4x4|buggy|escalade|climbing",
}
NOMS_INTERETS = {"randonnee": "randonnée", "desert": "désert", "histoire": "histoire", "musee": "musées",
                 "plongee": "plongée", "bien_etre": "bien-être", "detente": "détente"}
GAMMES = [  # (gamme TunisieBooking, motif) ; la dernière gamme citée l'emporte
    ("economique", r"petit budget|budget (?:serre|limite|reduit)|pas chere?s?|economique|bon marche|\bcheap|low[\s-]?(?:budget|cost)|tight budget|backpack"),
    ("moyen", r"budget (?:moyen|modere|raisonnable|intermediaire|normal)|\bmoderate|mid[\s-]?range|medium|moyen de gamme|milieu de gamme|\bmodere"),
    ("confort", r"\bconfort|comfortable|4[\s-]?(?:etoiles|\*|stars?)|four[\s-]star"),
    ("haut_de_gamme", r"\bluxe|luxueu|luxury|luxurious|haut[\s-]de[\s-]gamme|5[\s-]?(?:etoiles|\*|stars?)|five[\s-]star|upscale|premium|palace"),
]
NOMS_GAMMES = {"economique": "économique", "moyen": "moyen", "confort": "confort",
               "haut_de_gamme": "haut de gamme (luxe)"}
TYPES_HEBERGEMENT = [
    ("maison d'hôtes", r"maisons? d'?\s?hotes|guest\s?houses?|\bdar\b|\briad"),
    ("camping ou bivouac", r"camping|bivouac|\btentes?\b|\btent\b"),
    ("écolodge", r"eco[\s-]?lodge"),
    ("auberge de jeunesse", r"auberge de jeunesse|hostel"),
    ("hôtel", r"\bhotels?\b"),
]
_DEVISES = {"€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "tnd": "TND", "dt": "TND",
            "dinar": "TND", "dinars": "TND", "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD"}
# Conversion demandée : « 300 euros en dinars », « combien font 50 € en TND », « 100 TND to USD ».
_MOT_DEVISE = (r"(€|\$|euros?|eur|tnd|dt|dinars?(?:\s+tunisiens?)?|usd|dollars?(?:\s+americains?)?"
               r"|livres?(?:\s+sterling)?|gbp|chf|francs?\s+suisses?|cad|dollars?\s+canadiens?|mad|dirhams?|dzd)")
_CONVERSION = re.compile(r"(\d[\d\s]*(?:[.,]\d+)?)\s*" + _MOT_DEVISE + r"\s*(?:en|in|to|vers|=|->|contre)\s+(?:des\s+)?"
                         + _MOT_DEVISE + r"\b")
_CODES_CONVERSION = {"livre": "GBP", "livres": "GBP", "gbp": "GBP", "chf": "CHF", "franc": "CHF", "francs": "CHF",
                     "cad": "CAD", "mad": "MAD", "dirham": "MAD", "dirhams": "MAD", "dzd": "DZD"}


def _code_devise(mot: str) -> str:
    mot = mot.strip()
    if "canadien" in mot:
        return "CAD"
    premier = mot.split()[0]
    return _DEVISES.get(premier) or _CODES_CONVERSION.get(premier) or premier.upper()


_MOTS_ALTERNATIVE = r"(?:alternative|option|variante|proposition|itineraire|formule|circuit|choix|plan)"
_STOP_LIEUX = {"parc", "national", "site", "antique", "medina", "vieux", "port", "musee", "plage",
               "ville", "grand", "grande", "oasis", "village", "villages", "lac", "nord", "sud",
               "ancienne", "ancien", "avec", "dans", "des", "les", "et", "de", "du", "la", "le",
               # Début de nombreux noms de villes (« Sidi Bouzid » n'est pas « Sidi Bou Saïd »).
               "sidi", "menzel", "oued", "jebel", "djebel", "hammam", "borj", "bordj"}


def _annee(mois: int, jour: int, annee: str | None, apres: dt.date | None = None) -> dt.date:
    """Date complète ; sans année, la prochaine occurrence (aujourd'hui ou après `apres`)."""
    if annee:
        return dt.date(int(annee), mois, jour)
    reference = apres or dt.date.today()
    candidate = dt.date(reference.year, mois, jour)
    return candidate if candidate >= reference else dt.date(reference.year + 1, mois, jour)


def _nombre(texte: str) -> int:
    return int(texte) if texte.isdigit() else NOMBRES[texte]


@dataclass
class EtatVoyage:
    region: str | None = None
    destination: str | None = None
    date_debut: dt.date | None = None
    date_fin: dt.date | None = None
    duree_jours: int | None = None
    adultes: int | None = None
    enfants: int | None = None
    budget: str | None = None            # gamme visée par le budget (economique… haut_de_gamme)
    budget_montant: float | None = None
    devise: str | None = None
    budget_par_nuit: bool = False
    gamme: str | None = None             # catégorie d'hébergement retenue pour les recherches
    type_hebergement: str | None = None
    interets: list[str] = field(default_factory=list)
    alternatives: list[dict] = field(default_factory=list)  # [{numero, titre, lieux: [ids]}]
    choix: dict | None = None
    derniers_lieux: list[str] = field(default_factory=list)
    intentions: set = field(default_factory=set)
    trajet: list[dict] = field(default_factory=list)   # points cités dans le message, dans l'ordre
    conversion: dict = field(default_factory=dict)     # montant et devises d'une conversion demandée
    message: str = ""                                  # dernier message (pour les fiches pratiques)
    langue_precedente: str = "français"                # langue du message précédent
    taxi: dict = field(default_factory=dict)           # heure et prix demandé cités avec un taxi
    _deja: set = field(default_factory=set)

    # ---------------------------------------------------------------- extraction
    def mettre_a_jour(self, message: str) -> set[str]:
        """Met à jour l'état depuis un message du voyageur ; renvoie les champs modifiés."""
        t = normaliser(message).replace("–", "-").replace("—", "-")
        self.message = message
        avant = self.instantane()
        self._regions_et_destination(t)
        self._dates(t)
        self._duree(t)
        self._voyageurs(t)
        self._budget(t)
        for nom, motif in TYPES_HEBERGEMENT:
            if re.search(motif, t):
                self.type_hebergement = nom
                break
        points = _points_cites(t)
        for interet, motif in INTERETS.items():
            # « musée du Bardo », « parc de l'Ichkeul » : nom d'un lieu, pas un centre d'intérêt.
            if interet not in self.interets and any(
                    not _dans_un_nom(t, m.start(), m.end(), points) for m in re.finditer(motif, t)):
                self.interets.append(interet)
        self._choix(t)
        # Intentions du message (non mémorisées) : réserver, louer une voiture.
        self.intentions = set()
        if re.search(r"reserv|\bbook|disponib|availab|prix (?:en direct|du moment|actuels?)|\btarifs?\b", t):
            self.intentions.add("reservation")
        if re.search(r"voiture|\bcar\b|rent(?:al|ing)? a car|car rental|vehicule|\bauto\b", t) and \
                re.search(r"lou|location|rent|reserv|book", t):
            self.intentions.add("voiture")
        # Trajets : lieux et stations cités dans l'ordre, et mode souhaité.
        self.trajet = _points_cites(t)
        if re.search(r"metro|\btgm\b|\brfr\b|\btrain|transports? (?:en commun|publics?)|public transport|\bbus\b"
                     r"|\btram|sans voiture|without (?:a )?car", t):
            self.intentions.add("transport")
        elif re.search(r"en voiture|par la route|by car|\bdrive|conduite|distance|combien de (?:temps|km|kilometres)"
                       r"|how (?:far|long)|trajets?\b|itineraire entre|route entre|comment (?:aller|me rendre|rejoindre|se rendre)"
                       r"|how (?:do i|to) get|aller de|go from", t):
            self.intentions.add("route")
        # Conversion de devises : faite d'office (le petit modèle redemande sinon les devises).
        self.conversion = {}
        if m := _CONVERSION.search(t):
            de, vers = _code_devise(m.group(2)), _code_devise(m.group(3))
            if de != vers:
                self.conversion = {"montant": float(m.group(1).replace(" ", "").replace(",", ".")), "de": de, "vers": vers}
                self.intentions.add("devise")
        # Taxi : course estimée d'office (heure et prix annoncé par le chauffeur s'ils sont cités).
        self.taxi = {}
        # Louage (taxi collectif entre villes) : tarif officiel ; train de grande ligne : horaires SNCFT.
        louage = re.search(r"\blouages?\b", t) and not re.search(r"\btaxis?\b|\bcab\b|\bcompteur", t)
        if louage:
            self.intentions.add("louage")
            self.trajet = _villes_de_louage(t) or self.trajet
            if len(self.trajet) < 2:
                self.trajet = _bouts_de_course(t, self.trajet) or self.trajet
        if re.search(r"\btrains?\b|\bsncft\b|\bgare\b", t):
            self.intentions.add("train")
            if len(self.trajet) < 2:
                self.trajet = _bouts_de_course(t, self.trajet) or self.trajet
        if re.search(r"\blouages?\b|\btrains?\b|\bsncft\b|\btgm\b|\bmetro\b|\btram|\bferry|\bbateau|\bbac\b|kerkennah"
                     r"|\bnavette|\baeroport|\bairport|\bbus\b|\btranstu\b|\bticket|\bbillet", t):
            self.intentions.add("infos_transport")
        if not louage and re.search(r"\btaxis?\b|\blouages?\b|chauffeur|\bcab\b|\bcompteur", t):
            self.intentions.add("taxi")
            self.trajet = _avec_aeroports(t, self.trajet)
            if len(self.trajet) < 2:  # une adresse quelconque (« avenue Habib-Bourguiba ») n'est pas un lieu connu
                self.trajet = _bouts_de_course(t, self.trajet) or self.trajet
            if m := re.search(r"(\d+(?:[.,]\d+)?)\s*(?:dt|tnd|dinars?)\b", t):
                self.taxi["prix_demande"] = float(m.group(1).replace(",", "."))
            if m := re.search(r"\b(?:a|vers|at|depart a)\s+([01]?\d|2[0-3])\s*(?:h|:)\s*(\d{2})?\b", t):
                self.taxi["heure"] = f"{int(m.group(1)):02d}:{m.group(2) or '00'}"
            if m := re.search(r"\b(\d)\s+(?:grosses?\s+|grandes?\s+|big\s+)?(?:bagages?|valises?|bags?|suitcases?)\b", t):
                self.taxi["bagages"] = int(m.group(1))
        apres = self.instantane()
        return {cle for cle in apres if apres[cle] != avant.get(cle)}

    def _regions_et_destination(self, t: str) -> None:
        region_citee = next((region for region, motif in REGIONS if re.search(motif, t)), None)
        trouvees = []
        for nom in _destinations_connues():
            for m in re.finditer(r"\b" + re.escape(normaliser(nom)) + r"\b", t):
                # « depuis Tunis », « from Tunis » : ville de départ, pas destination.
                if not re.search(r"(?:depuis|from|au depart de|departing from|leaving from|partant de)\s+$", t[:m.start()]):
                    trouvees.append((m.start(), nom))
        nouvelle_region = region_citee
        if trouvees:
            self.destination = max(trouvees)[1]
            nouvelle_region = region_citee or _region_de(self.destination)
        elif region_citee and region_citee != self.region:
            self.destination = None  # nouvelle région sans ville : l'ancienne destination ne vaut plus
        if nouvelle_region and nouvelle_region != self.region:
            if self.region:  # changement de cap : les alternatives d'avant ne s'appliquent plus
                self.alternatives, self.choix, self.derniers_lieux = [], None, []
            self.region = nouvelle_region

    def _dates(self, t: str) -> None:
        try:
            self._dates_sans_controle(t)
        except ValueError:  # date impossible (31/02…) : on ignore plutôt que de planter
            pass

    def _dates_sans_controle(self, t: str) -> None:
        debut = fin = None
        num = r"(\d{1,2})[/.](\d{1,2})(?:[/.](\d{2,4}))?"
        an = lambda a: (str(2000 + int(a)) if a and len(a) == 2 else a)  # noqa: E731  (« 26 » -> 2026)
        if m := re.search(r"\b" + num + r"\s*(?:-|au|to|a|until|jusqu'?au)\s*" + num + r"\b", t):
            # Dates en chiffres, jour/mois à la française : « du 20/11 au 25/11 », « 20/11/2026 - 25/11/2026 »
            debut = _annee(int(m[2]), int(m[1]), an(m[3]) or an(m[6]))
            fin = _annee(int(m[5]), int(m[4]), an(m[6]) or an(m[3]), debut)
        elif m := re.search(r"\b(\d{1,2})(?:er)?\s*" + _M + r"\s*(\d{4})?\s*(?:-|au|to|a|until|jusqu'?au)\s*(\d{1,2})(?:er)?\s*" + _M + r"\s*(\d{4})?", t):
            debut = _annee(MOIS[m[2]], int(m[1]), m[3])
            fin = _annee(MOIS[m[6]], int(m[4]), m[7] or m[3], debut)
        elif m := re.search(r"\b(?:du\s+|from\s+)?(\d{1,2})(?:er)?\s*(?:-|au|to|a|et|and)\s*(\d{1,2})\s*" + _M + r"\s*(\d{4})?", t):
            debut = _annee(MOIS[m[3]], int(m[1]), m[4])
            fin = _annee(MOIS[m[3]], int(m[2]), m[4], debut)
        elif m := re.search(r"\b" + _M + r"\s*(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to|until|through|and)\s*(?:" + _M + r"\s*)?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?", t):
            debut = _annee(MOIS[m[1]], int(m[2]), m[5])
            fin = _annee(MOIS[m[3] or m[1]], int(m[4]), m[5], debut)
        elif m := re.search(r"(\d{4}-\d{2}-\d{2})\s*(?:-|au|to|a|et|and)\s*(\d{4}-\d{2}-\d{2})", t):
            debut, fin = dt.date.fromisoformat(m[1]), dt.date.fromisoformat(m[2])
        elif m := re.search(r"\b(\d{1,2})(?:er)?\s+" + _M + r"\s*(\d{4})?", t):
            debut = _annee(MOIS[m[2]], int(m[1]), m[3])
        elif m := re.search(r"\b" + _M + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s*(\d{4}))?", t):
            debut = _annee(MOIS[m[1]], int(m[2]), m[3])
        elif m := re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t):
            debut = dt.date(int(m[1]), int(m[2]), int(m[3]))
        elif m := re.search(r"\b(?:le|du|from|on|des|a partir du)\s+" + num + r"\b", t):
            debut = _annee(int(m[2]), int(m[1]), an(m[3]))
        if debut:
            self.date_debut, self.date_fin = debut, fin if fin and fin > debut else None
            if self.date_fin and not re.search(r"\d+\s*-?\s*(?:jours?|days?|nuits?|nights?)", t):
                self.duree_jours = (self.date_fin - self.date_debut).days + 1

    def _duree(self, t: str) -> None:
        if m := re.search(_N + r"\s*-?\s*(jours?|days?|nuits?|nights?)\b", t):
            n = _nombre(m[1])
            self.duree_jours = n + 1 if m[2].startswith(("nuit", "night")) else n
        elif re.search(r"\b(?:une|1|a|one)\s+semaine|\b(?:a|one)\s+week\b", t):
            self.duree_jours = 7
        elif re.search(r"\bweek[\s-]?end\b", t):
            self.duree_jours = 2
        if self.date_debut and self.duree_jours and not self.date_fin:
            self.date_fin = self.date_debut + dt.timedelta(days=max(self.duree_jours - 1, 1))

    def _voyageurs(self, t: str) -> None:
        if m := re.search(r"\b" + _N + r"\s*(?:adultes?|personnes?|voyageurs?|adults?|people|persons?|travell?ers?|pax)\b", t):
            self.adultes = _nombre(m[1])
        elif re.search(r"\b(?:en couple|a deux|a 2|for two|for 2|couple|ma (?:femme|copine|compagne)|mon (?:mari|copain|compagnon)|my (?:wife|husband|partner|girlfriend|boyfriend))\b", t):
            self.adultes = 2
        elif re.search(r"\b(?:seule?|solo|alone|by myself)\b", t):
            self.adultes = 1
        if m := re.search(r"\b" + _N + r"\s*(?:enfants?|kids?|children|child)\b", t):
            self.enfants = _nombre(m[1])

    def _budget(self, t: str) -> None:
        derniere = None
        for gamme, motif in GAMMES:
            for m in re.finditer(motif, t):
                if derniere is None or m.start() > derniere[0]:
                    derniere = (m.start(), gamme)
        if derniere:
            self.gamme = derniere[1]
            if re.search(r"budget|\bcheap|pas cher|economique|\bmoderate|bon marche|\blow\b", t):
                self.budget = derniere[1]
        if m := re.search(r"(?:(\$|€)\s*(\d[\d\s.,]*\d|\d))|(?:(\d[\d\s.,]*\d|\d)\s*(€|\$|euros?|eur|tnd|dt|dinars?|usd|dollars?)\b)", t):
            montant = (m[2] or m[3]).replace(" ", "").replace(",", ".")
            try:
                self.budget_montant = float(montant)
            except ValueError:
                return
            self.devise = _DEVISES[(m[1] or m[4]).strip(".")]
            self.budget_par_nuit = bool(re.search(r"(?:par|/|per|a la)\s*(?:nuit|night)", t[m.end():m.end() + 20]))

    def _choix(self, t: str) -> None:
        numero = None
        if m := re.search(r"\b" + _MOTS_ALTERNATIVE + r"\s*(?:n[°o]?\s*)?(\d+|" + "|".join(NOMBRES) + "|" + "|".join(ORDINAUX) + r")\b", t):
            numero = int(m[1]) if m[1].isdigit() else NOMBRES.get(m[1]) or ORDINAUX.get(m[1])
        elif self.alternatives and (m := re.fullmatch(r"\s*(?:la |le |the )?(\d|" + "|".join(ORDINAUX) + r")\s*(?:alternative|option|one)?\s*[.!]?\s*", t)):
            numero = int(m[1]) if m[1].isdigit() else ORDINAUX[m[1]]
        if numero:
            alt = next((a for a in self.alternatives if a["numero"] == numero), None)
            self.choix = alt or {"numero": numero, "titre": None, "lieux": []}

    # ---------------------------------------------------------------- autres sources
    def depuis_outil(self, nom: str, arguments: dict) -> None:
        """Complète l'état avec les paramètres des outils appelés par le modèle."""
        if nom == "offres_hotels":
            try:
                self.date_debut = dt.date.fromisoformat(arguments["date_arrivee"])
                self.date_fin = dt.date.fromisoformat(arguments["date_depart"])
            except (KeyError, ValueError):
                pass
            self.adultes = arguments.get("adultes") or self.adultes
            self.destination = self.destination or arguments.get("destination")
        elif nom == "rechercher_lieux" and arguments.get("region") and not self.region:
            self.region = arguments["region"]

    def lire_alternatives(self, texte: str) -> None:
        """Mémorise les alternatives numérotées proposées par l'assistant (« Alternative 1 : … »)."""
        lignes = texte.splitlines()
        tetes = []
        for i, ligne in enumerate(lignes):
            m = re.match(r"^[\s#>*_\-\d.)]*" + _MOTS_ALTERNATIVE + r"\s*(?:n[°o]?\s*)?(\d+)\b", normaliser(ligne))
            if m:
                tetes.append((i, int(m[1])))
        if not tetes:
            return
        alternatives = []
        for k, (i, numero) in enumerate(tetes):
            fin = tetes[k + 1][0] if k + 1 < len(tetes) else len(lignes)
            bloc = normaliser(" ".join(lignes[i:fin]))
            titre = re.sub(r"[*#_>`]", "", lignes[i]).strip(" :-–—")
            alternatives.append({"numero": numero, "titre": titre[:120], "lieux": _lieux_cites(bloc)})
        self.alternatives = alternatives

    # ---------------------------------------------------------------- résumés
    def instantane(self) -> dict:
        return {"region": self.region, "destination": self.destination, "dates": (self.date_debut, self.date_fin),
                "duree": self.duree_jours, "adultes": self.adultes, "enfants": self.enfants,
                "budget": (self.budget, self.budget_montant, self.devise, self.budget_par_nuit),
                "gamme": self.gamme, "type": self.type_hebergement, "interets": tuple(self.interets),
                "choix": json.dumps(self.choix, sort_keys=True) if self.choix else None}

    def resume(self) -> str:
        """Bloc ajouté aux consignes du modèle à chaque appel."""
        d = self.affichage()
        lignes = [f"- {cle} : {valeur}" for cle, valeur in d.items()]
        if self.alternatives:
            lignes.append("- Alternatives déjà proposées : " + " ; ".join(
                f"{a['numero']}. {a['titre']}" + (f" (lieux {', '.join(a['lieux'])})" if a["lieux"] else "")
                for a in self.alternatives))
        hypotheses = []
        if not self.adultes:
            hypotheses.append("2 adultes")
        if not self.gamme and not self.budget:
            hypotheses.append("budget moyen")
        texte = "Mémoire du voyage (extraite des messages du voyageur, à jour) :\n" + ("\n".join(lignes) or "- rien encore")
        if hypotheses:
            texte += f"\n- Non précisé, hypothèse par défaut à annoncer : {', '.join(hypotheses)}"
        return texte + "\nNe redemande aucune valeur listée ci-dessus, sauf si elle est contradictoire."

    def affichage(self) -> dict[str, str]:
        """Valeurs connues, en clair (consignes du modèle et bandeau « Votre voyage » de la page)."""
        d = {}
        if self.region:
            d["Région"] = self.region
        if self.destination:
            d["Destination"] = self.destination
        if self.date_debut:
            d["Dates"] = f"du {self.date_debut}" + (f" au {self.date_fin}" if self.date_fin else "")
        if self.duree_jours:
            d["Durée"] = f"{self.duree_jours} jours"
        if self.adultes:
            d["Voyageurs"] = f"{self.adultes} adulte{'s' if self.adultes > 1 else ''}" + (
                f", {self.enfants} enfant{'s' if self.enfants > 1 else ''}" if self.enfants else "")
        if self.budget:
            d["Budget"] = NOMS_GAMMES[self.budget]
        if self.budget_montant:
            d["Montant"] = f"{self.budget_montant:g} {self.devise}" + (" par nuit" if self.budget_par_nuit else "")
        if self.gamme:
            d["Hébergement"] = NOMS_GAMMES[self.gamme] + (f", {self.type_hebergement}" if self.type_hebergement else "")
        elif self.type_hebergement:
            d["Hébergement"] = self.type_hebergement
        if self.interets:
            d["Centres d'intérêt"] = ", ".join(NOMS_INTERETS.get(i, i) for i in self.interets)
        if self.choix:
            d["Choix"] = f"alternative {self.choix['numero']}" + (f" ({self.choix['titre']})" if self.choix.get("titre") else "")
        return d


# --------------------------------------------------------------------------------------------
# Recherches automatiques.
# --------------------------------------------------------------------------------------------
def _destinations_connues() -> list[str]:
    import reservation
    noms = set(rag.DESTINATIONS_HOTELS) | set(reservation.DESTINATIONS) | {l["ville"] for l in LIEUX.values()}
    return sorted(noms, key=len, reverse=True)


_REGION_DES_VILLES = {normaliser(l["ville"]): l["region"] for l in LIEUX.values()}


def _region_de(nom: str) -> str | None:
    """Région d'une ville : celle de la base, sinon celle du site le plus proche de ses coordonnées."""
    import reservation
    if region := _REGION_DES_VILLES.get(normaliser(nom)):
        return region
    coords = next(((la, lo) for n, (_, la, lo) in reservation.DESTINATIONS.items() if normaliser(n) == normaliser(nom)), None)
    if coords is None:
        hotels = rag.HOTELS[rag.HOTELS["destination"].map(normaliser) == normaliser(nom)].dropna(subset=["lat", "lon"])
        if hotels.empty:
            return None
        coords = (hotels["lat"].mean(), hotels["lon"].mean())
    return min(LIEUX.values(), key=lambda l: rag.haversine_km(coords[0], coords[1], l["lat"], l["lon"]))["region"]


def _lieux_cites(texte_normalise: str) -> list[str]:
    """Identifiants des lieux de la base dont un mot distinctif apparaît dans le texte."""
    trouves = []
    for lieu_id, lieu in LIEUX.items():
        mots = {m for m in re.findall(r"[a-z]{4,}", normaliser(lieu["nom"] + " " + lieu["ville"]))} - _STOP_LIEUX
        if any(re.search(r"\b" + m + r"\b", texte_normalise) for m in mots):
            trouves.append(lieu_id)
    return trouves


def _motifs_points() -> list[tuple[re.Pattern, dict]]:
    """Motifs des lieux de la base (mots distinctifs de leur nom) et des stations du Grand Tunis."""
    import transport
    motifs = []
    for lieu_id, lieu in LIEUX.items():
        for mot in set(re.findall(r"[a-z]{4,}", normaliser(lieu["nom"]))) - _STOP_LIEUX - {"tunis", "tunisie"}:
            motifs.append((re.compile(r"\b" + mot + r"\b"), {"id": lieu_id, "nom": lieu["nom"]}))
    for nom in transport.NOMS_STATIONS:
        cle = normaliser(nom)
        if len(cle) >= 4 and cle not in _STOP_LIEUX:
            motifs.append((re.compile(r"\b" + re.escape(cle) + r"\b"), {"station": nom, "nom": nom}))
    # Villes et destinations (« La Marsa », « Hammamet ») : résolues par nom par l'outil de trajet.
    sites_des_villes = {normaliser(l["ville"]): (i, l["nom"]) for i, l in LIEUX.items()}
    for nom in _destinations_connues():
        cle = normaliser(nom)
        if len(cle) >= 4 and cle not in ("tunis",):
            # Ville d'un site de la base (« Aïn Draham ») : on garde le site, utilisable pour la route.
            point = ({"id": sites_des_villes[cle][0], "nom": sites_des_villes[cle][1]} if cle in sites_des_villes
                     else {"texte": nom, "nom": nom})
            motifs.append((re.compile(r"\b" + re.escape(cle) + r"\b"), point))
    return motifs


_MOTIFS_POINTS: list | None = None


_BOUTS = re.compile(
    r"\b(?:de|du|des|depuis|from)\s+(?:l'|la |le |les )?(?P<a>.+?)\s+(?:a|au|aux|vers|jusqu'?\s?a|to|pour)\s+"
    r"(?:l'|la |le |les )?(?P<b>.+?)(?=\s+(?:a|at|vers|pour|le|ce|avec|en)\s+(?:\d|soir|matin|nuit|midi)|\s+(?:le chauffeur|il|elle|on|et|avec)\b"
    r"|\s+\d|[,.?!;]|$)")


def _bouts_de_course(t: str, points: list[dict]) -> list[dict]:
    """Départ et arrivée d'une course de taxi écrits librement (« de l'aéroport à l'avenue X à 12h »).

    Un lieu connu trouvé dans un des deux morceaux est gardé ; sinon le morceau est pris tel quel
    (l'outil de taxi sait chercher une adresse)."""
    debut = re.search(r"\btaxis?\b|\blouages?\b|\bcab\b|chauffeur|\btrains?\b", t)
    m = _BOUTS.search(t, debut.start() if debut else 0)
    if not m:
        return []
    bouts = []
    for groupe in ("a", "b"):
        texte = m.group(groupe).strip(" '")
        connu = [p for p in points if m.start(groupe) <= p["debut"] < m.end(groupe)]
        bouts.append(connu[0] if connu else {"texte": texte, "nom": texte, "debut": m.start(groupe), "fin": m.end(groupe)})
    return bouts if all(len(b["nom"]) >= 3 for b in bouts) else []


def _villes_de_louage(t: str) -> list[dict]:
    """Départ et arrivée d'un louage (« louage de Tunis à Sidi Bouzid ») : villes des tarifs officiels,
    qui priment sur les sites de la base au nom voisin."""
    import donnees_transport
    debut = re.search(r"\blouages?\b", t)
    m = _BOUTS.search(t, debut.start() if debut else 0)
    if not m:
        return []
    villes = [donnees_transport._ville_louage(m.group(g).strip(" '")) for g in ("a", "b")]
    if not all(villes) or villes[0] == villes[1]:
        return []
    return [{"texte": v, "nom": v, "debut": m.start(g), "fin": m.end(g)} for v, g in zip(villes, ("a", "b"))]


def _avec_aeroports(t: str, points: list[dict]) -> list[dict]:
    """Ajoute les aéroports cités (« aéroport de Tunis-Carthage ») ; ils remplacent les noms qu'ils contiennent."""
    import reservation
    aeroports, masque = [], t
    for m in [*re.finditer(r"\b(?:aeroport|airport)\s+(?:de\s+|d'|du\s+|of\s+)?([a-z]+(?:[- ][a-z]+)?)", t),
              *re.finditer(r"\b([a-z]+(?:[- ][a-z]+)?)\s+(?:airport|aeroport)\b", t)]:
        mots = set(re.findall(r"[a-z]+", m.group(1)))
        for nom, _, _ in reservation.AEROPORTS.values():
            if mots & set(re.findall(r"[a-z]+", normaliser(nom))):
                aeroports.append({"texte": "aéroport " + nom, "nom": "aéroport " + nom, "debut": m.start(), "fin": m.end()})
                # « Carthage », « Djerba », la station « L'Aéroport » : ce sont ici des parties du nom de l'aéroport.
                debut = max(0, m.start() - 2)
                masque = masque[:debut] + " " * (m.end() - debut) + masque[m.end():]
                break
    if not aeroports:
        return points
    return sorted(_points_cites(masque) + aeroports, key=lambda p: p["debut"])


def _points_cites(t: str) -> list[dict]:
    """Lieux et stations cités dans le texte normalisé, dans leur ordre d'apparition.

    Quand deux mentions se chevauchent, la plus longue gagne (« Tunis Marine » plutôt que « Tunis »),
    et à longueur égale un lieu de la base passe avant une station du même nom.
    """
    global _MOTIFS_POINTS
    if _MOTIFS_POINTS is None:
        _MOTIFS_POINTS = _motifs_points()
    trouves = []
    for motif, point in _MOTIFS_POINTS:
        for m in motif.finditer(t):
            trouves.append((m.start(), m.end(), "id" not in point, point))
    trouves.sort(key=lambda x: (x[0], -(x[1] - x[0]), x[2]))
    points, fin = [], -1
    for debut, fin_m, _, point in trouves:
        if debut < fin:
            continue  # chevauche une mention déjà retenue
        if points and points[-1]["nom"] == point["nom"]:
            continue
        points.append({**point, "debut": debut, "fin": fin_m})
        fin = fin_m
    return points[:6]


_LIAISON_NOM = r"(?:\s+(?:national|nationale|archeologique|antique|de|du|des|d'|la|le|l'|les))*\s*"


def _dans_un_nom(t: str, debut: int, fin: int, points: list[dict]) -> bool:
    """Vrai si le mot t[debut:fin] fait partie du nom d'un lieu cité (« musée du Bardo »)."""
    for p in points:
        if p["debut"] <= debut < p["fin"]:
            return True
        if p["debut"] >= fin and re.fullmatch(_LIAISON_NOM, t[fin:p["debut"]]):
            return True
    return False


def _compacter(nom: str, contenu: str) -> str:
    """Résultat d'outil raccourci pour le modèle (descriptions coupées, champs utiles)."""
    try:
        donnees = json.loads(contenu)
    except ValueError:
        return contenu[:600]
    if nom == "rechercher_lieux":
        donnees = [{"id": l["id"], "nom": l["nom"], "ville": l["ville"], "region": l["region"],
                    "categories": l["categories"], "duree_visite_h": l["duree_visite_h"],
                    "description": l["description"][:140]} for l in donnees]
    elif nom == "rechercher_hotels":
        donnees = {"hotels": [{k: v for k, v in h.items() if k in ("nom", "destination", "ville", "prix_tnd_nuit",
                    "gamme_prix", "etoiles", "note_indicative", "distance_km", "source") and v is not None}
                   for h in donnees["hotels"]]}
    elif nom == "offres_hotels":
        donnees = {**{k: donnees[k] for k in ("destination", "date_arrivee", "date_depart", "nuits")},
                   "offres": [{k: o[k] for k in ("nom", "prix_nuit_eur", "total_sejour_eur", "vendeur", "note_tripadvisor")}
                              for o in donnees["offres"]]}
    texte = json.dumps(donnees, ensure_ascii=False)
    return texte if len(texte) < 3000 else texte[:3000] + "…"


def _reference_hebergement(etat: EtatVoyage) -> tuple[str | None, str | None]:
    """(lieu de la base près duquel chercher, destination d'hôtels couverte) pour l'hébergement."""
    couvertes = {normaliser(d): d for d in rag.DESTINATIONS_HOTELS}
    if etat.choix and etat.choix.get("lieux"):
        return etat.choix["lieux"][0], None
    if etat.destination and normaliser(etat.destination) in couvertes:
        return None, couvertes[normaliser(etat.destination)]
    if etat.destination:
        lieu = next((i for i, l in LIEUX.items() if normaliser(l["ville"]) == normaliser(etat.destination)), None)
        if lieu:
            return lieu, None
    lieu = next(iter(etat.derniers_lieux), None) or next(
        (i for i, l in LIEUX.items() if l["region"] == etat.region), None)
    return lieu, None


def recherches_automatiques(etat: EtatVoyage, changes: set[str], executer) -> list[dict]:
    """Lance les recherches que l'état rend possibles. `executer(nom, args)` -> (json, erreur).

    Renvoie les recherches faites : [{nom, arguments, resultat, erreur, note}]. Une recherche
    déjà faite avec les mêmes arguments n'est pas relancée, sauf quand le voyageur demande à
    réserver : on lui remet alors les résultats sous les yeux (depuis le cache) au lieu de lui
    redemander ce qu'il a déjà donné.
    """
    faites: list[dict] = []
    reserver = "reservation" in etat.intentions

    def lancer(nom, arguments, note="", forcer=False):
        cle = nom + json.dumps(arguments, sort_keys=True, default=str)
        if cle in etat._deja and not forcer:
            return None
        etat._deja.add(cle)
        contenu, erreur = executer(nom, arguments)
        faites.append({"nom": nom, "arguments": arguments, "resultat": contenu, "erreur": erreur, "note": note})
        return None if erreur else json.loads(contenu)

    # 1. Lieux : région ou destination connue, et quelque chose de nouveau à chercher.
    taxi_demande = "taxi" in etat.intentions and len(etat.trajet) >= 2
    # Question de taxi : seulement la course (pas de lieux ni d'hôtels, qui feraient dévier la réponse).
    if (etat.region or etat.destination) and changes & {"region", "destination", "interets"} and not etat.intentions & {"taxi", "louage", "train", "infos_transport"}:
        requete = " ".join(NOMS_INTERETS.get(i, i) for i in etat.interets) or "incontournables à visiter"
        if etat.destination:
            requete += " " + etat.destination
        args = {"requete": requete, "k": 6}
        if etat.region:
            args["region"] = etat.region
        lieux = lancer("rechercher_lieux", args) or []
        pertinents = [l for l in lieux if l["pertinence"] >= rag.SEUIL_PERTINENCE]
        if etat.region and len(pertinents) < 3:
            for voisine in VOISINES.get(etat.region, []):
                lieux += lancer("rechercher_lieux", {**args, "region": voisine, "k": 4},
                                f"Peu de lieux pertinents en {etat.region} : élargi à la région voisine {voisine}.") or []
            lieux.sort(key=lambda l: l["pertinence"], reverse=True)
        if lieux:
            etat.derniers_lieux = [l["id"] for l in lieux]
            # Itinéraire proposé tout de suite (et tracé sur la carte) dès que la durée est connue.
            meilleurs = [l["id"] for l in lieux if l["pertinence"] >= rag.SEUIL_PERTINENCE] or etat.derniers_lieux
            meilleurs = meilleurs[:min(max(etat.duree_jours or 0, 2), 6)]
            if etat.duree_jours and not etat.choix and len(meilleurs) >= 2:
                lancer("planifier_itineraire", {"lieu_ids": meilleurs, "nb_jours": etat.duree_jours},
                       "Proposition d'itinéraire à partir des lieux les plus pertinents.")

    # 2. Plan de l'alternative choisie.
    if "choix" in changes and etat.choix and len(etat.choix.get("lieux", [])) >= 2:
        lancer("planifier_itineraire", {"lieu_ids": etat.choix["lieux"][:8], "nb_jours": etat.duree_jours or 3})

    # 3. Hébergement : catalogue (prix indicatifs) puis prix en direct si les dates sont à venir.
    lieu_ref, destination = _reference_hebergement(etat)
    question_de_trajet = bool(etat.intentions & {"taxi", "louage", "train"}) or (len(etat.trajet) >= 2 and bool(etat.intentions & {"transport", "route"}))
    if (lieu_ref or destination) and not (question_de_trajet and not reserver) and (
            reserver or changes & {"region", "destination", "gamme", "budget", "dates", "adultes", "choix", "type"}):
        base = ({"pres_de_lieu_id": lieu_ref, "rayon_km": 40} if lieu_ref else {"destination": destination})
        base["k"] = 5
        if etat.budget_montant and etat.devise == "TND" and etat.budget_par_nuit:
            base["prix_max_tnd"] = etat.budget_montant
        if etat.gamme:
            hotels = lancer("rechercher_hotels", {**base, "gamme_prix": etat.gamme}, forcer=reserver)
            if hotels is not None and not hotels["hotels"]:
                lancer("rechercher_hotels", base,
                       f"Aucun hôtel « {NOMS_GAMMES[etat.gamme]} » répertorié ici : toutes gammes confondues.")
        else:
            hotels = lancer("rechercher_hotels", base, forcer=reserver)
        if hotels is not None and not hotels["hotels"] and lieu_ref:
            lancer("rechercher_hotels", {**base, "rayon_km": 80}, "Rien à 40 km : rayon élargi à 80 km.")
        if etat.date_debut and etat.date_fin and etat.date_debut >= dt.date.today():
            offres = {"destination": lieu_ref or destination, "date_arrivee": str(etat.date_debut),
                      "date_depart": str(etat.date_fin), "adultes": etat.adultes or 2, "k": 5}
            if etat.budget_montant and etat.devise == "EUR" and etat.budget_par_nuit:
                offres["prix_max_eur"] = etat.budget_montant
            lancer("offres_hotels", offres, forcer=reserver)

    # 4. Trajets entre les points cités, segment par segment : transport en commun (Grand Tunis)
    #    si demandé ou possible, sinon route (avec tracé sur la carte).
    points = etat.trajet
    ville = lambda p: LIEUX[p["id"]]["ville"] if "id" in p else (p.get("texte") or p["nom"])  # noqa: E731
    train_ok = False
    if "louage" in etat.intentions and len(points) >= 2:
        lancer("tarif_louage", {"depart": ville(points[0]), "arrivee": ville(points[-1])}, forcer=True)
    if "train" in etat.intentions and len(points) >= 2:
        args = {"depart": ville(points[0]), "arrivee": ville(points[-1])}
        if etat.taxi.get("heure") or (m := re.search(r"\b(?:apres|a partir de|vers|after)\s+([01]?\d|2[0-3])\s*(?:h|:)", normaliser(etat.message))):
            args["apres"] = etat.taxi.get("heure") or f"{int(m.group(1)):02d}:00"
        train = lancer("horaires_train", args, forcer=True)
        train_ok = bool(train and train["trains"])
    if "infos_transport" in etat.intentions and not taxi_demande and etat.message:
        lancer("rechercher_infos_transport", {"question": etat.message, "k": 4}, forcer=True)
    if taxi_demande:
        a, b = points[0], points[-1]
        cle = lambda p: p.get("id") or p.get("station") or p["texte"]  # noqa: E731
        lancer("estimer_taxi", {"depart": cle(a), "arrivee": cle(b), **etat.taxi}, forcer=True)
    elif len(points) >= 2 and etat.intentions & {"transport", "route"} and not train_ok and "louage" not in etat.intentions:
        cle = lambda p: p.get("id") or p.get("station") or p["texte"]  # noqa: E731
        for a, b in list(zip(points, points[1:]))[:4]:
            ok = False
            if "transport" in etat.intentions or ("id" not in a or "id" not in b):
                ok = lancer("trajet_transport_commun", {"depart": cle(a), "arrivee": cle(b)}, forcer=True) is not None
            if not ok and "id" in a and "id" in b:
                lancer("calculer_trajet", {"depart_id": a["id"], "arrivee_id": b["id"]},
                       "" if "transport" not in etat.intentions else
                       "Hors du réseau de métro et de train du Grand Tunis : trajet par la route.", forcer=True)
        lieux_ids = [p["id"] for p in points if "id" in p]
        if "route" in etat.intentions and len(lieux_ids) >= 3:
            lancer("planifier_itineraire", {"lieu_ids": lieux_ids, "nb_jours": etat.duree_jours or 1,
                                            "depart_id": lieux_ids[0]}, forcer=True)

    if etat.conversion:
        lancer("convertir_devise", etat.conversion, forcer=True)

    # 5. Location de voiture, si demandée et si l'on connaît les dates.
    if "voiture" in etat.intentions and etat.date_debut and etat.date_fin and (lieu_ref or destination):
        lancer("location_voiture", {"lieu": lieu_ref or destination, "date_debut": str(etat.date_debut),
                                    "date_fin": str(etat.date_fin)}, forcer=True)
    for f in faites:
        f["resume"] = _compacter(f["nom"], f["resultat"]) if not f["erreur"] else f["resultat"]
    return faites


_MOTS_ANGLAIS = re.compile(r"\b(?:how|what|where|when|which|the|is|are|from|to|much|many|can|could|would|i|my|me|"
                           r"please|want|need|price|cost|train|hotel|trip|days?|near|best)\b")
_MOTS_FRANCAIS = re.compile(r"\b(?:le|la|les|des|du|de|un|une|est|sont|pour|avec|je|mon|ma|quel|quelle|combien|"
                            r"comment|ou|et|a|au|aux|prix|veux|voudrais)\b")


def langue_du_message(message: str) -> str | None:
    """« anglais » ou « arabe » quand le message est clairement dans cette langue (sinon None : français)."""
    if re.search(r"[؀-ۿ]", message):
        return "arabe"
    t = normaliser(message)
    if len(_MOTS_ANGLAIS.findall(t)) >= 2 and len(_MOTS_ANGLAIS.findall(t)) > len(_MOTS_FRANCAIS.findall(t)):
        return "anglais"
    return None


def bloc_pour_le_modele(etat: EtatVoyage, faites: list[dict], changes: set[str] = frozenset()) -> str | None:
    """Texte ajouté au message du voyageur : alternative désignée et résultats réels obtenus."""
    morceaux = []
    if etat.choix and "choix" in changes:
        c = etat.choix
        if c.get("titre"):
            morceaux.append(f"Le voyageur désigne l'alternative {c['numero']} proposée plus haut : « {c['titre']} »"
                            + (f" (lieux {', '.join(c['lieux'])})." if c["lieux"] else "."))
        elif not etat.alternatives:
            morceaux.append(f"Le voyageur parle de l'alternative {c['numero']}, mais aucune alternative numérotée "
                            "n'a été proposée : propose-en, numérotées « Alternative 1 : … ».")
    if "taxi" in etat.intentions:
        taxi = next((f for f in faites if f["nom"] == "estimer_taxi"), None)
        if taxi and not taxi["erreur"]:
            morceaux.append("Question de TAXI : réponds tout de suite, en 4 à 6 lignes, avec les résultats ci-dessous : "
                            "prix du taxi jaune au compteur (fourchette en DT), durée, verdict si un prix est cité, "
                            "puis deux conseils. Ne pose aucune question, ne propose ni itinéraire, ni hôtel, ni "
                            "application. La fiche des prix et la course animée s'affichent à côté de ta réponse.")
        elif taxi:
            morceaux.append("Question de TAXI, mais un des lieux est introuvable (voir l'échec ci-dessous) : dis-le en "
                            "une phrase et demande seulement la ville ou un lieu connu tout proche. Rien d'autre.")
        else:
            morceaux.append("Question de TAXI dont le départ ou l'arrivée manque : demande seulement ce point "
                            "(une question). Ne propose ni itinéraire ni hôtel.")
    elif "louage" in etat.intentions:
        lou = next((f for f in faites if f["nom"] == "tarif_louage"), None)
        if lou and not lou["erreur"]:
            morceaux.append("Question de LOUAGE : réponds directement avec le prix officiel de la place ci-dessous, "
                            "recopié tel quel en DT (jamais recalculé), la source, puis une ou deux infos pratiques "
                            "des fiches. S'il n'y a pas de tarif publié, dis-le simplement et ne donne AUCUN prix, "
                            "même approximatif. Les prix cités dans les fiches pratiques sont anciens : ne les "
                            "reprends jamais. Aucune question de relance.")
        elif lou:
            morceaux.append("Question de LOUAGE, mais une ville est inconnue (voir l'échec ci-dessous) : demande "
                            "seulement le nom de la ville. Ne donne AUCUN prix, même approximatif (les prix des "
                            "fiches pratiques sont anciens).")
        elif re.search(r"prix|combien|tarif|cout|coute|price|cost", normaliser(etat.message)):
            morceaux.append("Question de prix de LOUAGE dont la ville de départ ou d'arrivée manque : demande "
                            "seulement ce point.")
    elif "train" in etat.intentions and any(f["nom"] == "horaires_train" and not f["erreur"] for f in faites):
        morceaux.append("Question de TRAIN : donne directement les départs, arrivées et durées ci-dessous (horaires "
                        "SNCFT relevés à la date indiquée, à confirmer en gare). Aucune question de relance.")
    elif len(etat.trajet) >= 2 and etat.intentions & {"transport", "route"}:
        morceaux.append("Le voyageur pose une question de TRAJET (" + " → ".join(p["nom"] for p in etat.trajet)
                        + ") : réponds sur ce trajet, segment par segment (lignes, direction, correspondances, "
                          "durées ou kilomètres), à partir des calculs ci-dessous. Ne propose pas de programme "
                          "de plusieurs jours. La fiche du trajet et la carte s'affichent à côté de ta réponse.")
    if "devise" in etat.intentions:
        conv = next((f for f in faites if f["nom"] == "convertir_devise"), None)
        if conv and not conv["erreur"]:
            morceaux.append("Question de CONVERSION : donne tout de suite le résultat ci-dessous (montant converti, taux "
                            "du jour) en une ou deux phrases, avec la remarque sur la marge des bureaux de change. "
                            "Ne redemande pas les devises, ne pose aucune question.")
        elif conv:
            morceaux.append("Question de CONVERSION, mais le taux du jour est indisponible (voir l'échec) : dis-le "
                            "simplement, sans inventer de taux.")
    if any(f["nom"] == "rechercher_infos_transport" and f["resultat"] != "[]" and not f["erreur"] for f in faites):
        morceaux.append("Des fiches pratiques de transport sont jointes : réponds concrètement avec leur contenu "
                        "(où aller, comment faire, durée, conseils), en quelques lignes, puis cite le lien de la "
                        "fiche. Ne renvoie pas seulement au lien. N'invente aucun horaire ni tarif absent des résultats.")
    if "reservation" in etat.intentions or "voiture" in etat.intentions:
        if etat.date_debut and etat.date_fin:
            morceaux.append(f"Le voyageur veut réserver. Ses dates sont DÉJÀ connues : du {etat.date_debut} au "
                            f"{etat.date_fin}, {etat.adultes or 2} adulte(s). Ne les redemande pas : présente les "
                            "offres du moment ci-dessous ; les boutons de réservation s'affichent sous ta réponse. "
                            "Les prix de offres_hotels sont relevés à l'instant (en euros) : ne dis pas qu'ils datent "
                            "d'avril 2025, seule la date du catalogue rechercher_hotels est ancienne.")
        else:
            morceaux.append("Le voyageur veut réserver mais ses dates de séjour sont inconnues : donne les hôtels "
                            "du catalogue ci-dessous, puis demande uniquement les dates (une seule question).")
    if faites:
        morceaux.append("Recherches exécutées automatiquement par l'application pour ce message (résultats réels, "
                        "à exploiter sans relancer les mêmes outils) :")
        for f in faites:
            ligne = f"• {f['nom']}({json.dumps(f['arguments'], ensure_ascii=False)})"
            if f["note"]:
                ligne += f" — {f['note']}"
            morceaux.append(ligne + (" → ÉCHEC : " if f["erreur"] else " → ") + f["resume"])
    langue = langue_du_message(etat.message) or "français"
    if langue != "français" and morceaux:
        # Le bloc est en français : sans cette consigne, le petit modèle répond en français.
        morceaux.insert(0, f"LANGUE : le voyageur écrit en {langue}. Toute ta réponse doit être en {langue} "
                           "(les consignes ci-dessous sont en français, pas ta réponse).")
    elif langue == "français" and etat.langue_precedente != "français":
        # Retour au français après un message en anglais ou en arabe : sinon le modèle garde l'autre langue.
        morceaux.insert(0, "LANGUE : le voyageur écrit de nouveau en français. Réponds en français, "
                           "même si les échanges précédents étaient dans une autre langue.")
    etat.langue_precedente = langue
    return "[Contexte ajouté par l'application]\n" + "\n".join(morceaux) if morceaux else None
