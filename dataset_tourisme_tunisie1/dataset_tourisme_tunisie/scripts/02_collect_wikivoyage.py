"""
Récupère les guides Wikivoyage (FR et EN) des destinations tunisiennes et les découpe
en chunks prêts pour le RAG. Licence : CC BY-SA 4.0 (attribution + même licence).

C'est la source "texte de guide de voyage" la plus propre juridiquement : contenu libre,
écrit par des voyageurs, structuré en sections (Voir, Faire, Acheter, Manger, Dormir,
Aller, Circuler).

Usage :
    pip install requests mwparserfromhell
    python 02_collect_wikivoyage.py
Sortie : data/wikivoyage_chunks.jsonl
"""
import json
import re
import time
from pathlib import Path

import mwparserfromhell
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "wikivoyage_chunks.jsonl"
HEADERS = {"User-Agent": "TunisiaTourismRAG/0.1 (projet étudiant ESPRIT)"}

PAGES = {
    "fr": ["Tunisie", "Tunis", "Carthage", "Sidi Bou Saïd", "Bizerte", "Tabarka", "Aïn Draham",
           "Dougga", "Le Kef", "Hammamet", "Nabeul", "Kélibia", "Cap Bon", "Sousse", "Monastir",
           "Mahdia", "El Jem", "Kairouan", "Sbeïtla", "Sfax", "Kerkennah", "Djerba", "Houmt Souk",
           "Zarzis", "Gabès", "Matmata", "Tataouine", "Douz", "Ksar Ghilane", "Tozeur", "Nefta",
           "Tamerza", "Gafsa", "Zaghouan", "Jendouba"],
    "en": ["Tunisia", "Tunis", "Carthage", "Sidi Bou Said", "Bizerte", "Tabarka", "Ain Draham",
           "Dougga", "El Kef", "Hammamet", "Nabeul", "Kelibia", "Cap Bon", "Sousse", "Monastir",
           "Mahdia", "El Djem", "Kairouan", "Sbeitla", "Sfax", "Kerkennah", "Djerba", "Houmt Souk",
           "Zarzis", "Gabès", "Matmata", "Tataouine", "Douz", "Ksar Ghilane", "Tozeur", "Nefta",
           "Tamerza", "Gafsa"],
}

SECTION_TYPE = {  # normalise les titres de sections FR/EN
    "comprendre": "contexte", "understand": "contexte",
    "aller": "acces", "get in": "acces", "circuler": "transport", "get around": "transport",
    "voir": "a_voir", "see": "a_voir", "faire": "activites", "do": "activites",
    "acheter": "shopping", "buy": "shopping", "manger": "restaurants", "eat": "restaurants",
    "boire un verre / sortir": "sorties", "drink": "sorties",
    "se loger": "hebergement", "sleep": "hebergement",
    "sécurité": "securite", "stay safe": "securite", "aux environs": "environs", "go next": "environs",
}


def fetch_wikitext(lang, title):
    url = f"https://{lang}.wikivoyage.org/w/api.php"
    params = {"action": "parse", "page": title, "prop": "wikitext", "format": "json", "redirects": 1}
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    data = r.json()
    if "error" in data:
        return None, None
    return data["parse"]["title"], data["parse"]["wikitext"]["*"]


def clean(text):
    code = mwparserfromhell.parse(text)
    # Les "listings" ({{listing|name=…|content=…}}) contiennent les lieux : on les garde lisibles
    for tpl in code.filter_templates():
        name = str(tpl.name).strip().lower()
        if name in {"listing", "see", "do", "buy", "eat", "drink", "sleep", "voir", "faire",
                    "acheter", "manger", "sortir", "se loger", "marker"}:
            parts = []
            for key in ("name", "nom", "alt", "content", "description", "hours", "horaire", "price", "prix"):
                if tpl.has(key):
                    val = str(tpl.get(key).value).strip()
                    if val:
                        parts.append(val)
            try:
                code.replace(tpl, " — ".join(parts))
            except ValueError:
                pass
    plain = code.strip_code()
    plain = re.sub(r"\n{3,}", "\n\n", plain)
    return plain.strip()


def split_sections(wikitext):
    parts = re.split(r"^(==+)\s*(.+?)\s*\1\s*$", wikitext, flags=re.M)
    yield "introduction", parts[0]
    for i in range(1, len(parts), 3):
        yield parts[i + 1], parts[i + 2]


def chunk(text, max_chars=1500):
    paras, buf = text.split("\n\n"), ""
    for p in paras:
        if len(buf) + len(p) > max_chars and buf:
            yield buf.strip()
            buf = ""
        buf += p + "\n\n"
    if buf.strip():
        yield buf.strip()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for lang, titles in PAGES.items():
            for title in titles:
                real_title, wikitext = fetch_wikitext(lang, title)
                if not wikitext:
                    print(f"[absent] {lang}:{title}")
                    continue
                for section, body in split_sections(wikitext):
                    txt = clean(body)
                    if len(txt) < 80:
                        continue
                    for i, c in enumerate(chunk(txt)):
                        f.write(json.dumps({
                            "id": f"wv-{lang}-{real_title}-{section}-{i}",
                            "destination": real_title,
                            "langue": lang,
                            "section": section,
                            "type": SECTION_TYPE.get(section.lower(), "autre"),
                            "texte": c,
                            "source": f"https://{lang}.wikivoyage.org/wiki/{real_title.replace(' ', '_')}",
                            "licence": "CC BY-SA 4.0",
                        }, ensure_ascii=False) + "\n")
                        n += 1
                print(f"[ok] {lang}:{real_title}")
                time.sleep(0.5)
    print(f"{n} chunks écrits dans {OUT}")


if __name__ == "__main__":
    main()
