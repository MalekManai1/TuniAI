"""Démonstration du chatbot dans Microsoft Edge (fenêtre visible), pour la montrer et la conserver.

Le script ouvre Edge sur le serveur déjà lancé (http://localhost:8000), tape les questions une à une
dans la zone de saisie, attend chaque réponse, ouvre le panneau « Pourquoi cette réponse ? » et fait
une capture. À la fin il enregistre :
  test_complet/demo_edge/conversation.html   la conversation complète (panneaux XAI ouverts)
  test_complet/demo_edge/conversation.pdf    la même, en PDF
  test_complet/demo_edge/NN_*.png            une capture par réponse
  test_complet/demo_edge/resume.md           durée, réponse et métriques de chaque question
La fenêtre Edge reste ouverte (on peut continuer à poser des questions) jusqu'à ce qu'on la ferme.

Usage :  python demo_edge.py [URL]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "test_complet" / "demo_edge"
SORTIE.mkdir(parents=True, exist_ok=True)
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# (fonction montrée, question, dictée ?) — la dictée est simulée avec la transcription réelle de Whisper.
QUESTIONS = [
    ("Louage : tarif officiel", "Combien coûte le louage de Tunis à Sousse ?", False),
    ("Train : horaires SNCFT", "Quels sont les horaires du train de Tunis à Sousse après 14h ?", False),
    ("Taxi : barème et alerte", "Un taxi de l'aéroport de Carthage à Sidi Bou Saïd à 23h, le chauffeur demande 40 dinars", False),
    ("Métro et TGM", "Comment aller du Bardo à Sidi Bou Saïd en métro ?", False),
    ("Itinéraire et carte", "Propose un week-end de 2 jours autour de Tunis avec des sites antiques", False),
    ("Hôtels", "Trouve-moi un hôtel à Djerba", False),
    ("Devises", "Combien font 300 euros en dinars tunisiens ?", False),
    ("Louage sans tarif publié", "louage de Hammamet à Bizerte", False),
    ("Réponse en anglais", "What should I see in Kairouan?", False),
    ("Voix : correction des lieux", "Combien coûtent le lorage de Tunis à sauce ?", True),
]


def attendre_reponse(driver, delai=900):
    time.sleep(1.5)
    WebDriverWait(driver, delai, poll_frequency=2).until(lambda d: not d.execute_script("return occupe"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    options = webdriver.EdgeOptions()
    options.add_argument("--start-maximized")
    options.add_argument(f"--user-data-dir={SORTIE / 'profil_edge'}")  # profil à part : rien du profil personnel
    options.add_experimental_option("detach", True)  # la fenêtre reste ouverte après le script
    driver = webdriver.Edge(options=options)
    driver.get(URL)
    WebDriverWait(driver, 30).until(lambda d: d.execute_script("return typeof envoyer === 'function'"))
    time.sleep(2)
    lignes = ["# Démonstration dans Microsoft Edge", "", f"Serveur : {URL} · {time.strftime('%d/%m/%Y %H:%M')}", "",
              "| # | Fonction | Question | Durée | Fidélité | Lieux hors contexte |", "|---|---|---|---|---|---|"]
    details = []
    for n, (fonction, question, dictee) in enumerate(QUESTIONS, 1):
        print(f"{n:2}. {fonction} : {question}", flush=True)
        debut = time.time()
        if dictee:
            driver.execute_script("envoyer(arguments[0], true)", question)
        else:
            champ = driver.find_element(By.CSS_SELECTOR, "form.saisie.message input[type=text]")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'}); arguments[0].focus()", champ)
            time.sleep(0.5)
            for morceau in re.findall(r".{1,6}", question):  # frappe visible
                champ.send_keys(morceau)
                time.sleep(0.04)
            champ.send_keys(Keys.ENTER)
        attendre_reponse(driver)
        duree = time.time() - debut
        infos = driver.execute_script("""
            const msgs = [...document.querySelectorAll('#fil .msg')];
            const rep = msgs[msgs.length - 1], user = msgs[msgs.length - 2];
            const xai = rep.querySelector('details.xai');
            if (xai) xai.open = true;
            rep.scrollIntoView({block: 'start'});
            const mesures = [...rep.querySelectorAll('.mesure')].map(m => m.innerText.replace(/\\s+/g, ' ').trim());
            return {texte: rep.innerText.split('Pourquoi cette réponse')[0].trim(),
                    compris: user.querySelector('.compris')?.innerText || null, mesures};
        """)
        time.sleep(1)
        rep = driver.find_elements(By.CSS_SELECTOR, "#fil .msg")[-1]
        nom = f"{n:02d}_{re.sub(r'[^a-z]+', '_', fonction.lower()).strip('_')}.png"
        try:
            rep.screenshot(str(SORTIE / nom))
        except Exception:  # noqa: BLE001  (élément plus grand que l'écran)
            driver.save_screenshot(str(SORTIE / nom))
        fid = next((m for m in infos["mesures"] if "fidélité" in m), "—")
        hors = next((m for m in infos["mesures"] if "hors des résultats" in m), "—")
        lignes.append(f"| {n} | {fonction} | {question} | {duree:.0f} s | {fid.split(' ')[0]} | {hors.split(' ')[0]} |")
        details.append({"n": n, "fonction": fonction, "question": question, "dictee": dictee, "duree_s": round(duree),
                        **infos, "capture": nom})
        print(f"    {duree:.0f} s · {fid} · {infos['texte'][:120]!r}", flush=True)
        (SORTIE / "resultats.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")

    # Conversation complète, panneaux ouverts, sans scripts : lisible hors ligne dans n'importe quel navigateur.
    html = driver.execute_script("""
        const copie = document.documentElement.cloneNode(true);
        copie.querySelectorAll('script').forEach(s => s.remove());
        copie.querySelectorAll('details').forEach(d => d.setAttribute('open', ''));
        copie.querySelectorAll('input').forEach(i => i.setAttribute('value', i.value));
        return '<!DOCTYPE html>\\n' + copie.outerHTML;
    """)
    page = SORTIE / "conversation.html"
    page.write_text(html.replace("<head>", f"<head><base href=\"{URL}/\">", 1), encoding="utf-8")
    lignes += ["", "Captures : un fichier PNG par réponse dans ce dossier. Conversation complète : conversation.html / .pdf.", ""]
    for d in details:
        lignes += [f"## {d['n']}. {d['fonction']}", "", f"**Question{' (dictée)' if d['dictee'] else ''} :** {d['question']}", ""]
        if d["compris"]:
            lignes += [f"**{d['compris']}**", ""]
        lignes += ["**Réponse :**", "", "> " + d["texte"][:1200].replace("\n", "\n> "), "",
                   "**Métriques :** " + " · ".join(d["mesures"]), "", f"![capture]({d['capture']})", ""]
    (SORTIE / "resume.md").write_text("\n".join(lignes), encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={SORTIE / 'profil_pdf'}", f"--print-to-pdf={SORTIE / 'conversation.pdf'}",
                    page.as_uri()], timeout=180)
    print("\nTerminé. Fichiers dans", SORTIE, "\nLa fenêtre Edge reste ouverte pour la démonstration.", flush=True)


if __name__ == "__main__":
    main()
