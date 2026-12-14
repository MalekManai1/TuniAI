"""Gemma 4 exécuté sur cette machine, avec décodage spéculatif MTP (multi-token prediction).

Activation :  CHATBOT_MOTEUR=local  dans .env (sinon le chatbot utilise l'API Gemini).
Installation :  pip install -r requirements-local.txt   (PyTorch CUDA, Transformers, Accelerate)

Modèles (Apache 2.0, téléchargés une fois dans le cache Hugging Face) :
- cible : google/gemma-4-E2B-it (~10 Go en bf16 ; avec 4 Go de VRAM, une partie reste en RAM) ;
- brouillon MTP : google/gemma-4-E2B-it-assistant (~160 Mo, 4 couches) qui propose plusieurs
  tokens d'avance, vérifiés en un seul passage par la cible. Le texte produit est identique à
  celui de la cible seule ; seule la vitesse change. CHATBOT_MTP=0 le désactive (comparaison).

Ce module expose appeler_local(corps) et appeler_local_flux(corps), qui prennent le même corps
de requête que l'API Gemini (systemInstruction, contents, tools) et renvoient la même forme de
réponse : l'agent (agent.py) fonctionne sans changement avec l'un ou l'autre moteur.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

MODELE = os.environ.get("CHATBOT_MODELE_LOCAL", "google/gemma-4-E2B-it")
BROUILLON = os.environ.get("CHATBOT_BROUILLON_LOCAL", MODELE + "-assistant")
MTP = os.environ.get("CHATBOT_MTP", "1") != "0"
# 4 bits (bitsandbytes) par défaut : en bf16, E2B ne tient pas dans 4 Go et tourne sur le processeur.
QUATRE_BITS = os.environ.get("CHATBOT_LOCAL_4BITS", "1") == "1"
VRAM_MAX = os.environ.get("CHATBOT_VRAM_MAX", "3.3GiB")  # RTX 2050 : 4 Go, on garde une marge
MAX_TOKENS = int(os.environ.get("CHATBOT_MAX_TOKENS_LOCAL", "1024"))
NOM = f"{MODELE.split('/')[-1]} en local" + (" + MTP" if MTP else "")

GUILLEMET = '<|"|>'
_charge = threading.Lock()
_modeles: dict = {}
DERNIERE_MESURE: dict = {}  # tokens, secondes, tokens/s de la dernière génération
MESURES: list[dict] = []  # toutes les générations depuis le lancement


# --------------------------------------------------------------------------------------------
# Lecture de la sortie de Gemma 4 : réflexion <|channel>…<channel|>, appels d'outils
# <|tool_call>call:nom{cle:<|"|>texte<|"|>,n:5}<tool_call|>.
# --------------------------------------------------------------------------------------------
def _valeur(s: str, i: int):
    """Lit une valeur au format des arguments Gemma 4 à partir de s[i] ; renvoie (valeur, fin)."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if s.startswith(GUILLEMET, i):
        fin = s.index(GUILLEMET, i + len(GUILLEMET))
        return s[i + len(GUILLEMET):fin], fin + len(GUILLEMET)
    if s[i] == "{":
        objet, i = {}, i + 1
        while s[i] != "}":
            if s[i] in ", \n":
                i += 1
                continue
            if s.startswith(GUILLEMET, i):
                cle, i = _valeur(s, i)
            else:
                deux_points = s.index(":", i)
                cle, i = s[i:deux_points].strip(), deux_points
            i = s.index(":", i) + 1
            objet[cle], i = _valeur(s, i)
        return objet, i + 1
    if s[i] == "[":
        liste, i = [], i + 1
        while s[i] != "]":
            if s[i] in ", \n":
                i += 1
                continue
            v, i = _valeur(s, i)
            liste.append(v)
        return liste, i + 1
    fin = i
    while fin < len(s) and s[fin] not in ",}]":
        fin += 1
    brut = s[i:fin].strip()
    if brut in ("true", "false"):
        return brut == "true", fin
    if brut == "null":
        return None, fin
    try:
        return (float(brut) if any(c in brut for c in ".eE") else int(brut)), fin
    except ValueError:
        return brut, fin


APPEL = re.compile(r"<\|tool_call>call:([\w.-]+)(\{.*?\})<tool_call\|>", re.S)
REFLEXION = re.compile(r"<\|channel>.*?(<channel\|>|$)", re.S)
JETONS = re.compile(r"<turn\|>|<\|turn>model\n?|<eos>|<end_of_turn>|<\|tool_response>.*$", re.S)


def analyser_sortie(texte: str) -> list[dict]:
    """Convertit la sortie brute de Gemma 4 en parties au format Gemini (text / functionCall)."""
    texte = REFLEXION.sub("", texte)
    parties, appels = [], []
    for m in APPEL.finditer(texte):
        try:
            arguments, _ = _valeur(m.group(2), 0)
        except (ValueError, IndexError):
            arguments = {}
        appels.append({"functionCall": {"name": m.group(1), "args": arguments}})
    visible = JETONS.sub("", APPEL.sub("", texte)).strip()
    if visible:
        parties.append({"text": visible})
    return parties + appels


# --------------------------------------------------------------------------------------------
# Conversion de la requête au format Gemini vers les messages du gabarit Gemma 4.
# --------------------------------------------------------------------------------------------
def _schema(schema):
    """Types JSON Schema en minuscules (l'API Gemini les veut en majuscules)."""
    if isinstance(schema, list):
        return [_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: v.lower() if k == "type" and isinstance(v, str) else _schema(v) for k, v in schema.items()}


def convertir(corps: dict) -> tuple[list[dict], list[dict]]:
    """(messages, outils) pour processor.apply_chat_template."""
    messages = []
    systeme = " ".join(p.get("text", "") for p in (corps.get("systemInstruction") or {}).get("parts", []))
    if systeme:
        messages.append({"role": "system", "content": systeme})
    numero = 0
    for contenu in corps.get("contents", []):
        parties = contenu.get("parts", [])
        if contenu.get("role") == "model":
            texte = "".join(p["text"] for p in parties if "text" in p and not p.get("thought"))
            appels = []
            for p in parties:
                if "functionCall" in p:
                    numero += 1
                    appels.append({"id": f"appel{numero}", "type": "function",
                                   "function": {"name": p["functionCall"]["name"],
                                                "arguments": p["functionCall"].get("args") or {}}})
            message = {"role": "assistant", "content": texte}
            if appels:
                # Préambule (« Appelons la fonction… ») retiré : renvoyé avec les appels, il fait
                # répondre <eos> à E2B après le résultat de l'outil (observé à chaque essai).
                message["content"] = ""
                message["tool_calls"] = appels
            messages.append(message)
            continue
        reponses = [p["functionResponse"] for p in parties if "functionResponse" in p]
        if reponses:
            # Les réponses suivent le message assistant qui contient les appels, dans le même ordre.
            appels = messages[-1].get("tool_calls", []) if messages else []
            for k, r in enumerate(reponses):
                messages.append({"role": "tool", "name": r["name"],
                                 "tool_call_id": appels[k]["id"] if k < len(appels) else r["name"],
                                 "content": json.dumps(r.get("response"), ensure_ascii=False)})
            continue
        textes = []
        for p in parties:
            if "text" in p:
                textes.append(p["text"])
            elif "inlineData" in p:
                textes.append("[Image jointe non lisible par le modèle local : demande au voyageur de la décrire.]")
        messages.append({"role": "user", "content": "\n".join(textes)})
    outils = [{"type": "function", "function": {"name": d["name"], "description": d.get("description", ""),
                                                "parameters": _schema(d.get("parameters", {}))}}
              for bloc in corps.get("tools", []) for d in bloc.get("functionDeclarations", [])]
    return messages, outils


# --------------------------------------------------------------------------------------------
# Modèles et génération.
# --------------------------------------------------------------------------------------------
def _corriger_transformers() -> None:
    """Contourne un bug de Transformers 5.23 : le brouillon MTP de Gemma 4 réutilise le cache de
    la cible dans *toutes* ses couches (num_kv_shared_layers == num_hidden_layers, exigé par
    Gemma4AssistantConfig), mais Gemma4TextConfig.kv_sharing_modes refuse ce cas (« The set of
    layer types producing a cache is different… »). On renvoie alors « reuse » pour chaque couche."""
    from transformers.models.gemma4 import configuration_gemma4 as cg
    original = cg.Gemma4TextConfig.kv_sharing_modes
    if getattr(original, "_corrige", False):
        return

    def modes(self):
        if self.num_kv_shared_layers and self.num_kv_shared_layers >= self.num_hidden_layers:
            return ["reuse"] * self.num_hidden_layers
        return original.fget(self)

    modes._corrige = True
    cg.Gemma4TextConfig.kv_sharing_modes = property(modes)


def _carte_memoire(config, en_ram: list[str]) -> dict:
    """device_map explicite : chaque sous-module sur le GPU (0), sauf ceux de `en_ram`."""
    import torch
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        squelette = AutoModelForCausalLM.from_config(config)
    carte = {}

    def placer(prefixe, module):
        for nom, enfant in module.named_children():
            chemin = f"{prefixe}.{nom}" if prefixe else nom
            if nom in en_ram:
                carte[chemin] = "cpu"
            elif any(chemin_ram in dict(enfant.named_modules()) for chemin_ram in en_ram) or \
                    any(n.split(".")[-1] in en_ram for n, _ in enfant.named_modules() if n):
                placer(chemin, enfant)  # un descendant reste en RAM : on descend d'un niveau
            else:
                carte[chemin] = 0
        for nom, _ in module.named_parameters(recurse=False):
            carte[f"{prefixe}.{nom}" if prefixe else nom] = 0

    placer("", squelette)
    return carte


def _table_par_couche_en_ram(modele) -> None:
    """La table d'embeddings par couche (embed_tokens_per_layer, ~4,7 Go) reste en RAM : par défaut,
    accelerate la recopierait entière sur le GPU à chaque token. Ici on fait la consultation en RAM
    (quelques lignes par token) et seul le résultat part sur le GPU."""
    import torch
    from accelerate.hooks import remove_hook_from_module
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    module = next(mod for nom, mod in modele.named_modules() if nom.endswith("embed_tokens_per_layer"))
    remove_hook_from_module(module)
    cle = next(nom for nom, _ in modele.named_parameters() if nom.endswith("embed_tokens_per_layer.weight"))
    try:  # gros modèles : poids répartis en plusieurs fichiers, avec un index
        index = json.load(open(hf_hub_download(MODELE, "model.safetensors.index.json"), encoding="utf-8"))
        fichier = index["weight_map"][cle]
    except Exception:  # noqa: BLE001  (E2B : un seul fichier)
        fichier = "model.safetensors"
    with safe_open(hf_hub_download(MODELE, fichier), framework="pt", device="cpu") as f:
        poids = f.get_tensor(cle)
    module.weight = torch.nn.Parameter(poids.to(torch.bfloat16), requires_grad=False)
    consulter = module.forward
    module.forward = lambda ids, *a, **k: consulter(ids.to("cpu"), *a, **k).to("cuda", non_blocking=True)
    # Modules image et audio : inutiles en mode texte, et laissés vides (« meta ») par le
    # chargement. Le modèle déduit son appareil de son premier paramètre (celui de l'encodeur
    # d'images) : sans ce retrait, le MTP créerait ses tokens candidats sur « meta ».
    interne = modele.model
    for nom in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(interne, nom, None) is not None:
            remove_hook_from_module(getattr(interne, nom), recurse=True)
            setattr(interne, nom, None)


def charger():
    """Charge (une seule fois) le processeur, la cible et le brouillon MTP."""
    with _charge:
        if _modeles:
            return _modeles
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError("PyTorch/Transformers absents : pip install -r requirements-local.txt") from e
        options = {"dtype": torch.bfloat16, "device_map": "auto"}
        if torch.cuda.is_available() and QUATRE_BITS:
            # Couches de calcul en 4 bits sur le GPU (~1,5 Go) ; restent en RAM, non quantifiés :
            # la table d'embeddings par couche (2,35 Md de paramètres, une simple consultation par
            # token) et les modules image/audio, inutilisés en mode texte.
            from transformers import AutoConfig, BitsAndBytesConfig
            en_ram = ["embed_tokens_per_layer", "vision_tower", "audio_tower", "embed_vision", "embed_audio"]
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=True, llm_int8_skip_modules=en_ram + ["lm_head"])
            options["device_map"] = _carte_memoire(AutoConfig.from_pretrained(MODELE), en_ram)
        elif torch.cuda.is_available():
            options["max_memory"] = {0: VRAM_MAX, "cpu": "20GiB"}
        debut = time.monotonic()
        # Tokenizer seul (texte) : le processeur multimodal demanderait torchvision pour rien.
        _modeles["processeur"] = AutoTokenizer.from_pretrained(MODELE)
        _modeles["cible"] = AutoModelForCausalLM.from_pretrained(MODELE, **options).eval()
        if torch.cuda.is_available() and QUATRE_BITS:
            _table_par_couche_en_ram(_modeles["cible"])
            # Tout le reste est sur le GPU : les crochets d'accelerate (recopie des entrées à chaque
            # module) ne servent plus et coûtent ~20 % (9,1 -> 11,0 tok/s mesurés).
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(_modeles["cible"], recurse=True)
        if MTP:
            _corriger_transformers()
            brouillon =AutoModelForCausalLM.from_pretrained(BROUILLON, dtype=torch.bfloat16, device_map="auto").eval()
            # Mesuré sur RTX 2050, E2B en 4 bits (183 tokens) : sans MTP 11,0 tok/s ; MTP 2 tokens
            # proposés 14,9 tok/s ; 4 tokens 10,0 ; 8 tokens 5,3 ; « heuristic » 10,0.
            brouillon.generation_config.num_assistant_tokens = int(os.environ.get("CHATBOT_MTP_TOKENS", "2"))
            brouillon.generation_config.num_assistant_tokens_schedule = "constant"
            _modeles["brouillon"] = brouillon
        print(f"[local] {NOM} chargé en {time.monotonic() - debut:.0f} s", flush=True)
        return _modeles


def _preparer(corps: dict):
    m = charger()
    messages, outils = convertir(corps)
    entrees = m["processeur"].apply_chat_template(
        messages, tools=outils or None, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt")
    import torch
    # Pas m["cible"].device : avec des modules déportés en RAM, il peut valoir « meta ».
    return m, entrees.to("cuda" if torch.cuda.is_available() else "cpu")


def _options(m: dict) -> dict:
    options = {"max_new_tokens": MAX_TOKENS, "do_sample": False}
    if MTP and "brouillon" in m:  # MTP peut être coupé à chaud (outils/mesurer_latence.py)
        options["assistant_model"] = m["brouillon"]
    return options


def _reponse(parties: list[dict]) -> dict:
    return {"candidates": [{"content": {"role": "model", "parts": parties}, "finishReason": "STOP"}]}


def appeler_local(corps: dict) -> dict:
    """Équivalent local de agent.appeler_gemini."""
    import torch
    m, entrees = _preparer(corps)
    debut = time.monotonic()
    with torch.inference_mode():
        sortie = m["cible"].generate(**entrees, **_options(m))
    nouveaux = sortie[0][entrees["input_ids"].shape[1]:]
    _mesurer(len(nouveaux), time.monotonic() - debut, entrees["input_ids"].shape[1])
    brut = m["processeur"].decode(nouveaux, skip_special_tokens=False)
    DERNIERE_MESURE["brut"] = brut
    return _reponse(analyser_sortie(brut))


def appeler_local_flux(corps: dict):
    """Équivalent local de agent.appeler_gemini_flux : le texte visible est produit au fil de l'eau,
    les appels d'outils à la fin (leur balisage n'est jamais montré au voyageur)."""
    import torch
    from transformers import TextIteratorStreamer
    m, entrees = _preparer(corps)
    flux = TextIteratorStreamer(m["processeur"], skip_prompt=True, skip_special_tokens=False)
    erreur: list[BaseException] = []

    def generer():
        try:
            with torch.inference_mode():
                m["cible"].generate(**entrees, **_options(m), streamer=flux)
        except BaseException as e:  # remonté au fil principal
            erreur.append(e)
            flux.end()

    debut = time.monotonic()
    threading.Thread(target=generer, daemon=True).start()
    brut, envoye = "", 0
    for morceau in flux:
        brut += morceau
        visible = _visible(brut)
        if len(visible) > envoye:
            yield _reponse([{"text": visible[envoye:]}])
            envoye = len(visible)
    if erreur:
        raise RuntimeError(f"échec de la génération locale : {erreur[0]}")
    jetons = len(m["processeur"](brut, add_special_tokens=False)["input_ids"])
    _mesurer(jetons, time.monotonic() - debut, entrees["input_ids"].shape[1])
    parties = analyser_sortie(brut)
    texte = next((p["text"] for p in parties if "text" in p), "")
    if len(texte) > envoye:
        yield _reponse([{"text": texte[envoye:]}])
    appels = [p for p in parties if "functionCall" in p]
    if appels:
        yield _reponse(appels)


def _visible(brut: str) -> str:
    """Partie du texte qu'on peut déjà montrer : avant tout balisage spécial, même incomplet."""
    texte = REFLEXION.sub("", brut)
    coupe = texte.find("<|")
    if coupe < 0:
        # « <| » peut être en train d'arriver : on retient un éventuel « < » final.
        coupe = len(texte) - 1 if texte.endswith("<") else len(texte)
    return JETONS.sub("", texte[:coupe]).strip()


def _mesurer(jetons: int, secondes: float, contexte: int) -> None:
    import torch
    if torch.cuda.is_available():
        # Avec 4 Go de VRAM, le cache des générations précédentes finit par déborder sur la
        # mémoire partagée de Windows, bien plus lente : on le libère après chaque réponse.
        DERNIERE_MESURE["pic_vram_go"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    DERNIERE_MESURE.update(jetons=jetons, secondes=round(secondes, 2), contexte=contexte,
                           jetons_par_s=round(jetons / secondes, 1) if secondes else None, mtp=MTP)
    MESURES.append(dict(DERNIERE_MESURE))
    print(f"[local] {jetons} tokens en {secondes:.1f} s ({DERNIERE_MESURE['jetons_par_s']} tok/s), "
          f"contexte {contexte} tokens, MTP {'oui' if MTP else 'non'}, "
          f"pic VRAM {DERNIERE_MESURE.get('pic_vram_go')} Go", flush=True)
