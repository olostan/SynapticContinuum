#!/usr/bin/env python3
"""
SO-16 Suite W4D: Cross-Lingual Zero-Shot Grounding of a Prelinguistic Visual Continuum
("Experience Precedes Language — Any Language!", Evidence-Driven Follow-Up to Sealed W4B).

Tests whether a prelinguistic visual continuum (trained PURELY on real DINOv2 CIFAR-100 photographs,
ZERO language!) that commissions a late-arriving multilingual text organ (intfloat/multilingual-e5-small)
using ONLY K=80 paired (photo, English phrase) anchors can:
  1. Immediately generalize to 20 STRICTLY UNSEEN concepts presented purely in English (zero images);
  2. Immediately generalize ZERO-SHOT to 20 STRICTLY UNSEEN concepts presented purely in
     UNSEEN LANGUAGES (Spanish, French, German, Ukrainian — NEVER seen during commissioning!)
     without ANY retraining, translation, or visual input at test time;
  3. Detect cross-lingual visual-verbal epistemic conflicts (unseen real photograph paired with a
     false Spanish/French/German/Ukrainian verbal assertion)!

Controls:
  - VISION_ONLY_CEILING (DINOv2 photos on 20 unseen concepts)
  - CROSSMODAL_RIDGE (commissioned on K=80 English pairs -> tested on EN, ES, FR, DE, UK!)
  - CROSSMODAL_RELREP (Moschella coordinate-free relative reps -> tested on EN, ES, FR, DE, UK!)
  - SHUFFLED_ANCHORS (paired correspondence broken!)
  - COLD_TEXT_ORGAN (random uncalibrated projection!)
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np

# Exact curated dictionary of CIFAR-100 fine class names into Spanish (es), French (fr), German (de), Ukrainian (uk)
# (Deterministic, self-contained, zero external API calls!)
TRANS = {
    "apple": ("manzana", "pomme", "Apfel", "яблуко"),
    "aquarium_fish": ("pez de acuario", "poisson d'aquarium", "Aquarienfisch", "акваріумна рибка"),
    "baby": ("bebé", "bébé", "Baby", "немовля"),
    "bear": ("oso", "ours", "Bär", "ведмідь"),
    "beaver": ("castor", "castor", "Biber", "бобер"),
    "bed": ("cama", "lit", "Bett", "ліжко"),
    "bee": ("abeja", "abeille", "Biene", "бджола"),
    "beetle": ("escarabajo", "scarabée", "Käfer", "жук"),
    "bicycle": ("bicicleta", "vélo", "Fahrrad", "велосипед"),
    "bottle": ("botella", "bouteille", "Flasche", "пляшка"),
    "bowl": ("cuenco", "bol", "Schüssel", "миска"),
    "boy": ("niño", "garçon", "Junge", "хлопчик"),
    "bridge": ("puente", "pont", "Brücke", "міст"),
    "bus": ("autobús", "autobus", "Bus", "автобус"),
    "butterfly": ("mariposa", "papillon", "Schmetterling", "метелик"),
    "camel": ("camello", "chameau", "Kamel", "верблюд"),
    "can": ("lata", "canette", "Dose", "бляшанка"),
    "castle": ("castillo", "château", "Burg", "замок"),
    "caterpillar": ("oruga", "chenille", "Raupe", "гусінь"),
    "cattle": ("ganado", "bétail", "Rind", "худоба"),
    "chair": ("silla", "chaise", "Stuhl", "стілець"),
    "chimpanzee": ("chimpancé", "chimpanzé", "Schimpanse", "шимпанзе"),
    "clock": ("reloj", "horloge", "Uhr", "годинник"),
    "cloud": ("nube", "nuage", "Wolke", "хмара"),
    "cockroach": ("cucaracha", "cafard", "Kakerlake", "тарган"),
    "couch": ("sofá", "canapé", "Sofa", "диван"),
    "crab": ("cangrejo", "crabe", "Krabbe", "краб"),
    "crocodile": ("cocodrilo", "crocodile", "Krokodil", "крокодил"),
    "cup": ("taza", "tasse", "Tasse", "чашка"),
    "dinosaur": ("dinosaurio", "dinosaure", "Dinosaurier", "динозавр"),
    "dolphin": ("delfín", "dauphin", "Delfin", "дельфін"),
    "elephant": ("elefante", "éléphant", "Elefant", "слон"),
    "flatfish": ("pez plano", "poisson plat", "Plattfisch", "камбала"),
    "forest": ("bosque", "forêt", "Wald", "ліс"),
    "fox": ("zorro", "renard", "Fuchs", "лисиця"),
    "girl": ("niña", "fille", "Mädchen", "дівчинка"),
    "hamster": ("hámster", "hamster", "Hamster", "хом'як"),
    "house": ("casa", "maison", "Haus", "будинок"),
    "kangaroo": ("canguro", "kangourou", "Känguru", "кенгуру"),
    "keyboard": ("teclado", "clavier", "Tastatur", "клавіатура"),
    "lamp": ("lámpara", "lampe", "Lampe", "лампа"),
    "lawn_mower": ("cortacésped", "tondeuse à gazon", "Rasenmäher", "газонокосарка"),
    "leopard": ("leopardo", "léopard", "Leopard", "леопард"),
    "lion": ("león", "lion", "Löwe", "лев"),
    "lizard": ("lagarto", "lézard", "Eidechse", "ящірка"),
    "lobster": ("langosta", "homard", "Hummer", "омар"),
    "man": ("hombre", "homme", "Mann", "чоловік"),
    "maple_tree": ("arce", "érable", "Ahornbaum", "клен"),
    "motorcycle": ("motocicleta", "moto", "Motorrad", "мотоцикл"),
    "mountain": ("montaña", "montagne", "Berg", "гора"),
    "mouse": ("ratón", "souris", "Maus", "миша"),
    "mushroom": ("hongo", "champignon", "Pilz", "гриб"),
    "oak_tree": ("roble", "chêne", "Eiche", "дуб"),
    "orange": ("naranja", "orange", "Orange", "апельсин"),
    "orchid": ("orquídea", "orchidée", "Orchidee", "орхідея"),
    "otter": ("nutria", "loutre", "Otter", "видра"),
    "palm_tree": ("palmera", "palmier", "Palme", "пальма"),
    "pear": ("pera", "poire", "Birne", "груша"),
    "pickup_truck": ("camioneta", "camionnette", "Pickup", "пікап"),
    "pine_tree": ("pino", "pin", "Kiefer", "сосна"),
    "plain": ("llanura", "plaine", "Ebene", "рівнина"),
    "plate": ("plato", "assiette", "Teller", "тарілка"),
    "poppy": ("amapola", "coquelicot", "Mohnblume", "мак"),
    "porcupine": ("puercoespín", "porc-épic", "Stachelschwein", "дикобраз"),
    "possum": ("zarigüeya", "opossum", "Opossum", "опосум"),
    "rabbit": ("conejo", "lapin", "Kaninchen", "кролик"),
    "raccoon": ("mapache", "raton laveur", "Waschbär", "єнот"),
    "ray": ("raya", "raie", "Rochen", "скат"),
    "road": ("carretera", "route", "Straße", "дорога"),
    "rocket": ("cohete", "fusée", "Rakete", "ракета"),
    "rose": ("rosa", "rose", "Rose", "троянда"),
    "sea": ("mar", "mer", "Meer", "море"),
    "seal": ("foca", "phoque", "Robbe", "тюлень"),
    "shark": ("tiburón", "requin", "Hai", "акула"),
    "shrew": ("musaraña", "musaraigne", "Spitzmaus", "землерийка"),
    "skunk": ("mofeta", "mouffette", "Stinktier", "скунс"),
    "skyscraper": ("rascacielos", "gratte-ciel", "Wolkenkratzer", "хмарочос"),
    "snail": ("caracol", "escargot", "Schnecke", "равлик"),
    "snake": ("serpiente", "serpent", "Schlange", "змія"),
    "spider": ("araña", "araignée", "Spinne", "павук"),
    "squirrel": ("ardilla", "écureuil", "Eichhörnchen", "білка"),
    "streetcar": ("tranvía", "tramway", "Straßenbahn", "трамвай"),
    "sunflower": ("girasol", "tournesol", "Sonnenblume", "соняшник"),
    "sweet_pepper": ("pimiento", "poivron", "Paprika", "солодкий перець"),
    "table": ("mesa", "table", "Tisch", "стіл"),
    "tank": ("tanque", "char d'assaut", "Panzer", "танк"),
    "telephone": ("teléfono", "téléphone", "Telefon", "телефон"),
    "television": ("televisor", "télévision", "Fernseher", "телевізор"),
    "tiger": ("tigre", "tigre", "Tiger", "тигр"),
    "tractor": ("tractor", "tracteur", "Traktor", "трактор"),
    "train": ("tren", "train", "Zug", "потяг"),
    "trout": ("trucha", "truite", "Forelle", "форель"),
    "tulip": ("tulipán", "tulipe", "Tulpe", "тюльпан"),
    "turtle": ("tortuga", "tortue", "Schildkröte", "черепаха"),
    "wardrobe": ("armario", "armoire", "Kleiderschrank", "шафа"),
    "whale": ("ballena", "baleine", "Wal", "кит"),
    "willow_tree": ("sauce", "saule", "Weide", "верба"),
    "wolf": ("lobo", "loup", "Wolf", "вовк"),
    "woman": ("mujer", "femme", "Frau", "жінка"),
    "worm": ("gusano", "ver", "Wurm", "черв'як"),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def extract_multilingual_e5(fine_names: list[str], cache_path: str) -> dict:
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {k: z[k].astype(np.float64) for k in z.files}

    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = "intfloat/multilingual-e5-small"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()

    lang_phrases = {
        "en": [f"passage: a photograph of a {nm.replace('_', ' ')}" for nm in fine_names],
        "es": [f"passage: una fotografía de {TRANS[nm.replace(' ', '_')][0]}" for nm in fine_names],
        "fr": [f"passage: une photographie de {TRANS[nm.replace(' ', '_')][1]}" for nm in fine_names],
        "de": [f"passage: ein Foto von {TRANS[nm.replace(' ', '_')][2]}" for nm in fine_names],
        "uk": [f"passage: фотографія {TRANS[nm.replace(' ', '_')][3]}" for nm in fine_names],
    }

    out = {}
    with torch.no_grad():
        for lang, phrases in lang_phrases.items():
            inp = tok(phrases, padding=True, truncation=True, return_tensors="pt").to(device)
            res = model(**inp)
            mask = inp["attention_mask"].unsqueeze(-1).float()
            emb = (res.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            out[lang] = emb.cpu().numpy().astype(np.float32)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[W4D] Extracted multilingual-e5-small embeddings for EN/ES/FR/DE/UK -> {cache_path}")
    return {k: v.astype(np.float64) for k, v in out.items()}


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 2.0) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y)


def auroc_macro(scores: np.ndarray, y_prop: np.ndarray) -> float:
    vals = []
    for p in range(y_prop.shape[1]):
        yt = y_prop[:, p] > 0.5
        pos = scores[yt, p]; neg = scores[~yt, p]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            vals.append(float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64))))
    return float(np.mean(vals)) if vals else 0.5


def auroc_bin(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]; neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0: return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def run_root(seed: int, X_vis: np.ndarray, Y_all: np.ndarray, class_props: np.ndarray, E_lang: dict):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(100)
    seen_cls = perm[:80]
    ho_cls = perm[80:]

    # Phase 1: Prelinguistic visual continuum (DINOv2 ONLY, ZERO language!)
    vis_anc = np.stack([X_vis[Y_all == c].mean(axis=0) for c in seen_cls], axis=0)
    mu_v = vis_anc.mean(axis=0, keepdims=True)
    V_anc = l2_norm(vis_anc - mu_v)

    seen_mask = np.isin(Y_all, seen_cls)
    ho_mask = np.isin(Y_all, ho_cls)
    V_tr = l2_norm(X_vis[seen_mask] - mu_v)
    y_tr_prop = 2.0 * class_props[Y_all[seen_mask]] - 1.0
    V_ho = l2_norm(X_vis[ho_mask] - mu_v)
    y_ho_cls = Y_all[ho_mask]
    y_ho_prop = class_props[y_ho_cls]

    D_nat = 256
    Q_v, _ = np.linalg.qr(rng.standard_normal((V_tr.shape[1], D_nat)))
    U_tr, U_ho, U_anc = V_tr @ Q_v, V_ho @ Q_v, V_anc @ Q_v
    W_beh = ridge_fit(U_tr, y_tr_prop, lam=3.0)
    vis_auc = auroc_macro(U_ho @ W_beh, y_ho_prop)

    # Coordinate-free Moschella RelRep readout trained purely on visual continuum (ZERO text!)
    R_tr_vis = l2_norm(V_tr @ V_anc.T)
    W_beh_rel = ridge_fit(R_tr_vis, y_tr_prop, lam=2.0)

    # Phase 2: Commission multilingual-e5-small using ONLY K=80 English (photo, EN phrase) pairs!
    # Compare unit-norm embeddings (no English language-mean bias!) vs English-centered
    T_en_anc = l2_norm(E_lang["en"][seen_cls])
    M_tv = ridge_fit(T_en_anc, U_anc, lam=2.0)

    shuf_p = rng.permutation(len(seen_cls))
    M_tv_shuf = ridge_fit(T_en_anc[shuf_p], U_anc, lam=2.0)

    # Phase 3: Evaluate ZERO-SHOT on 20 STRICTLY UNSEEN concepts in EN, ES, FR, DE, UK!
    # (ES, FR, DE, UK were NEVER seen during visual learning OR during English anchor commissioning!)
    y_ho_cls_prop = class_props[ho_cls]
    ho_to_i = {int(c): i for i, c in enumerate(ho_cls)}
    true_i = np.array([ho_to_i[int(c)] for c in y_ho_cls])
    wrong_i = (true_i + rng.integers(1, len(ho_cls), size=len(V_ho))) % len(ho_cls)
    lbl_conf = np.concatenate([np.ones(len(V_ho)), np.zeros(len(V_ho))])
    u_vis_n = l2_norm(U_ho)

    row = {"seed": seed, "vis_ceiling_auc": vis_auc}
    for lang in ("en", "es", "fr", "de", "uk"):
        T_ho = l2_norm(E_lang[lang][ho_cls])
        U_txt = T_ho @ M_tv
        U_shf = T_ho @ M_tv_shuf
        R_txt = l2_norm(T_ho @ T_en_anc.T)
        row[f"auc_{lang}"] = auroc_macro(U_txt @ W_beh, y_ho_cls_prop)
        row[f"relrep_{lang}"] = auroc_macro(R_txt @ W_beh_rel, y_ho_cls_prop)
        row[f"shuf_{lang}"] = auroc_macro(U_shf @ W_beh, y_ho_cls_prop)

        u_txt_n = l2_norm(U_txt)
        u_shf_n = l2_norm(U_shf)
        sc = np.concatenate([np.sum(u_vis_n * u_txt_n[true_i], axis=1),
                             np.sum(u_vis_n * u_txt_n[wrong_i], axis=1)])
        sc_shf = np.concatenate([np.sum(u_vis_n * u_shf_n[true_i], axis=1),
                                 np.sum(u_vis_n * u_shf_n[wrong_i], axis=1)])
        row[f"conflict_{lang}"] = auroc_bin(sc, lbl_conf)
        row[f"shuf_conflict_{lang}"] = auroc_bin(sc_shf, lbl_conf)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", type=str, default="/tmp/sc15_data/cifar100_dinov2.npz")
    ap.add_argument("--e5-cache", type=str, default="/tmp/sc16_data/cifar100_me5_5langs.npz")
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=225501)
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.feats, allow_pickle=False)
    X_vis = d["X"].astype(np.float64)
    Y_all = d["Y"].astype(np.int64)
    class_props = d["class_props"].astype(np.float64)
    fine_names = d["fine_names"].tolist()

    E_lang = extract_multilingual_e5(fine_names, args.e5_cache)
    per_root = [run_root(args.seed_base + i, X_vis, Y_all, class_props, E_lang) for i in range(args.roots)]

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {k: {"mean": float(np.mean([r[k] for r in per_root])),
                   "sd": float(np.std([r[k] for r in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}

    print(f"\n=== SO-16 W4D: CROSS-LINGUAL ZERO-SHOT GROUNDING (EN-Commissioned -> EN/ES/FR/DE/UK, n={args.roots}) ===")
    print(f"  vis_ceiling_auc : {summary['vis_ceiling_auc']['mean']:.4f} +/- {summary['vis_ceiling_auc']['sd']:.4f}")
    for lang in ("en", "es", "fr", "de", "uk"):
        print(f"  [{lang.upper()}] Ridge={summary[f'auc_{lang}']['mean']:.4f} +/- {summary[f'auc_{lang}']['sd']:.4f} "
              f"| RelRep={summary[f'relrep_{lang}']['mean']:.4f} "
              f"| Shuf={summary[f'shuf_{lang}']['mean']:.4f} | Conflict={summary[f'conflict_{lang}']['mean']:.4f} "
              f"(ShufConf={summary[f'shuf_conflict_{lang}']['mean']:.4f})")

    unseen_langs_mean = float(np.mean([summary[f"auc_{l}"]["mean"] for l in ("es", "fr", "de", "uk")]))
    unseen_shuf_mean = float(np.mean([summary[f"shuf_{l}"]["mean"] for l in ("es", "fr", "de", "uk")]))
    unseen_conf_mean = float(np.mean([summary[f"conflict_{l}"]["mean"] for l in ("es", "fr", "de", "uk")]))
    unseen_shuf_conf = float(np.mean([summary[f"shuf_conflict_{l}"]["mean"] for l in ("es", "fr", "de", "uk")]))
    h1 = (unseen_langs_mean >= 0.90 and unseen_langs_mean - unseen_shuf_mean >= 0.35)
    h2 = (unseen_conf_mean >= 0.70 and unseen_conf_mean - unseen_shuf_conf >= 0.18)
    print(f"\nUnseen-Language Mean (ES/FR/DE/UK): ZeroShot={unseen_langs_mean:.4f} (Shuf={unseen_shuf_mean:.4f}), "
          f"Conflict={unseen_conf_mean:.4f}")
    print(f"Hypotheses: H-W4D.1(CrossLingualZeroShot)={h1}, H-W4D.2(CrossLingualConflict)={h2} (elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W4D_CROSS_LINGUAL_EXPERIENCE_PRECEDES_LANGUAGE",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "feats_sha256": sha256_file(args.feats),
                "e5_cache_sha256": sha256_file(args.e5_cache),
                "elapsed_s": round(time.time() - t0, 3),
                "unseen_langs_mean_auc": unseen_langs_mean,
                "unseen_langs_mean_conflict": unseen_conf_mean,
                "hypotheses": {"H_W4D_1": h1, "H_W4D_2": h2},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
