# -*- coding: utf-8 -*-
"""Script de antrenare reproductibil pentru proiectul IPAP (SMS Spam Collection).

Referințe (Dummy + TF-IDF + LogisticRegression):
    python train.py --model_tip tfidf --samanta 0 --iesire rezultate_ref.json

Reglare fină DistilBERT (minim 2 semințe pentru P2):
    python train.py --model_tip distilbert --samanta 0 --epoci 3 --iesire rezultate_db_s0.json
    python train.py --model_tip distilbert --samanta 1 --epoci 3 --iesire rezultate_db_s1.json
"""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import random
import time
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"

URL_DATE = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
CALE_ZIP = pathlib.Path("sms_spam_collection.zip")
CALE_TXT = pathlib.Path("SMSSpamCollection")
NUME_TRANSFORMER = "distilbert-base-uncased"


def fixeaza_samanta(samanta: int) -> None:
    random.seed(samanta)
    np.random.seed(samanta)
    torch.manual_seed(samanta)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(samanta)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def incarca_date():
    """Descarcă SMS Spam Collection și aplică EXACT curățarea și împărțirea din P1."""
    if not CALE_TXT.exists():
        req = urllib.request.Request(URL_DATE, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, CALE_ZIP.open("wb") as f:
            f.write(resp.read())
        with zipfile.ZipFile(CALE_ZIP, "r") as z:
            z.extract(CALE_TXT.name, path=".")

    df = pd.read_csv(
        CALE_TXT,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
    )
    df["y"] = (df["label"] == "spam").astype(int)

    df_curat = df[df["text"].fillna("").str.strip() != ""].copy()
    df_curat["text_strip"] = df_curat["text"].str.strip()

    conflicte = df_curat.groupby("text_strip")["y"].nunique()
    texte_conflict = conflicte[conflicte > 1].index
    if len(texte_conflict) > 0:
        df_curat = df_curat[~df_curat["text_strip"].isin(texte_conflict)]

    df_curat = df_curat.drop_duplicates(subset=["text_strip"], keep="first").reset_index(drop=True)

    X = df_curat["text_strip"].tolist()
    y = df_curat["y"].values

    Xa, Xr, ya, yr = train_test_split(X, y, test_size=0.30, stratify=y, random_state=0)
    Xv, Xt, yv, yt = train_test_split(Xr, yr, test_size=0.50, stratify=yr, random_state=0)
    info = {
        "brute": int(len(df)),
        "unice": int(len(df_curat)),
        "conflicte_eliminate": int(len(texte_conflict)),
        "ant": int(len(Xa)),
        "ant_spam": int(ya.sum()),
        "val": int(len(Xv)),
        "val_spam": int(yv.sum()),
        "test_neatins": int(len(Xt)),
        "test_spam": int(yt.sum()),
    }
    return Xa, ya, Xv, yv, info


def calculeaza_metrici(y_real, prob, prag: float = 0.5) -> dict:
    pred = (prob >= prag).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_real, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_real, prob) if len(np.unique(prob)) > 1 else 0.5
    return {
        "prag": round(float(prag), 2),
        "acc": round(float(accuracy_score(y_real, pred)), 4),
        "prec": round(float(precision_score(y_real, pred, zero_division=0)), 4),
        "rec": round(float(recall_score(y_real, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_real, pred, zero_division=0)), 4),
        "auc": round(float(auc), 4),
        "cm": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def cauta_prag_optim(y_real, prob) -> dict:
    praguri = np.round(np.linspace(0.05, 0.95, 19), 2)
    cel_mai_bun = max(
        praguri,
        key=lambda p: f1_score(y_real, (prob >= p).astype(int), zero_division=0),
    )
    return calculeaza_metrici(y_real, prob, prag=float(cel_mai_bun))


def amprenta_fisier(cale: pathlib.Path) -> str:
    h = hashlib.sha256()
    with cale.open("rb") as f:
        for bloc in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()[:12]


def ruleaza_referinte(Xa, ya, Xv, yv, samanta: int, cale_model: pathlib.Path) -> dict:
    dum = DummyClassifier(strategy="most_frequent").fit(Xa, ya)
    p_dum = dum.predict_proba(Xv)[:, 1]
    m_dum = calculeaza_metrici(yv, p_dum, prag=0.5)

    t0 = time.time()
    pipe = make_pipeline(
        TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=2000, random_state=samanta),
    )
    pipe.fit(Xa, ya)
    durata = round(time.time() - t0, 2)

    p_lr = pipe.predict_proba(Xv)[:, 1]
    m_lr = calculeaza_metrici(yv, p_lr, prag=0.5)
    m_lr_prag = cauta_prag_optim(yv, p_lr)

    joblib.dump(pipe, cale_model)
    pipe_nou = joblib.load(cale_model)
    assert np.allclose(pipe.predict_proba(Xv[:10]), pipe_nou.predict_proba(Xv[:10]))

    return {
        "model": "TF-IDF + LogisticRegression",
        "samanta": samanta,
        "dispozitiv": "cpu",
        "durata_sec": durata,
        "dummy_validare": m_dum,
        "validare_prag_05": m_lr,
        "validare_prag_optim": m_lr_prag,
        "fisier_model": cale_model.name,
        "marime_mb": round(cale_model.stat().st_size / 1e6, 2),
        "amprenta_sha256": amprenta_fisier(cale_model),
        "reincarcat_identic": True,
    }


def evalueaza_transformer(model, dl, device, loss_fn):
    model.eval()
    s_loss = 0.0
    n_tot = 0
    probs_list = []
    with torch.no_grad():
        for ids, mask, labels in dl:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, labels)
            s_loss += loss.item() * len(labels)
            n_tot += len(labels)
            probs_list.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return s_loss / n_tot, np.concatenate(probs_list)


def ruleaza_distilbert(Xa, ya, Xv, yv, args, cale_model: pathlib.Path) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(NUME_TRANSFORMER)

    enc_a = tokenizer(
        Xa, padding="max_length", truncation=True, max_length=args.max_len, return_tensors="pt"
    )
    enc_v = tokenizer(
        Xv, padding="max_length", truncation=True, max_length=args.max_len, return_tensors="pt"
    )

    ds_a = TensorDataset(enc_a["input_ids"], enc_a["attention_mask"], torch.tensor(ya, dtype=torch.long))
    ds_v = TensorDataset(enc_v["input_ids"], enc_v["attention_mask"], torch.tensor(yv, dtype=torch.long))

    g = torch.Generator().manual_seed(args.samanta)
    dl_a = DataLoader(ds_a, batch_size=args.batch, shuffle=True, generator=g, num_workers=0)
    dl_v = DataLoader(ds_v, batch_size=64, shuffle=False, num_workers=0)

    fixeaza_samanta(args.samanta)
    model = AutoModelForSequenceClassification.from_pretrained(NUME_TRANSFORMER, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    best_loss = float("inf")
    best_ep = 0
    best_state = None
    istoric = []

    for ep in range(1, args.epoci + 1):
        model.train()
        s_la = 0.0
        n_a = 0
        for ids, mask, labels in dl_a:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            opt.zero_grad()
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            s_la += loss.item() * len(labels)
            n_a += len(labels)

        la = s_la / n_a
        lv, probs_v = evalueaza_transformer(model, dl_v, device, loss_fn)
        mv = calculeaza_metrici(yv, probs_v, prag=0.5)
        istoric.append({
            "epoca": ep,
            "loss_ant": round(la, 4),
            "loss_val": round(lv, 4),
            "f1_val": mv["f1"],
            "auc_val": mv["auc"],
        })
        print(
            f"  ep {ep}/{args.epoci} | loss_ant {la:.4f} | loss_val {lv:.4f} | "
            f"F1 {mv['f1']:.4f} | prec {mv['prec']:.4f} | rec {mv['rec']:.4f} | AUC {mv['auc']:.4f}"
        )
        if lv < best_loss:
            best_loss = lv
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    durata = round(time.time() - t0, 2)

    model.load_state_dict(best_state)
    _, probs_best = evalueaza_transformer(model, dl_v, device, loss_fn)
    m_best = calculeaza_metrici(yv, probs_best, prag=0.5)
    m_prag = cauta_prag_optim(yv, probs_best)

    torch.save(best_state, cale_model)

    # Verificarea reîncărcării pe primele 10 mesaje din validare
    model_nou = AutoModelForSequenceClassification.from_pretrained(NUME_TRANSFORMER, num_labels=2).to(device)
    model_nou.load_state_dict(torch.load(cale_model, map_location=device, weights_only=True))
    model_nou.eval()
    model.eval()
    with torch.no_grad():
        ids10 = enc_v["input_ids"][:10].to(device)
        m10 = enc_v["attention_mask"][:10].to(device)
        p_orig = torch.softmax(model(input_ids=ids10, attention_mask=m10).logits, dim=-1).cpu().numpy()
        p_nou = torch.softmax(model_nou(input_ids=ids10, attention_mask=m10).logits, dim=-1).cpu().numpy()
    assert np.allclose(p_orig, p_nou, atol=1e-5), "Modelul reîncărcat nu dă aceleași probabilități."

    return {
        "model": NUME_TRANSFORMER,
        "samanta": args.samanta,
        "dispozitiv": str(device),
        "setari": {"epoci": args.epoci, "lr": args.lr, "batch": args.batch, "max_len": args.max_len, "weight_decay": 0.01},
        "epoca_optima": best_ep,
        "loss_val_optim": round(best_loss, 4),
        "durata_sec": durata,
        "istoric": istoric,
        "validare_prag_05": m_best,
        "validare_prag_optim": m_prag,
        "fisier_model": cale_model.name,
        "marime_mb": round(cale_model.stat().st_size / 1e6, 2),
        "amprenta_sha256": amprenta_fisier(cale_model),
        "reincarcat_identic": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Antrenare reproductibilă pentru SMS Spam Collection.")
    parser.add_argument("--model_tip", choices=["tfidf", "distilbert"], required=True)
    parser.add_argument("--samanta", type=int, default=0)
    parser.add_argument("--epoci", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--model", default=None)
    parser.add_argument("--iesire", required=True)
    args = parser.parse_args()

    fixeaza_samanta(args.samanta)
    Xa, ya, Xv, yv, info = incarca_date()
    print(f"Date: {info}")

    if args.model is None:
        nume_model = "model_tfidf.joblib" if args.model_tip == "tfidf" else f"model_distilbert_s{args.samanta}.pt"
    else:
        nume_model = args.model
    cale_model = pathlib.Path(nume_model)

    if args.model_tip == "tfidf":
        rez = ruleaza_referinte(Xa, ya, Xv, yv, args.samanta, cale_model)
    else:
        rez = ruleaza_distilbert(Xa, ya, Xv, yv, args, cale_model)

    rez["date"] = info
    pathlib.Path(args.iesire).write_text(
        json.dumps(rez, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    mv = rez["validare_prag_05"]
    print(
        f"GATA [{rez['model']}] sămânța={args.samanta} | F1={mv['f1']:.4f} | "
        f"prec={mv['prec']:.4f} | rec={mv['rec']:.4f} | AUC={mv['auc']:.4f} | "
        f"CM={mv['cm']} | timp={rez['durata_sec']} s | sha256={rez['amprenta_sha256']}"
    )


if __name__ == "__main__":
    main()
