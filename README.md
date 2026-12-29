# Clasificarea mesajelor SMS (spam vs. legitim) — Proiect IPAP

Proiect individual IPAP (etapa P2): detectarea automată a mesajelor SMS spam în limba engleză folosind **TF-IDF + Regresie logistică** (referință clasică) și reglarea fină a modelului **`distilbert-base-uncased`**.

## Problema și datele

- **Problema:** clasificare binară pe textul brut al unui mesaj SMS (`0` = `ham`, mesaj legitim; `1` = `spam`, mesaj nedorit / promoțional / fraudulos).
- **Setul de date:** *SMS Spam Collection* (UCI Machine Learning Repository, `https://archive.ics.uci.edu/dataset/228/sms+spam+collection`, licența CC BY 4.0 — verificată pe pagina oficială UCI). Datele brute nu sunt urcate în depozit; scriptul `train.py` le descarcă automat.
- **Curățare și împărțire:** din `5.574` mesaje brute s-au eliminat `414` duplicate exacte (`0` conflicte de etichetă), rezultând `5.160` mesaje unice (`642` spam — `12,44%`, `4.518` ham — `87,56%`). Împărțire stratificată fixă `70 / 15 / 15` (`random_state=0`): `3.612` antrenare (`449` spam), `774` validare (`97` spam), `774` test (`96` spam, **neatins până la P3**).
- **Metrica principală:** scorul **F1** pentru clasa `spam` (completat de precizie, recall și ROC AUC).

## Instalare și rulare

```bash
pip install -r requirements.txt
# Notă: pe mașini fără CUDA 13.0, instalați `torch==2.14.1` în loc de `torch==2.14.1+cu130`.

python train.py --model_tip tfidf --samanta 0 --iesire rezultate_ref.json
python train.py --model_tip distilbert --samanta 0 --epoci 3 --iesire rezultate_db_s0.json
python train.py --model_tip distilbert --samanta 1 --epoci 3 --iesire rezultate_db_s1.json
