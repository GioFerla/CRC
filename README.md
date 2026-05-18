# CRC_project (WirbelJ_2018)

Pipeline ML CPU-only per classificare CRC vs Healthy usando il microbioma intestinale.
Il dataset viene scaricato automaticamente dal repository dysbiosisR (file RDA).

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Esecuzione rapida

```bash
python -m src.train --download
```

Il file verra scaricato in `data/WirbelJ_2018.rda` e i risultati salvati in `outputs/`.

## Opzioni principali

- `--label-col` se l auto-detection non trova la colonna target.
- `--id-col` per forzare la chiave di merge tra metadata e abbondanze.
- `--model` con valori `logistic` o `rf` (default: `logistic`).
- `--smote` per abilitare SMOTE (consuma piu RAM).
- `--no-shap` per disabilitare SHAP.
- `--no-sparse` per disabilitare la conversione a matrice sparsa.
- `--max-shap-rows` per limitare i campioni usati da SHAP (default 300).
- `--prevalence-cutoff` per filtrare feature rare (default 0.05).

## Note RAM (4GB)

- Default `float32` e filtro di prevalenza per ridurre la memoria.
- SHAP e SMOTE possono aumentare RAM. Usa `--no-shap` e/o evita `--smote` se necessario.
- Il modello `logistic` e il piu leggero.

## Nota su WirbelJ_2018

`WirbelJ_2018` e un oggetto `phyloseq`. Se `pyreadr` non riesce a leggerlo,
il codice prova automaticamente a usare `rpy2` + R per estrarre le tabelle.
In quel caso serve che R e il package `phyloseq` siano installati.

## Download manuale (opzionale)

Se vuoi scaricare a mano il file `.rda`, usa il link raw:

https://raw.githubusercontent.com/microsud/dysbiosisR/master/data/WirbelJ_2018.rda

Salvalo in `data/WirbelJ_2018.rda` e lancia:

```bash
python -m src.train
```
