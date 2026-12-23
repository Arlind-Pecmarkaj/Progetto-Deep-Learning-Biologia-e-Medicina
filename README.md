# Diagnosi precoce di infezioni ospedaliere

Progetto per il corso di Deep Learning 2025/2026, Università di Urbino.

**Task:** classificazione binaria. A partire dai parametri vitali e dagli esami
di laboratorio delle prime ore di ricovero, stimare il rischio che il paziente
sviluppi un'infezione (dataset S2).

## Struttura

```
data/raw/     dataset originale (non versionato)
notebooks/    notebook per l'esecuzione su Google Colab
src/          codice sorgente
results/      metriche e figure
report/       relazione tecnica
```

## Installazione

```bash
pip install -r requirements.txt
```

## Dati

```bash
python -m src.download_data
```

In alternativa, copiare `data.parquet` e `target.parquet` in `data/raw/`.

## Google Colab

Aprire `notebooks/colab.ipynb` in Colab, selezionare un runtime con GPU ed
eseguire le celle in ordine.
