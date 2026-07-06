# Backtesting Lab — Markowitz vs Black-Litterman

Sito statico in stile finance, pronto per GitHub Pages, con motore Python separato.

## Struttura

```text
.
├── index.html
├── style.css
├── script.js
├── requirements.txt
├── engine/
│   └── backtest_engine.py
├── outputs/
│   └── file generati dal motore Python
└── .github/workflows/
    └── update-backtest.yml
```

## Come generare grafici e tabelle

```bash
pip install -r requirements.txt
python engine/backtest_engine.py
```

Il motore crea nella cartella `outputs/`:

- `equity_curve_comparison.png`
- `equity_curve_markowitz.png`
- `equity_curve_black_litterman.png`
- `r2_by_year.png`
- `summary_metrics.csv`
- `event_analysis.csv`
- `prediction_errors.csv`
- `views.csv`
- `r_squared.csv`
- `vif.csv`
- `equity_curves.csv`

## Pubblicazione su GitHub Pages

1. Crea un repository GitHub.
2. Carica tutti i file del progetto.
3. Esegui il motore Python in locale e fai commit della cartella `outputs/`.
4. Vai su **Settings → Pages**.
5. In **Build and deployment**, scegli il branch principale e la root del repository.
6. Salva: GitHub pubblicherà il sito.

## Aggiornamento automatico con GitHub Actions

La workflow `.github/workflows/update-backtest.yml` può rieseguire il backtest e salvare gli output aggiornati. Puoi lanciarla manualmente da GitHub oppure schedularla.

> Nota: GitHub Pages è statico. Non può eseguire Python a ogni visita dell'utente. Il motore Python deve generare prima gli output, poi il sito li mostra.
