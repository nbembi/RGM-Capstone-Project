# RGM Pricing Capstone

Revenue Growth Management (RGM) pricing project on the **Dominick's Finer Foods** scanner data (Soft Drinks category). The project estimates how demand responds to price and then uses those estimates to recommend a price for each product under retail guardrails.

The work is one end-to-end notebook in three parts:

| Part | What it does | Main method |
|---|---|---|
| **1. Demand model** | Cleans store-level sales, builds a SKU × week panel, runs deep EDA, and estimates own-price elasticity per SKU | Unobserved Components Model (`statsmodels`) |
| **2. Deep learning** | Compares a neural network trained from scratch with baselines; price behaviour is forced to be sensible (demand cannot rise when price rises) | PyTorch (monotone network), XGBoost benchmark |
| **3. Price optimisation** | Picks one price per SKU from a discrete price ladder to maximise weekly profit | MILP (`scipy.optimize.milp`) |

## Pipeline

```
raw Dominick's files ──> Part 1: clean, features, EDA, UCM elasticities
                                   │  ucm_elasticities.csv, features_sku_week.csv, run_metadata.json
                                   ▼
                         Part 2: neural net + XGBoost, monotone elasticities
                                   │  nn_elasticities.csv
                                   ▼
                         Part 3: validation gate ──> MILP ──> scenarios + robustness
                                      milp_recommended_prices.csv, milp_scenarios.csv
```

### Part 1 highlights
- Chunked read of the large movement file; invalid rows dropped, genuine zero-sales rows kept.
- Daily Chicago weather from [Open-Meteo](https://open-meteo.com/) (no API key) converted to Dominick's Thursday–Wednesday weeks, with a temperature anomaly.
- Feature engineering: log price, cross-price, lags, calendar, holiday flags, weather.
- Deep EDA in seven modules (data integrity, demand behaviour, price/promo identification, dynamics, cross-SKU effects, regressor diagnostics, cross-store variation) feeding a **SKU readiness scorecard**.
- UCM decomposition into baseline vs price-driven volume, a waterfall chart, a 26-week hold-out test, and robustness checks (stability and a cost-as-instrument endogeneity check).

### Part 2 highlights
- Time-based train / validation / test split with training-only scaling (no leakage).
- Three network types × three seeds, early stopping, and a gradient-based monotonicity test.
- Elasticities measured directly from every model (+1% price shock) and compared on accuracy (WAPE, bias) and sign correctness.

### Part 3 highlights
- Elasticity validation gate before anything is optimised.
- Constraints: one price per SKU, category volume floor, price parity, price-pack ladder, cap on number of price changes, margin floor and per-SKU volume safeguard.
- Profit–volume frontier, safeguard cost analysis, and robustness to elasticity error.

## Repository layout

```
RGM-Capstone-Project/
├── rgm_pricing/
│   ├── code/
│   │   ├── rgm_capstone.ipynb   # the full notebook (Parts 1-3)
│   │   ├── rgm_capstone.py      # same code exported as a script
│   │   └── rgm_capstone.pdf     # printable copy with outputs and charts
│   └── data/
│       ├── raw/                 # Dominick's source files
│       ├── interim/             # cached intermediate tables
│       └── processed/           # model-ready tables and results
├── part2_results_backup.pkl     # saved Part 2 results
├── trained_models_backup.pt     # saved trained PyTorch models
├── .gitignore
└── README.md
```

> Files over 100 MB and the raw data are excluded through `.gitignore`.

## Getting started

### 1. Clone
```bash
git clone https://github.com/nbembi/RGM-Capstone-Project.git
cd RGM-Capstone-Project
```

### 2. Install dependencies
Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install pandas numpy scipy scikit-learn statsmodels matplotlib seaborn \
            requests python-dateutil ipywidgets torch xgboost jupyter
```

### 3. Add the data
Download the Dominick's **Soft Drinks** movement file and UPC file and place them in `rgm_pricing/data/raw/`:

- `wsdr.csv` — weekly store-level movement
- `upcsdr.csv` — product descriptions

The notebook expects these names (`CATEGORY = "sdr"`). The dataset comes from the University of Chicago Booth Kilts Center and is not redistributed here.

### 4. Run
Start Jupyter **from the repository root** (the notebook uses the relative path `rgm_pricing/`), open `rgm_pricing/code/rgm_capstone.ipynb`, and run the cells top to bottom (Part 1, then 2, then 3). Each part saves its outputs to disk for the next one.

```bash
jupyter lab
```

To run it as a script instead: `python rgm_pricing/code/rgm_capstone.py` (also from the repository root).

The first run is slow because the raw file is read in chunks and weather is downloaded. Later runs use cached files; set `FORCE_REBUILD = True` to rebuild everything.

## Key settings (Part 1, Step 1)

| Setting | Default | Meaning |
|---|---|---|
| `TOP_N_SKUS` | `12` | Number of products modelled |
| `MIN_COVERAGE` | `0.85` | Minimum share of weeks a product must appear in |
| `HOLDOUT_WEEKS` | `26` | Weeks held out to test forecasts |
| `GAP_POLICY` | `"longest_run"` | Use each SKU's longest unbroken run of weeks |
| `MAX_GAP_FILL` | `3` | Longest gap (weeks) that is interpolated |
| `FORCE_REBUILD` | `False` | Ignore cached files |

## Main outputs

| File | Produced by | Content |
|---|---|---|
| `features_sku_week.csv` | Part 1 | SKU × week feature table |
| `ucm_elasticities.csv` | Part 1 | Own-price elasticity per SKU |
| `ucm_decomposition_sku_week.csv` | Part 1 | Baseline vs price-driven volume |
| `eda_scorecard.csv`, `eda_flags.csv` | Part 1 | SKU readiness scorecard and flags |
| `run_metadata.json` | Part 1 | Store count and series span used in Part 3 |
| `nn_elasticities.csv` | Part 2 | Neural-network elasticities |
| `milp_validation_gate.csv` | Part 3 | Which SKUs passed the elasticity checks |
| `milp_recommended_prices.csv` | Part 3 | Recommended price per SKU |
| `milp_scenarios.csv` | Part 3 | Profit–volume frontier and scenarios |

Backups of the Part 2 results and trained networks (`part2_results_backup.pkl`, `trained_models_backup.pt`) sit in the repository root.

## Limitations

- **Endogeneity:** prices and promos were chosen knowing demand, so the cost-instrument check is a robustness test, not proof.
- **Chain-level averaging** hides store and price-zone differences.
- **One typical week:** the optimiser works on average weekly demand, not a multi-week plan.
- **No cross-price effects** in the optimiser; the parity rule limits the main distortions.
- Elasticities come from temporary promo price cuts, so a permanent price change may have a smaller effect. A small store test is advised before any chain-wide change.

## Git workflow

Work on your own branch and open a pull request into `main`:

```bash
git checkout -b my-branch
git add .
git commit -m "Describe the change"
git push -u origin my-branch
```

## Data and credits

- Sales data: Dominick's Finer Foods, James M. Kilts Center for Marketing, University of Chicago Booth School of Business.
- Weather data: Open-Meteo historical archive.
