# A Comprehensive Measure of Well-Being — HDI Predictor

Predicts a country's Human Development Index (HDI) category — **Very High**,
**High**, **Medium**, or **Low** — from four core indicators:

- Life Expectancy at Birth
- Mean Years of Schooling
- Expected Years of Schooling
- GNI per Capita (PPP $)

## Project Structure

```
hdi_project/
├── data/
│   ├── generate_dataset.py     # Epic 3: builds the synthetic HDI dataset
│   └── hdi_dataset.csv         # Generated dataset (1500 rows)
├── model/
│   ├── train_model.py          # Epics 4-7: preprocessing, split, training, saving
│   ├── hdi_model.pkl           # Trained RandomForestClassifier
│   ├── label_encoder.pkl       # Encodes HDI_Category <-> integer labels
│   ├── scaler.pkl              # StandardScaler fitted on training features
│   ├── confusion_matrix.png    # Evaluation output
│   └── feature_importance.png  # Evaluation output
├── templates/
│   └── index.html              # Epic 8: prediction form
├── static/
│   └── style.css
├── app.py                      # Epic 8: Flask application
├── requirements.txt            # Epic 1: dependencies
└── README.md
```

## Epic 1: Environment Setup

```bash
# Create and activate a virtual environment (or use Anaconda Navigator)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Epic 2: Required Libraries

Already listed in `requirements.txt`: numpy, pandas, scikit-learn, matplotlib,
seaborn, flask.

## Epic 3: Dataset

`data/generate_dataset.py` builds a 1,500-row synthetic dataset. Each row's
`HDI_Score` is computed using the official UNDP geometric-mean methodology
(normalized life expectancy, education, and income indices), then bucketed
into a category using UNDP's published thresholds (0.800 / 0.700 / 0.550).

To regenerate the dataset:
```bash
cd data
python3 generate_dataset.py
```

> **Note:** If you'd rather use real-world data, swap this out for the UNDP's
> published HDI dataset (available at hdr.undp.org) — just keep the same
> column names, or update `FEATURES`/`TARGET` in `train_model.py`.

## Epic 4-7: Preprocessing, Train/Test Split, Model Fitting, Saving

`model/train_model.py` does the full pipeline:
1. Loads `hdi_dataset.csv` and checks for missing values
2. Label-encodes `HDI_Category` and standard-scales the 4 numeric features
3. Splits 80/20 (stratified) into train/test sets
4. Fits a `RandomForestClassifier` (200 trees, max depth 8, class-balanced)
5. Evaluates: prints accuracy + classification report, saves a confusion
   matrix and feature-importance chart
6. Saves `hdi_model.pkl`, `label_encoder.pkl`, and `scaler.pkl`

Run it:
```bash
cd model
python3 train_model.py
```

Current run achieves **~94% test accuracy**.

## Epic 8: Flask Web Application

```bash
# From the project root, with the model/ artifacts already generated
python3 app.py
```

Then visit `http://127.0.0.1:5000/` and enter the four indicators to get a
predicted HDI category with a short explanation.

## Notes for the Team

- Replace the synthetic dataset with real UNDP HDI data if your mentor
  requires it — the pipeline (Epics 4-8) will work unchanged as long as
  column names match.
- `class_weight="balanced"` was used in the RandomForest because "Very High"
  is naturally a much rarer class than "Medium"/"Low" — consider this if you
  swap in real data, since real-world class balance may differ.
- Don't forget to add your Demo and GitHub links on the project dashboard!
