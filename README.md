# Handwritten Digit Classification using ML Classifiers (MNIST)

ML Lab Complex Computing Problem — May 2026.

This project trains and compares five traditional Machine Learning
classifiers (SVM, Random Forest, KNN, Naive Bayes, XGBoost) on the
MNIST handwritten-digit dataset using Histogram of Oriented Gradients
(HOG) features.

## Layout
```
project/
├── src/                      # ML pipeline
│   ├── data_loader.py        # MNIST loading + subsampling
│   ├── feature_extraction.py # HOG feature extractor
│   ├── models.py             # Five classifier definitions
│   ├── evaluation.py         # Metrics, confusion matrix, plots
│   └── main.py               # Trains all five models, saves artifacts
├── results/
│   ├── figures/              # PNG plots, confusion matrices
│   └── metrics.csv           # Tabular comparison
├── saved_models/             # Persisted .joblib models + scaler
├── templates/                # Jinja2 templates for the web app
├── static/                   # CSS / JS for the web app
├── app.py                    # Flask web front-end
├── generate_report.py        # Builds Project_Report.docx
├── Project_Report.docx       # Formal report (generated)
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
python src/main.py          # train + evaluate, writes results/ and saved_models/
python generate_report.py   # build Project_Report.docx
python app.py               # start the web UI at http://127.0.0.1:5000
```

## Web app
Open `http://127.0.0.1:5000/` after running `python app.py`:

* **Draw & Predict** — sketch any digit 0–9 on the canvas. The drawing is
  preprocessed to a 28×28 MNIST-style image, HOG features are extracted, and
  all five models predict in parallel, showing per-class probability bars
  and the consensus prediction.
* **Results** — dashboard with the comparison metrics table, the
  side-by-side bar chart, and per-model confusion matrices.
