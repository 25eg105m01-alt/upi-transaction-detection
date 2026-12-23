# AI-Powered Fraud Detection System for UPI Transactions

An end-to-end Python, Machine Learning, Flask, SQLite, and Plotly web application that analyzes simulated UPI transactions, predicts whether a transaction is **Legitimate** or **Suspicious**, computes a **Fraud Probability Score**, explains key risk factors, stores masked history in SQLite, and provides an interactive dashboard with downloadable CSV reports.

> **Important Disclaimer:**  
> This project is an **academic / educational prototype** using **synthetically generated UPI transaction data**. It does **not** connect to NPCI, RBI, or any live banking/UPI network, and its simulated metrics must not be presented as real-world banking fraud statistics.

---

## Project Structure

```text
upi_fraud_detection/
├── app.py                  # Flask backend, SQLite persistence & CSV report routes
├── train_model.py          # ML training, GridSearchCV tuning, metrics & plots
├── predict.py              # Data cleaning, feature engineering, masking & inference
├── requirements.txt        # Python dependencies
├── README.md               # Main project documentation & setup guide
├── database.db             # Auto-created SQLite database (with seeded demo predictions)
├── dataset/                # Raw, cleaned, featured synthetic datasets & sample_upload.csv
├── models/                 # Trained model (fraud_model.joblib) & model_metrics.json
├── templates/              # Responsive Jinja2 HTML pages
├── static/
│   ├── css/style.css       # Modern FinTech styling
│   ├── js/main.js          # Form presets & Plotly dashboard rendering
│   ├── js/plotly.min.js    # Bundled offline-ready Plotly.js
│   └── images/             # EDA & ML evaluation plots
└── sessions/
    ├── session1/           # Problem identification, requirements & env check
    ├── session2/           # Synthetic dataset generation & preprocessing
    ├── session3/           # Exploratory Data Analysis (Matplotlib/Seaborn/Plotly)
    ├── session4/           # Feature engineering & feature selection
    ├── session5/           # Baseline ML algorithm training (LR, DT, RF)
    ├── session6/           # Model tuning (GridSearchCV) & evaluation
    ├── session7/           # Flask + SQLite + Frontend architecture docs
    └── session8/           # Automated integration test suite & viva guide
```

---

## Installation & Setup

1. **Navigate to the project directory:**
   ```bash
   cd upi_fraud_detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the ML pipeline (optional if already generated):**
   ```bash
   python sessions/session2/generate_and_preprocess.py
   python sessions/session3/eda_analysis.py
   python sessions/session4/feature_selection.py
   python train_model.py
   ```

4. **Verify integration tests:**
   ```bash
   python sessions/session8/integration_test.py
   ```

5. **Run the Flask web application:**
   ```bash
   python app.py
   ```
   Then open **http://127.0.0.1:5000** in your browser.

---

## Key Features
- **Single Transaction Analyzer (`/analyze`):** Web form with one-click normal/suspicious presets, instant fraud probability bar, risk level, and behavioral explanations.
- **Bulk CSV Upload (`/upload`):** Upload any `.csv` file (or run the built-in 25-row sample), clean missing/invalid fields automatically, predict every row, and export batch CSV reports.
- **Interactive Dashboard (`/dashboard`):** Live KPIs, amount analysis, Plotly interactive charts (Donut, Category stacked bar, Amount vs Probability scatter, Hourly trend), recent history, and Scikit-learn evaluation metrics.
- **Transaction History (`/history`):** Searchable, filterable SQLite records with masked UPI IDs and downloadable CSV reports.
- **Privacy & Security:** UPI IDs are masked (`rah***@okaxis`), no PIN/OTP/bank credentials are ever collected, SQLite queries are parameterized, and CSV exports sanitize formula injection.
