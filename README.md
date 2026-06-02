# 🚦 Traffic Accident Severity Predictor
### Capstone Project · Group 45 · TechCrush Cohort 5

> **This document explains the entire codebase from start to finish** — what the project does, how the data flows, what every file is responsible for, how the machine learning models are built and saved, what the app outputs, and how to run or deploy it anywhere.

---

## 📌 Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Project File Structure](#2-project-file-structure)
3. [Requirements — What Gets Installed & Why](#3-requirements--what-gets-installed--why)
4. [train.py — Step-by-Step Deep Dive](#4-trainpy--step-by-step-deep-dive)
5. [The Models Folder — What's Saved & Why It Matters](#5-the-models-folder--whats-saved--why-it-matters)
6. [app.py — How the Web App Works](#6-apppy--how-the-web-app-works)
7. [Output Categories Explained](#7-output-categories-explained)
8. [How a User Input Flows Through the System](#8-how-a-user-input-flows-through-the-system)
9. [Run It Locally (from GitHub)](#9-run-it-locally-from-github)
10. [Deploy to Streamlit Cloud (from GitHub)](#10-deploy-to-streamlit-cloud-from-github)
11. [Results Summary](#11-results-summary)
12. [Quick Reference Card](#12-quick-reference-card)

---

## 1. What This Project Does

This is a **Machine Learning web application** that predicts the **severity category** of a vehicle involved in a traffic accident.

You give it vehicle specifications — things like price, engine size, horsepower, fuel capacity, and airbag type — and it instantly classifies the vehicle into one of **6 severity categories**:

> `Small` · `Compact` · `Midsize` · `Large` · `Sporty` · `Van`

These categories come from the original **Cars93 dataset** (UCI Machine Learning Repository). The `Type` column — which describes the body type of a car — was re-framed as a **Severity** label. The idea is that the physical and mechanical profile of a vehicle directly influences its impact behaviour and injury severity in a crash.

**Three machine learning models were trained and compared:**
| Model | Accuracy |
|---|---|
| 🏆 Random Forest (300 trees) | **88.89%** |
| MLP Neural Network (2 hidden layers) | 83.33% |
| Logistic Regression | 72.22% |

The best model (Random Forest) is what powers all live predictions in the web app.

---

## 2. Project File Structure

```
Traffic-Accident-Severity-Prediction/
│
├── Cars93_miss.csv                ← Raw dataset (93 cars, 27 columns, with missing values)
├── train.py                       ← ML pipeline script — run this FIRST
├── app.py                         ← Streamlit web app — run this SECOND
├── requirements.txt               ← Python libraries needed
├── README.md                      ← This file
├── GUIDE_README.md                ← Original guide (Car Price Predictor reference)
│
└── models/                        ← AUTO-GENERATED when you run train.py
    ├── severity_model.pkl         ← The trained Random Forest model (best performer)
    ├── scaler.pkl                 ← StandardScaler (learned from training data)
    ├── encoders.pkl               ← LabelEncoders for each categorical column
    ├── label_encoder_target.pkl   ← LabelEncoder for the Severity target column
    └── options.pkl                ← UI metadata: feature names, ranges, dropdown values
```

> ⚠️ **The `models/` folder does NOT exist until you run `python3 train.py`.** It is created automatically. `app.py` cannot start without it.

---

## 3. Requirements — What Gets Installed & Why

File: `requirements.txt`

```
pandas          ← Load and manipulate the CSV dataset (DataFrames)
numpy           ← Numerical operations on arrays (scaling, feature building)
scikit-learn    ← All machine learning: models, scalers, encoders, metrics
joblib          ← Save and load trained models and preprocessors to disk (.pkl files)
streamlit       ← Build and serve the interactive web application in the browser
matplotlib      ← Generate bar charts, KDE plots, and feature importance charts
seaborn         ← Draw the correlation heatmap with beautiful colour scaling
```

Install all with one command:
```bash
python3 -m pip install -r requirements.txt
```

> ⏳ First-time installation downloads ~200–300 MB of packages and takes 2–5 minutes.

---

## 4. train.py — Step-by-Step Deep Dive

This script is the **engine room** of the project. It reads the raw CSV file, cleans the data, encodes it into numbers, trains three ML models, compares them, and saves everything the web app needs to work. Here is every step explained in detail.

---

### ▶ STEP 1 — Load the Dataset

```python
traffic_df = pd.read_csv("Cars93_miss.csv")
traffic_df.rename(columns={"Type": "Severity"}, inplace=True)
```

**What happens:**
- `pandas` reads `Cars93_miss.csv` into a DataFrame (table) with **93 rows** and **27 columns**.
- The column originally called `Type` (car body type: Small, Compact, Midsize, etc.) is **renamed to `Severity`**. This is the project's creative adaptation — vehicle body type is treated as the target label representing severity of impact in an accident.

**After this step:**
- Dataset shape: `(93, 27)`
- Columns include: `Manufacturer`, `Model`, `Severity`, `Min.Price`, `Price`, `Max.Price`, `MPG.city`, `MPG.highway`, `AirBags`, `DriveTrain`, `Cylinders`, `EngineSize`, `Horsepower`, `RPM`, `Rev.per.mile`, `Man.trans.avail`, `Fuel.tank.capacity`, `Passengers`, `Length`, `Wheelbase`, `Width`, `Turn.circle`, `Rear.seat.room`, `Luggage.room`, `Weight`, `Origin`, `Make`

---

### ▶ STEP 2 — Data Cleaning

```python
# Drop identifier columns that are not useful for prediction
drop_cols = ["Manufacturer", "Model", "Make"]
traffic_df = traffic_df.drop(columns=[...])

# Fill missing numeric values with each column's median
traffic_df[num_cols] = traffic_df[num_cols].fillna(traffic_df[num_cols].median())

# Fill missing categorical values by carrying the last known value forward
traffic_df[cat_cols] = traffic_df[cat_cols].ffill()

# Drop any rows that still have missing values after filling
traffic_df.dropna(inplace=True)
```

**Why drop Manufacturer, Model, Make?**
These are just car names and brand labels. They have too many unique values to be useful patterns for ML, and they would leak identity information rather than physical properties. We want the model to learn from **vehicle physics**, not brand names.

**Why median for numeric?**
The median is robust to outliers (extreme values). For example, one very expensive car won't skew the fill value the way the average (mean) would.

**Why forward-fill for categorical?**
Categorical text columns like `AirBags` or `DriveTrain` don't have a mathematical average. Forward-fill carries the previous row's value forward into blank cells — a sensible way to fill small gaps in a small dataset.

**After this step:**
- Remaining rows: **89** (4 rows couldn't be salvaged and were dropped)
- No more missing values
- Identifier columns removed

---

### ▶ STEP 3 — Encode Categorical Features

```python
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    traffic_df[col] = le.fit_transform(traffic_df[col].astype(str))
    encoders[col] = le
```

**The problem:** Machine learning models work with **numbers only**. Text values like `"Driver & Passenger"` or `"Front"` must be converted to integers.

**What LabelEncoder does:** It assigns a unique integer to each unique category in a column. Example:

| Original Value | Encoded |
|---|---|
| `Driver & Passenger` | `0` |
| `Driver only` | `1` |
| — | — |
| `4WD` | `0` |
| `Front` | `1` |
| `Rear` | `2` |

**Why save one encoder per column?**
Each column has different categories. Saving them means the web app can later **reverse** the encoding (turn `0` back into `"Driver & Passenger"`) and also encode any new user input the exact same way the training data was encoded.

**Columns encoded:**
- `AirBags` → `['Driver & Passenger', 'Driver only']`
- `DriveTrain` → `['4WD', 'Front', 'Rear']`
- `Cylinders` → `['3', '4', '5', '6', '8', 'rotary']`
- `Man.trans.avail` → `['No', 'Yes']`
- `Origin` → `['USA', 'non-USA']`

**Target encoding:**
```python
le_target = LabelEncoder()
traffic_df["Severity_encoded"] = le_target.fit_transform(traffic_df["Severity"])
```
The `Severity` column itself is also encoded:
- `Compact` → `0`
- `Large` → `1`
- `Midsize` → `2`
- `Small` → `3`
- `Sporty` → `4`
- `Van` → `5`

The model predicts the number; the app then converts it back to the word label for the user.

---

### ▶ STEP 4 — Prepare Features, Scale, and Split

```python
# Build feature matrix X and target vector y
feature_cols = num_cols + cat_cols          # 23 features total
X = traffic_df[feature_cols].values
y = traffic_df["Severity_encoded"].values

# Scale only the numeric columns to have mean=0 and std=1
scaler = StandardScaler()
X_scaled[:, :len(num_cols)] = scaler.fit_transform(X[:, :len(num_cols)])

# Split: 80% training, 20% testing (stratified to keep class proportions)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
```

**Why StandardScaler?**
Without scaling, a feature like `Weight` (values around 2,500–4,500) would completely dominate a feature like `EngineSize` (values around 1.0–5.7) just because its numbers are bigger. StandardScaler normalises every numeric column to have **mean = 0** and **standard deviation = 1**, so all features compete fairly.

> ⚠️ The scaler is only applied to **numeric columns** (the first 18). The already-encoded categorical integers (columns 19–23) are left as-is.

**Why stratify the split?**
With only 89 rows and 6 classes, a random split might accidentally put all `Van` examples in training and none in testing (or vice versa). `stratify=y` guarantees the test set contains a proportional sample of every class.

**Result:**
- Train: **71 rows**
- Test: **18 rows**

---

### ▶ STEP 5 — Train Three Models & Evaluate

```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=300, random_state=42),
    "MLP Neural Network":   MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500),
}

for name, model in models.items():
    model.fit(X_train, y_train)          # Train on 71 rows
    y_pred = model.predict(X_test)       # Predict on 18 unseen rows
    acc = accuracy_score(y_test, y_pred) # Compare predictions to truth
    print(classification_report(...))    # Print precision, recall, F1 per class
```

**Model 1 — Logistic Regression (72.22%)**
A mathematical formula that draws a straight line (actually a hyperplane in 23 dimensions) between classes. Simple, fast, interpretable — but limited because vehicle categories don't separate cleanly with straight lines.

**Model 2 — Random Forest (88.89% ★ Best)**
Builds **300 independent decision trees**, each trained on a random subset of the data and features. At prediction time, every tree votes, and the majority class wins. Ensemble voting makes it extremely robust and accurate, even on small datasets.

**Model 3 — MLP Neural Network (83.33%)**
A neural network with **3 layers**: input (23 neurons) → hidden (100 neurons) → hidden (50 neurons) → output (6 neurons). Learns non-linear patterns through backpropagation over 500 iterations.

**Classification Report (what it shows):**
| Metric | Meaning |
|---|---|
| **Precision** | Of all rows predicted as class X, how many actually were X? |
| **Recall** | Of all real class X rows, how many did the model correctly find? |
| **F1-Score** | Harmonic mean of Precision & Recall — the overall quality per class |
| **Support** | Number of test rows in that class |

---

### ▶ STEP 6 — Select Best Model & Save Everything

```python
best_name = max(results, key=lambda k: results[k]["accuracy"])
# → "Random Forest" (88.89%)

joblib.dump(best_model, "models/severity_model.pkl")      # The trained RF model
joblib.dump(scaler,     "models/scaler.pkl")              # The fitted StandardScaler
joblib.dump(encoders,   "models/encoders.pkl")            # Dict of 5 LabelEncoders
joblib.dump(le_target,  "models/label_encoder_target.pkl")# Target LabelEncoder
joblib.dump(options,    "models/options.pkl")             # UI metadata dict
```

`joblib.dump()` serialises Python objects into `.pkl` files (pickle format) — like freezing the trained model in time. When the app loads them with `joblib.load()`, it gets back the **exact same trained objects** without re-running any training.

---

## 5. The Models Folder — What's Saved & Why It Matters

The `models/` folder is created automatically by `train.py`. It contains **5 files**, each playing a specific role when a user makes a prediction in the app:

| File | What's Inside | Role in Prediction |
|---|---|---|
| `severity_model.pkl` | Trained Random Forest (300 trees) | **Makes the actual prediction** — takes a numeric feature row, returns a class integer (0–5) |
| `scaler.pkl` | Fitted StandardScaler | **Scales user input** the same way training data was scaled (mean & std learned from training) |
| `encoders.pkl` | Dict of 5 LabelEncoders (one per categorical column) | **Encodes user's dropdown selections** (e.g. `"Front"` → `1`) to match what the model was trained on |
| `label_encoder_target.pkl` | LabelEncoder for Severity | **Decodes the model's numeric output** back to a word (e.g. `3` → `"Small"`) |
| `options.pkl` | Python dict with feature names, min/max/median ranges, dropdown values, model accuracy results | **Powers the sidebar UI** — ranges for sliders, options for dropdowns, metadata for the Model Insights tab |

> 🔑 **Key insight:** If you retrain with new data, all 5 files are regenerated automatically. The app will immediately start using the new model without any code changes.

---

## 6. app.py — How the Web App Works

The app is built with **Streamlit** — a Python framework that turns Python scripts into interactive browser applications. It has 3 main tabs:

### Tab 1 — 🔮 Predict Severity

1. User adjusts sliders (numeric features) and dropdowns (categorical features) in the **sidebar**
2. A live summary of all selected values is shown in a 4-column grid
3. User clicks **"🚀 Predict Severity Category"**
4. The app builds a feature row, scales it, and passes it to the Random Forest
5. The predicted class is shown in a glowing result card with the **confidence percentage**
6. A **probability breakdown bar chart** shows the model's confidence across all 6 categories

### Tab 2 — 📊 Explore Data (EDA)

- **Dataset stats** (rows, features, classes, missing values)
- **Severity distribution chart** — how many cars per category in the dataset
- **Correlation heatmap** — which numeric features are strongly related to each other
- **Feature distribution by severity** — KDE (density) plots showing how each feature's values differ across severity categories
- **Raw data viewer** — first 10 rows of the cleaned dataset

### Tab 3 — 🤖 Model Insights

- **Model comparison table** ranked by accuracy (best highlighted in green)
- **Accuracy bar chart** across all 3 models
- **Model descriptions** with pros/cons for each algorithm
- **Feature importance chart** — which of the 23 features the Random Forest relied on most
- **Pipeline summary** — the full data preprocessing steps documented inline

---

## 7. Output Categories Explained

The model predicts one of **6 severity categories**. These come directly from the `Type` column of the Cars93 dataset, re-interpreted as vehicle risk profiles:

| Category | Emoji | Description | Typical Characteristics |
|---|---|---|---|
| **Small** | 🟢 | Lightweight compact vehicles | Low weight, small engine, high MPG, lower price |
| **Compact** | 🔵 | Standard compact sedans/hatchbacks | Mid-range price, moderate engine, 4–6 cylinders |
| **Midsize** | 🟡 | Medium family vehicles | Balanced price/size, moderate weight, common airbags |
| **Large** | 🟣 | Full-size sedans and luxury cars | Higher weight, larger engine, more passengers |
| **Sporty** | 🔴 | Performance-oriented cars | High horsepower, rear-wheel drive, low MPG |
| **Van** | 🩵 | Multi-purpose and passenger vans | Highest passenger capacity, large fuel tank, heavy |

**Why does category matter for accident severity?**
Each category carries a different risk profile:
- A `Small` car absorbs less impact energy — lighter but more vulnerable
- A `Large` or `Van` vehicle is heavier and more structurally protective but harder to manoeuvre
- A `Sporty` car has higher top speeds and rear-wheel drive — higher crash risk at speed
- `AirBags`, `DriveTrain`, and `Horsepower` all contribute to how the model distinguishes these classes

---

## 8. How a User Input Flows Through the System

This is the **exact journey** a single prediction takes from the browser to the result, step by step:

```
User adjusts sidebar inputs (sliders + dropdowns)
         │
         ▼
[1] Collect all 23 feature values from user_inputs dict
    (18 numeric values + 5 categorical selections as strings)
         │
         ▼
[2] Encode categorical selections using saved encoders.pkl
    e.g. "Front" → 1  |  "Driver & Passenger" → 0  |  "Yes" → 1
         │
         ▼
[3] Build numpy array: row = [num_1, num_2, ..., num_18, cat_1, ..., cat_5]
         │
         ▼
[4] Scale the numeric part (columns 0–17) using scaler.pkl
    e.g. Weight=3200 → (3200 - mean) / std = 0.14
    (categorical columns 18–22 are NOT scaled — they stay as integers)
         │
         ▼
[5] model.predict(row_arr)
    → 300 Random Forest trees each vote on the category
    → Majority vote returns an integer: e.g. 3
         │
         ▼
[6] model.predict_proba(row_arr)
    → Returns probability for each of the 6 classes
    → e.g. [Small: 72%, Compact: 18%, Midsize: 6%, ...]
         │
         ▼
[7] le_target.inverse_transform([3]) → "Small"
         │
         ▼
[8] Display:
    ┌─────────────────────────────┐
    │  Predicted Severity: Small  │
    │  Confidence: 72.0%          │
    └─────────────────────────────┘
    + Probability breakdown bar chart
```

> 🔑 **The scaler and encoders must be the same objects fitted during training.** This is why they are saved to `.pkl` files. Using different scaling parameters would produce wrong predictions — a technique called **training-serving skew**.

---

## 9. Run It Locally (from GitHub)

Follow these steps exactly, in order.

### Step 1 — Prerequisites

Make sure you have Python 3.8+ installed:
```bash
python3 --version
```

### Step 2 — Clone the Repository

```bash
git clone https://github.com/splashray/Traffic-Accident-Severity-Prediction.git
cd Traffic-Accident-Severity-Prediction
```

> Replace `splashray` with your actual GitHub username.

### Step 3 — Install Dependencies

```bash
python3 -m pip install -r requirements.txt
```

> ⏳ This installs ~7 libraries (including scikit-learn, streamlit, matplotlib, seaborn). First time takes 2–5 minutes.

### Step 4 — Train the Model (generates the models/ folder)

```bash
python3 train.py
```

**Expected terminal output:**
```
============================================================
  TRAFFIC ACCIDENT SEVERITY PREDICTION — TRAINING
  Capstone Project · Group 45 · TechCrush Cohort 5
============================================================

✅ Dataset loaded. Shape: (93, 27)
📋 Cleaning data...
   Rows after cleaning:  89

🔧 Encoding categorical features...
   AirBags: ['Driver & Passenger', 'Driver only']
   ...

📊 Train size: 71, Test size: 18

🏆 Best model: Random Forest  (Accuracy: 88.89%)

✅ Saved artefacts:
   models/severity_model.pkl
   models/scaler.pkl
   models/encoders.pkl
   models/label_encoder_target.pkl
   models/options.pkl

🚀 Training complete! Run:  python3 -m streamlit run app.py
```

### Step 5 — Launch the Web App

```bash
python3 -m streamlit run app.py
```

**Expected terminal output:**
```
  You can now view your Streamlit app in your browser.

  Local URL:   http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Your browser should open automatically. If not, go to **http://localhost:8501** manually.

To stop the app: press `Ctrl + C` in the terminal.

### Optional — Run on a different port

```bash
python3 -m streamlit run app.py --server.port 8080
```

---

## 10. Deploy to Streamlit Cloud (from GitHub)

Streamlit Community Cloud is **free** and gives your app a public URL anyone can visit.

### Prerequisites
- The code must be pushed to a **public GitHub repository**
- The `models/` folder and all `.pkl` files must be **committed to GitHub** (Streamlit Cloud will NOT re-run `train.py` — it only runs `app.py`)

### Step 1 — Push Your Code to GitHub

If you haven't already, initialise git and push:

```bash
# Inside your project folder:
git init
git add .
git commit -m "Initial commit: Traffic Accident Severity Predictor"

# Create a new repo on https://github.com/new, then:
git remote add origin https://github.com/splashray/Traffic-Accident-Severity-Prediction.git
git branch -M main
git push -u origin main
```

> 📌 **Make sure the `models/` folder is included.** Check that you don't have a `.gitignore` that excludes `*.pkl` files.

Verify the files are on GitHub by visiting your repo URL and checking that `models/severity_model.pkl` appears.

### Step 2 — Deploy on Streamlit Cloud

1. Go to **https://share.streamlit.io** and sign in with your GitHub account
2. Click **"New app"**
3. Fill in the form:
   - **Repository:** `splashray/Traffic-Accident-Severity-Prediction`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **"Deploy!"**

Streamlit Cloud will install your `requirements.txt` and launch the app. In 2–3 minutes you'll have a public URL like:

```
https://your-username-traffic-accident-severity-predictor-app-xxxxx.streamlit.app
```

Share this URL with anyone — no installation needed on their side.

### Step 3 — Update the Deployed App

Every time you push changes to GitHub, Streamlit Cloud automatically redeploys:

```bash
git add .
git commit -m "Updated model / improved UI"
git push
```

---

## 11. Results Summary

| Metric | Value |
|---|---|
| **Dataset** | Cars93 (UCI) — 93 cars, 27 columns |
| **Target** | Vehicle type as severity label (6 classes) |
| **After cleaning** | 89 rows, 23 features |
| **Train / Test split** | 71 / 18 (80% / 20%) |
| **Best model** | Random Forest (300 trees) |
| **Best accuracy** | **88.89%** |
| **MLP accuracy** | 83.33% |
| **Logistic Regression** | 72.22% |

**Why Random Forest won:**
- 300 diverse decision trees prevent overfitting
- Ensemble voting is robust on small datasets
- Non-linear boundaries capture the complex relationships between car physics and category
- Built-in feature importance gives explainability

---

## 12. Quick Reference Card

```bash
# ═══════════ ONE-TIME SETUP ═══════════
git clone https://github.com/splashray/Traffic-Accident-Severity-Prediction.git
cd Traffic-Accident-Severity-Prediction
python3 -m pip install -r requirements.txt

# ═══════════ EVERY TIME YOU RUN IT ═══════════
python3 train.py                          # Step 1 — Train model, generate models/ folder
python3 -m streamlit run app.py           # Step 2 — Launch web app at localhost:8501

# ═══════════ PUSH UPDATES TO GITHUB ═══════════
git add .
git commit -m "describe your change"
git push
# → Streamlit Cloud auto-redeploys within ~2 minutes
```

---

*README written for the Traffic Accident Severity Predictor — Capstone Project · Group 45 · TechCrush Cohort 5 · June 2026*
