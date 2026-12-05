# 🌤️ Churn Insight

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-inference-013243?logo=numpy&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://customer-churn-predictor-dlann.vercel.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Pranav%20Sandbhor-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/pranavsandbhor/)

A modern web app that predicts whether a customer is likely to **stay or leave**, using a trained deep learning model. Results are explained in plain, human-friendly language, with the key factors behind each prediction and suggested next steps.

## 🔗 Live demo

👉 **[Try it here](https://customer-churn-predictor-dlann.vercel.app/)**

## ✨ Features

- 🌗 Light and dark themes (remembers your choice, follows your system setting by default)
- ⚡ **Live mode**: the prediction updates as you move a slider
- 🎛️ Interactive inputs: synced sliders and number boxes, segmented buttons, toggle switches
- 😊 Presets for loyal, at-risk and random customers, plus a reset button
- 🎯 Animated risk gauge with a plain-English verdict
- 🔍 "What is driving this?" breakdown of the factors behind each result
- 💡 Suggested next steps based on the risk factors
- 🕘 Prediction history and a copy-to-clipboard summary
- ✅ Input validation with friendly error messages
- 🔌 Simple JSON API

## 🧠 About the model

The model (`DLANN.pkl`) is a small Keras `Sequential` neural network for binary classification:

| Layer | Units | Activation |
|-------|-------|------------|
| Input | 10 features | n/a |
| Dense | 8 | ReLU |
| Dense | 10 | ReLU |
| Dense | 1 | Sigmoid |

TensorFlow is too large for Vercel's serverless size limit, so the trained weights are **embedded directly in `app.py`** and inference runs on plain NumPy. The `.pkl` file is not needed to run the app.

### Input features (in order)

| # | Feature | Encoding |
|---|---------|----------|
| 1 | Credit score | 300 to 900 |
| 2 | Country | France = 0, Germany = 1, Spain = 2 |
| 3 | Gender | Female = 0, Male = 1 |
| 4 | Age | years |
| 5 | Tenure | years with the bank |
| 6 | Balance | account balance |
| 7 | Number of products | 1 to 4 |
| 8 | Has credit card | 0 / 1 |
| 9 | Is active member | 0 / 1 |
| 10 | Estimated salary | annual salary |

> If your model was trained on a different feature order, edit `FEATURES`, `LIMITS` and `NAMES` in `app.py`, and the form fields in the page.

### ⚠️ Important: feature scaling

The model expects **standardized** inputs, but the scaler was not saved inside the pickle. `app.py` ships with default `MEAN` and `STD` values from the public Bank Customer Churn dataset.

For accurate results, replace them with the values from **your own** scaler. In your training notebook run:

```python
print(list(scaler.mean_))
print(list(scaler.scale_))
```

then paste the output into `MEAN` and `STD` in `app.py`.

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/customer-churn-predictor-dlann.git
cd customer-churn-predictor-dlann
pip install -r requirements.txt
flask --app app run
```

Open http://127.0.0.1:5000 in your browser.

## ☁️ Deploy on Vercel

1. Push this repo to GitHub.
2. In [Vercel](https://vercel.com), click **Add New, then Project**, and import the repo.
3. Click **Deploy**. Vercel detects Flask automatically, so no extra configuration is needed.

## 🔌 API

### `POST /api/predict`

Request:

```json
{
  "credit_score": 650,
  "geography": 0,
  "gender": 1,
  "age": 38,
  "tenure": 5,
  "balance": 60000,
  "num_products": 1,
  "has_card": 1,
  "is_active": 1,
  "salary": 100000
}
```

Response:

```json
{
  "probability": 5.9,
  "stay": 94.1,
  "level": "low",
  "headline": "Very likely to stay",
  "summary": "Out of 100 customers with this exact profile, about 6 are expected to leave...",
  "factors": [{ "name": "Activity", "impact": -25.5, "text": "..." }],
  "tips": ["Keep doing what works: ..."]
}
```

Invalid input returns HTTP 400 with `{ "error": "..." }`.

### `GET /api/health`

Returns `{ "status": "ok" }`.

## 📁 Project structure

```
.
├── app.py             # Flask app, embedded model weights, API and UI
├── requirements.txt   # Flask and NumPy
└── README.md
```

## 🛠️ Tech stack

Flask · NumPy · HTML, CSS and vanilla JavaScript · Vercel

## ⚖️ Disclaimer

Predictions are statistical estimates, not guarantees. Use them to support decisions, not to replace human judgement. Features such as gender and country should be handled carefully and in line with fairness and local regulations.

## 👤 Author

**Pranav Sandbhor**

- LinkedIn: [linkedin.com/in/pranavsandbhor](https://www.linkedin.com/in/pranavsandbhor/)
- Live demo: [customer-churn-predictor-dlann.vercel.app](https://customer-churn-predictor-dlann.vercel.app/)

If you find this project useful, consider giving it a ⭐ on GitHub.

## 📄 License

Released under the [MIT License](LICENSE). Add a `LICENSE` file to your repo (GitHub can generate one for you).`.pkl` file is not needed to run the app.

### Input features (in order)

| # | Feature | Encoding |
|---|---------|----------|
| 1 | Credit score | 300 to 900 |
| 2 | Country | France = 0, Germany = 1, Spain = 2 |
| 3 | Gender | Female = 0, Male = 1 |
| 4 | Age | years |
| 5 | Tenure | years with the bank |
| 6 | Balance | account balance |
| 7 | Number of products | 1 to 4 |
| 8 | Has credit card | 0 / 1 |
| 9 | Is active member | 0 / 1 |
| 10 | Estimated salary | annual salary |

> If your model was trained on a different feature order, edit `FEATURES`, `LIMITS` and `NAMES` in `app.py`, and the form fields in the page.

### ⚠️ Important: feature scaling

The model expects **standardized** inputs, but the scaler was not saved inside the pickle. `app.py` ships with default `MEAN` and `STD` values from the public Bank Customer Churn dataset.

For accurate results, replace them with the values from **your own** scaler. In your training notebook run:

```python
print(list(scaler.mean_))
print(list(scaler.scale_))
```

then paste the output into `MEAN` and `STD` in `app.py`.

## 🚀 Run locally

```bash
git clone https://github.com/<your-username>/churn-insight.git
cd churn-insight
pip install -r requirements.txt
flask --app app run
```

Open http://127.0.0.1:5000 in your browser.

## ☁️ Deploy on Vercel

1. Push this repo to GitHub.
2. In [Vercel](https://vercel.com), click **Add New, then Project**, and import the repo.
3. Click **Deploy**. Vercel detects Flask automatically, so no extra configuration is needed.

## 🔌 API

### `POST /api/predict`

Request:

```json
{
  "credit_score": 650,
  "geography": 0,
  "gender": 1,
  "age": 38,
  "tenure": 5,
  "balance": 60000,
  "num_products": 1,
  "has_card": 1,
  "is_active": 1,
  "salary": 100000
}
```

Response:

```json
{
  "probability": 5.9,
  "stay": 94.1,
  "level": "low",
  "headline": "Very likely to stay",
  "summary": "Out of 100 customers with this exact profile, about 6 are expected to leave...",
  "factors": [{ "name": "Activity", "impact": -25.5, "text": "..." }],
  "tips": ["Keep doing what works: ..."]
}
```

Invalid input returns HTTP 400 with `{ "error": "..." }`.

### `GET /api/health`

Returns `{ "status": "ok" }`.

## 📁 Project structure

```
churn-insight/
├── app.py             # Flask app, embedded model weights, API and UI
├── requirements.txt   # Flask and NumPy
└── README.md
```

## 🛠️ Tech stack

Flask · NumPy · HTML, CSS and vanilla JavaScript · Vercel

## ⚖️ Disclaimer

Predictions are statistical estimates, not guarantees. Use them to support decisions, not to replace human judgement. Features such as gender and country should be handled carefully and in line with fairness and local regulations.

## 📄 License

Released under the [MIT License](LICENSE). Add a `LICENSE` file to your repo (GitHub can generate one for you).
