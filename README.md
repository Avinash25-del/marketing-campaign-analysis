# 📊 Marketing Campaign Analysis

## 📌 Project Overview
This project analyzes the impact of marketing campaign spend on key performance metrics including impressions, clicks, and conversions. It uses data-driven techniques and machine learning models to evaluate campaign effectiveness and optimize marketing strategies.

## 🎯 Objectives
- Analyze the relationship between marketing spend and impressions.
- Evaluate how clicks influence conversion performance.
- Build predictive models to forecast conversions and improve ROAS.

## 📂 Dataset
The project uses the Blinkit Marketing Performance Dataset including:
- Spend
- Impressions
- Clicks
- Conversions
- Revenue Generated
- ROAS

Dataset is loaded via local file or external link from `data/data_source.txt`.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## ⚙️ Project Structure
marketing-campaign-analysis/
│
├── data/
├── notebooks/
├── src/
├── outputs/
├── requirements.txt
└── README.md

## 🔍 Exploratory Data Analysis
- Spend vs Impressions
- Impressions vs Clicks
- Clicks vs Conversions
- Correlation Heatmap

## 🧠 Feature Engineering
- CTR = Clicks / Impressions
- Conversion Rate = Conversions / Clicks

## 🤖 Models Used
- Linear Regression
- Random Forest

## 📈 Model Evaluation
- R² Score
- RMSE

## 📊 Outputs
- Graphs → outputs/figures/
- Results → outputs/results/

## ▶️ How to Run

1. Install dependencies:
py -m pip install -r requirements.txt

2. Run model:
py src/model.py

## 🚀 Key Insights
- Spend impacts impressions and engagement
- Random Forest performs better for prediction

