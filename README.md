# Energy-Spike-Predictor
A comparative study of Gradient Boosting (LightGBM/XGBoost) and Bagging (Random Forest) architectures for predicting residential energy consumption. This project focuses on capturing volatile energy 'spikes' through advanced rolling-window statistics and human-activity feature engineering, achieving a stable $R^2$ performance on the  Appliance data


# Smart Home Energy Consumption Predictor ⚡

This repository contains a machine learning pipeline designed to predict appliance energy usage in smart homes. By leveraging tree-based ensemble models, the project achieves high accuracy and stability, specifically addressing the challenge of predicting sudden energy spikes.

## 🚀 The Challenge
Predicting energy consumption is difficult due to the "noisy" nature of human behavior. Traditional models often fail to capture sudden increases in usage (spikes). This project implements custom feature engineering to solve this, focusing on **Volatility Tracking**.

## 📊 Key Results
| Model | Test R2 Score | Overfitting Gap | Note |
| :--- | :--- | :--- | :--- |
| **Random Forest** | **0.578** | 0.109 | Best overall accuracy. |
| **LightGBM** | 0.563 | **0.066** | Most stable/Generalizable. |
| **Ensemble** | **~0.59+** | - | Weighted Blend (RF + LGBM). |

## 🛠️ Feature Engineering "Secret Sauce"
To beat standard regression models, we engineered:
* **Rolling Volatility:** `rolling_std_hour` to signal upcoming energy surges.
* **Human Activity Periods:** Categorizing time into `Deep Sleep`, `Morning Rush`, and `Peak Evening`.
* **Lag Features:** Capturing temporal momentum using previous hours' consumption.
* **Weighted Training:** Penalizing models more for missing high-consumption peaks.



## 📁 Project Structure
* `Energy_Prediction_Notebook.ipynb`: The main pipeline including EDA, Feature Engineering, and Model Comparison.
* `data/`: Raw and processed versions of the UCI Appliances Energy Dataset.

## 🛠️ Installation
```bash
pip install lightgbm xgboost scikit-learn pandas matplotlib seaborn
