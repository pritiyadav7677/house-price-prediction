# 🏡 House Price Prediction using Machine Learning

## 📌 Project Overview

This project predicts house sale prices using Machine Learning. It uses the Ames Housing Dataset and Ridge Regression to estimate house prices based on various property features.

A user-friendly web application is developed using Streamlit, allowing users to enter house details and get predicted prices instantly.

## 🎯 Problem Statement

The objective is to build a Machine Learning model that can predict residential house prices based on features such as:

- Overall Quality
- Living Area
- Year Built
- Lot Area
- Number of Bedrooms and Bathrooms
- Garage Capacity
- Neighborhood

## 📂 Dataset

The project uses the Ames Housing Dataset.

The dataset contains information about residential properties, including:

- Property characteristics
- Building quality and condition
- Area measurements
- Garage and basement details
- Neighborhood information
- Sale prices

## 🔍 Exploratory Data Analysis (EDA)

The following EDA tasks were performed:

- Understanding dataset structure
- Checking missing values
- Analyzing numerical and categorical features
- Studying feature distributions
- Understanding correlations between features

## ⚙️ Feature Engineering

The following preprocessing techniques were applied:

- Handling missing values
- Encoding categorical variables
- Creating new features
- Feature selection
- Preparing numerical and categorical data for model training

Some engineered features include:
- TotalSF
- TotalBathrooms
- HouseAge
- YearsSinceRemodel

## 🤖 Machine Learning Model

**Algorithm:** Ridge Regression

Ridge Regression was selected to build the house price prediction model.

The following steps were performed:

1. Train-test split (80:20)
2. Feature scaling using StandardScaler
3. Model training using Ridge Regression
4. Prediction on test data
5. Model evaluation

## 📊 Model Evaluation

The model was evaluated using the following metrics:

| Evaluation Metric | Score |
|---|---:|
| R² Score | 0.8479 |
| MAE | 20,424.80 |
| RMSE | 34,151.93 |

The model achieved an R² score of approximately 84.79% on the test dataset.

## 🖥️ Streamlit Web Application

A Streamlit web application was developed to make predictions interactive and user-friendly.

### Features:
- Interactive input fields
- Neighborhood selection
- Real-time house price prediction
- Prediction history
- Easy-to-use interface

The application accepts 15 user inputs and prepares the 39 features required by the trained model.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seab