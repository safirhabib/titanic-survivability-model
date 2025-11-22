# Titanic Survival Prediction – Machine Learning Project

## Overview
This project builds a predictive model to determine whether a passenger survived the Titanic disaster. The workflow covers the full data science pipeline, including data cleaning, exploratory data analysis (EDA), feature engineering, model training, and hyperparameter optimization.

## Dataset
The dataset contains 891 passenger records with the following key fields:
- Demographics (age, sex)
- Socio-economic status (passenger class, fare)
- Family information
- Ticket and cabin information

## 1. Data Cleaning
- Filled missing Age values with the mean.
- Removed two rows with missing Embarked values.
- Extracted deck information from Cabin and replaced missing values with "Unknown".
- Dropped irrelevant columns: passenger_id, ticket, cabin, and name (after extracting titles).

## 2. Feature Engineering
Created several additional features to improve model performance:

### Categorical Encoding
- One-hot encoded: sex, deck, title, passenger class, embarked.

### Extracted Features
- `title`: extracted from passenger names, with rare titles grouped.
- `family_size`: sib_sp + parch + 1.
- `is_alone`: indicates whether a passenger traveled alone.
- `has_cabin`: whether cabin information was present.

### Additional Features
- Deck category based on cabin letter.
- Simplified gender encoding.

## 3. Model Training
Trained multiple models:
- Logistic Regression  
- Random Forest Classifier  
- Gradient Boosting Classifier  

Performed train-test split with an 80/20 ratio.

## 4. Model Evaluation
Evaluated using:
- Accuracy  
- Precision  
- Recall  
- F1 Score  
- ROC-AUC  
- Confusion Matrix

Initial logistic regression provided strong baseline performance.

## 5. Hyperparameter Optimization
Used GridSearchCV to optimize:
- Logistic Regression (C, penalty, solver)
- Gradient Boosting (n_estimators, max_depth, learning_rate)

The optimized Gradient Boosting Classifier achieved the best balance of accuracy and generalization.

## 6. Feature Importance
Interpreted key predictors:
- Positive impact: deck_E, title_Mrs, deck_D, fare
- Negative impact: title_Mr, title_Rare, passenger class 3, sib_sp, embarked_S, has_cabin, is_alone

These reflect known patterns of survival chances on the Titanic.

## 7. Final Model
The tuned Gradient Boosting model is selected as the final model due to its strong predictive performance and balanced evaluation metrics.

## Technologies Used
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Scikit-learn  

## How to Run
1. Install dependencies:  
   `pip install pandas numpy scikit-learn matplotlib`
2. Run the notebook or Python script.
3. The final model can be saved with pickle for deployment.

