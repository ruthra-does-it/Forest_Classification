# 🌲 Forest Classification Project

A machine learning project for classifying forest cover types using multiple algorithms and a Streamlit dashboard for interactive data exploration and preprocessing.

## 📋 Project Overview

This project builds and deploys a forest cover type classification system. It includes:
- **Data preprocessing pipeline** with outlier handling and feature engineering
- **Multiple ML models** (Random Forest, XGBoost, Logistic Regression, KNN, Decision Tree)
- **Interactive Streamlit dashboard** for data exploration and analysis
- **Hyperparameter optimization** using RandomizedSearchCV
- **Model persistence** with joblib serialization

## 📁 Project Structure

```
Forest Classification/
├── app.py                              # Streamlit dashboard application
├── forest_lassification.py             # ML pipeline and model training script
├── readme.md                           # Project documentation
├── best_forest_cover_model.pkl         # Trained Random Forest model
├── selected_features.pkl               # Selected top 30 features
├── label_encoder.pkl                   # Label encoder for target variable
├── forest_classification_processed.csv # Processed dataset (generated)
└── test_samples.csv                    # Test samples for evaluation
```

## 🚀 Getting Started

### Prerequisites

Install required packages:

```bash
pip install streamlit pandas numpy scipy scikit-learn xgboost imbalanced-learn matplotlib seaborn joblib
```

### Dataset

Place your forest cover type dataset at:
```
/Users/rudyman/Downloads/cover_type (1).csv
```

Or update the path in `app.py` (line 11) and `forest_lassification.py` (line 4).

## 📊 Usage

### Option 1: Interactive Dashboard (app.py)

Run the Streamlit application:

```bash
streamlit run app.py
```

The dashboard provides four main tabs:
- **📊 Overview**: Dataset statistics and first rows
- **🔍 Data Quality**: Missing values, duplicates, and class distribution
- **📈 Analysis**: Skewness analysis for selected columns
- **🧹 Preprocessing**: Data cleaning with outlier handling and download option

### Option 2: Model Training Pipeline (forest_lassification.py)

Run the complete ML pipeline:

```bash
python forest_lassification.py
```

This executes:
1. Data loading and exploration
2. Missing value imputation
3. Outlier detection and handling (Z-score method)
4. Skewness correction (log transformation)
5. Feature engineering (derived features)
6. Label encoding
7. Exploratory data visualization
8. Model training and evaluation
9. Hyperparameter tuning
10. Final model selection and persistence

## 🔧 Data Preprocessing Pipeline

### Steps Applied:

1. **Missing Values**: Filled with median values (robust to outliers)
2. **Outliers**: Detected using Z-score threshold (±3) and replaced with column mean
3. **Infinite Values**: Replaced with NaN and imputed with median
4. **Skewness**: Log transformation applied to highly skewed columns (skew > 1)
5. **Feature Engineering**:
   - `Total_Distance_To_Hydrology`: Sum of horizontal and vertical distance
   - `Hillshade_Diff_Morning_Evening`: Difference between morning and evening hillshade
6. **Data Type**: Converted to float32 for memory efficiency
7. **Class Imbalance**: Random oversampling applied to training data

## 🤖 Machine Learning Models

The pipeline trains and evaluates five models:

| Model | Best For |
|-------|----------|
| **Random Forest** | Ensemble learning, feature importance |
| **XGBoost** | Gradient boosting, high performance |
| **Decision Tree** | Interpretability, baseline comparison |
| **Logistic Regression** | Linear classification, baseline |
| **KNN** | Non-parametric, instance-based learning |

### Hyperparameter Optimization

RandomizedSearchCV is used to find optimal Random Forest parameters:

```python
param_dist = {
    'n_estimators': [100, 150, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
```

**Best Parameters Found:**
- n_estimators: 150
- max_depth: None
- min_samples_split: 10
- min_samples_leaf: 2

## 📈 Feature Selection

The top 30 features by importance are selected for the final model:

```python
selected_features = importances.sort_values(ascending=False).head(30).index.tolist()
```

This reduces dimensionality while maintaining model performance.

## 💾 Model Persistence

Trained artifacts are saved for deployment:

- `best_forest_cover_model.pkl`: Final Random Forest model
- `selected_features.pkl`: Top 30 features list
- `label_encoder.pkl`: Target variable encoder

Load models:

```python
import joblib

model = joblib.load('best_forest_cover_model.pkl')
features = joblib.load('selected_features.pkl')
predictions = model.predict(X_test[features])
```

## 📊 Visualizations

The script generates:
- Histograms with KDE for feature distributions
- Boxplots for elevation vs cover type
- Class distribution bar chart
- Feature importance rankings (top 10)

## 🎯 Key Metrics

After training, the script outputs:
- **Accuracy Score**: Model performance on test set
- **Confusion Matrix**: Prediction breakdown
- **Classification Report**: Precision, recall, F1-score per class

## 🔄 Workflow Summary

```
Load Data → Data Cleaning → Feature Engineering → 
Exploratory Analysis → Model Training → 
Hyperparameter Tuning → Model Evaluation → Save Model
```

## 📝 Notes

- The dataset is imbalanced; RandomOverSampling is applied to training data only
- Test set is not resampled to get unbiased performance estimates
- Z-score outlier handling replaces extreme values with column mean
- Log transformation (log1p) handles skewed distributions safely

## 🐛 Troubleshooting

**Issue**: Dataset not found
- **Solution**: Update the file path in both scripts to match your dataset location

**Issue**: Memory error with large datasets
- **Solution**: The script converts to float32; increase available RAM or reduce dataset size

**Issue**: Class imbalance warnings
- **Solution**: RandomOverSampler is already applied in the pipeline

## 📖 References

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Imbalanced-learn Documentation](https://imbalanced-learn.org/)

## 📄 License

This project is provided as-is for educational and research purposes.

## 👨‍💻 Author

Forest Classification Project

---

**Last Updated**: 2024