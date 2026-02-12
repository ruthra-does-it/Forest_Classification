import pandas as pd

# Load the dataset from Mac Downloads folder
df = pd.read_csv("/Users/rudyman/Downloads/cover_type (1).csv")

# Display basic info
print("Shape of the dataset:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
# Dataset shape and structure
print("Dataset shape:", df.shape)
print("\nColumn info:")
print(df.info())

# Summary statistics
print("\nSummary statistics:")
print(df.describe())

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Check for duplicate rows
print("\nNumber of duplicate rows:", df.duplicated().sum())

# Class distribution of target variable
print("\nCover_Type class distribution:")
print(df['Cover_Type'].value_counts())
# Check again for missing values
print("Missing values:\n", df.isnull().sum())

# If any, fill numerical columns with median (robust to outliers)
df.fillna(df.median(numeric_only=True), inplace=True)
from scipy.stats import zscore
import numpy as np

# Select only numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Apply Z-score and cap outliers
for col in num_cols:
    z_scores = zscore(df[col])
    df[col] = np.where(z_scores > 3, df[col].mean(), df[col])
    df[col] = np.where(z_scores < -3, df[col].mean(), df[col])
    from scipy.stats import skew

# Check skewness
skewed_cols = df[num_cols].apply(lambda x: skew(x)).sort_values(ascending=False)
print("\nSkewed columns:\n", skewed_cols[skewed_cols > 1])

# Apply log1p to highly skewed columns
for col in skewed_cols[skewed_cols > 1].index:
    df[col] = np.log1p(df[col])
    import numpy as np

# Step 1: Replace infinite values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Step 2: Impute NaNs with median (robust to outliers)
df.fillna(df.median(numeric_only=True), inplace=True)

# Step 3: Convert all columns to float32 safely
df = df.astype(np.float32, errors='ignore')
# Derived feature: Total distance to hydrology
df['Total_Distance_To_Hydrology'] = df['Horizontal_Distance_To_Hydrology'] + df['Vertical_Distance_To_Hydrology']

# Derived feature: Shade difference
df['Hillshade_Diff_Morning_Evening'] = df['Hillshade_9am'] - df['Hillshade_3pm']
from sklearn.preprocessing import LabelEncoder
import pickle

# Encode the target variable
le = LabelEncoder()
df['Cover_Type'] = le.fit_transform(df['Cover_Type'])

# Save the encoder for deployment
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
import matplotlib.pyplot as plt
import seaborn as sns

# Sample numerical columns
num_features = ['Elevation', 'Slope', 'Horizontal_Distance_To_Roadways']

# Histograms
for col in num_features:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()
# Boxplot for Elevation vs Cover_Type
plt.figure(figsize=(8, 5))
sns.boxplot(x='Cover_Type', y='Elevation', data=df)
plt.title('Elevation vs Cover_Type')
plt.xlabel('Cover_Type')
plt.ylabel('Elevation')
plt.tight_layout()
plt.show()
# Class distribution barplot
plt.figure(figsize=(6, 4))
sns.countplot(x='Cover_Type', data=df)
plt.title('Cover_Type Class Distribution')
plt.xlabel('Cover_Type')
plt.ylabel('Count')
plt.tight_layout()
plt.show()
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Split data
X = df.drop('Cover_Type', axis=1)
y = df['Cover_Type']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit baseline model
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Plot feature importances
importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(x=top_features.values, y=top_features.index)
plt.title('Top 10 Feature Importances')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
from imblearn.over_sampling import RandomOverSampler
from collections import Counter

# Apply only on training data
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(X_train, y_train)

# Check new class distribution
print("Original class distribution:", Counter(y_train))
print("Resampled class distribution:", Counter(y_resampled))
 #Get feature importances
importances = pd.Series(rf.feature_importances_, index=X.columns)

# Sort and display top 20
top_features = importances.sort_values(ascending=False).head(20)
print("Top 20 important features:\n", top_features)
# Select top 30 features
selected_features = importances.sort_values(ascending=False).head(30).index.tolist()

# Reduce feature set
X_train_selected = X_resampled[selected_features]
X_test_selected = X_test[selected_features]
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# Dictionary to store models and results
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
}

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train_selected, y_resampled)
    y_pred = model.predict(X_test_selected)
    
    print(f"\n🔍 {name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
from sklearn.model_selection import RandomizedSearchCV

# Define parameter distribution
param_dist = {
    'n_estimators': [100, 150, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Initialize model
rf = RandomForestClassifier(random_state=42)

# Randomized search with 10 iterations and 3-fold CV
random_search = RandomizedSearchCV(estimator=rf, param_distributions=param_dist,
                                   n_iter=10, cv=3, scoring='accuracy',
                                   n_jobs=-1, verbose=1, random_state=42)

# Fit on resampled training data
random_search.fit(X_train_selected, y_resampled)

# Best parameters and score
print("Best Parameters:", random_search.best_params_)
print("Best Accuracy Score:", random_search.best_score_)
import joblib
from sklearn.ensemble import RandomForestClassifier

# Step 1: Select top 30 features based on importances
selected_features = importances.sort_values(ascending=False).head(30).index.tolist()

# Step 2: Reduce feature set
X_train_selected = X_resampled[selected_features]
X_test_selected = X_test[selected_features]

# Step 3: Train Final Model with Best Parameters
final_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=2,
    random_state=42
)

final_model.fit(X_train_selected, y_resampled)

# Step 4: Save both model and selected feature list
joblib.dump(final_model, 'best_forest_cover_model.pkl')
joblib.dump(selected_features, 'selected_features.pkl')

print("✅ Model and selected features saved successfully!")
import pandas as pd

# Assume your dataset is already loaded as df
# and has the same feature names used in training
# plus the target column "Cover_Type"

# Select a few rows for testing
sample_df = df[selected_features + ["Cover_Type"]].head(20)

# Save to CSV
sample_df.to_csv("test_samples.csv", index=False)

print("✅ Test CSV saved as test_samples.csv")

    