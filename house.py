import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Ensure folders exist
os.makedirs('images', exist_ok=True)
os.makedirs('models', exist_ok=True)

def create_dataset(n=1000):
    print("Step 1: Generating Synthetic Housing Data...")
    np.random.seed(42)
    data = {
        'sqft': np.random.randint(800, 5000, n),
        'bedrooms': np.random.randint(1, 6, n),
        'age': np.random.randint(0, 40, n),
        'location_score': np.random.uniform(1, 10, n)
    }
    df = pd.DataFrame(data)
    # Price logic: Base 50k + 200/sqft + 15k/bed - 800/year_age + 5k/loc_score
    df['price'] = 50000 + (df['sqft'] * 210) + (df['bedrooms'] * 12000) - \
                  (df['age'] * 700) + (df['location_score'] * 6000)
    df['price'] += np.random.normal(0, 8000, n) # Adding Noise
    return df

def run_pipeline():
    # 1. Load Data
    df = create_dataset()
    
    # 2. EDA: Correlation Heatmap
    plt.figure(figsize=(10,6))
    sns.heatmap(df.corr(), annot=True, cmap='RdYlGn')
    plt.title("Feature Correlation Analysis")
    plt.savefig('images/correlation_heatmap.png')
    
    # 3. Preprocessing
    X = df.drop('price', axis=1)
    y = df['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Model Training (Linear Regression)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    
    # 5. Model Training (Random Forest)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # 6. Evaluation
    rf_preds = rf.predict(X_test)
    print("\n--- Model Performance ---")
    print(f"Random Forest R2 Score: {r2_score(y_test, rf_preds):.4f}")
    print(f"Mean Absolute Error: ${mean_absolute_error(y_test, rf_preds):,.2f}")

    # 7. Visualization: Actual vs Predicted
    plt.figure(figsize=(10,6))
    plt.scatter(y_test, rf_preds, alpha=0.5, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted House Prices')
    plt.savefig('images/prediction_plot.png')

    # 8. Save Best Model
    joblib.dump(rf, 'models/house_model.pkl')
    print("\n✅ Model saved to models/house_model.pkl")

    # 9. Single Prediction
    sample = pd.DataFrame([[2400, 3, 10, 8.0]], columns=X.columns)
    price = rf.predict(sample)
    print(f"\n🏠 Prediction for 2400sqft, 3BHK, 10yr old, Loc:8.0 -> ${price[0]:,.2f}")

if __name__ == "__main__":
    run_pipeline()
