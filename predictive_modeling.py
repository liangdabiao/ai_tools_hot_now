import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np


def predict_monthly_visits(csv_file_path: str) -> None:
    """
    Predicts monthly visits using a Random Forest Regressor based on various features.

    Args:
        csv_file_path: Path to the processed CSV file.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Feature engineering
        # 1. Parse 'created_at' to get 'days_since_creation'
        df['created_at'] = pd.to_datetime(df['created_at'])
        latest_date = df['created_at'].max()
        df['days_since_creation'] = (latest_date - df['created_at']).dt.days
        
        # 2. Use 'tag_count' (already calculated in processing step)
        # 3. Use 'growth' as a feature
        # 4. Use 'word_count' from description (already calculated)
        # 5. One-hot encode tags (simplified: use top N tags)
        top_tags = ['ai', 'ai video generator', 'ai image generator', 'image to video', 'ai tools', 
                    'image editing', 'ai photo editor', 'background remover', 'text to video', 'ai chat']
        for tag in top_tags:
            df[f'has_tag_{tag.replace(" ", "_")}'] = df['tags'].fillna('').str.lower().str.contains(tag).astype(int)
        
        # Select features and target
        feature_cols = ['tag_count', 'growth', 'word_count', 'days_since_creation'] + [f'has_tag_{tag.replace(" ", "_")}' for tag in top_tags]
        target_col = 'month_visited_count'
        
        X = df[feature_cols]
        y = df[target_col]
        
        # Handle any remaining NaN values
        X = X.fillna(0)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train the model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Evaluate the model
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print("--- Monthly Visit Prediction Model (Random Forest) ---")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"R-squared Score: {r2:.2f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
        feature_importance = feature_importance.sort_values('importance', ascending=False)
        print("\n--- Feature Importance ---")
        print(feature_importance.to_string(index=False))
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during visit prediction: {e}")


def predict_growth_rate(csv_file_path: str) -> None:
    """
    Predicts growth rate using a Random Forest Regressor based on various features.

    Args:
        csv_file_path: Path to the processed CSV file.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Feature engineering (similar to above)
        df['created_at'] = pd.to_datetime(df['created_at'])
        latest_date = df['created_at'].max()
        df['days_since_creation'] = (latest_date - df['created_at']).dt.days
        
        # Filter for tools with meaningful growth rate calculation
        df_filtered = df[df['month_visited_count'] >= 1000].copy()
        
        top_tags = ['ai', 'ai video generator', 'ai image generator', 'image to video', 'ai tools', 
                    'image editing', 'ai photo editor', 'background remover', 'text to video', 'ai chat']
        for tag in top_tags:
            df_filtered[f'has_tag_{tag.replace(" ", "_")}'] = df_filtered['tags'].fillna('').str.lower().str.contains(tag).astype(int)
        
        # Select features and target
        feature_cols = ['tag_count', 'month_visited_count', 'word_count', 'days_since_creation'] + [f'has_tag_{tag.replace(" ", "_")}' for tag in top_tags]
        target_col = 'growth_rate'
        
        X = df_filtered[feature_cols]
        y = df_filtered[target_col]
        
        # Handle any remaining NaN values
        X = X.fillna(0)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train the model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Evaluate the model
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print("\n--- Growth Rate Prediction Model (Random Forest) ---")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"R-squared Score: {r2:.2f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
        feature_importance = feature_importance.sort_values('importance', ascending=False)
        print("\n--- Feature Importance ---")
        print(feature_importance.to_string(index=False))
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during growth rate prediction: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv"
    
    predict_monthly_visits(CSV_FILE)
    predict_growth_rate(CSV_FILE)