import pandas as pd


def initial_data_exploration(csv_file_path: str) -> None:
    """
    Performs initial exploration of the full AI tools dataset.

    Args:
        csv_file_path: Path to the full dataset CSV file.
    """
    try:
        # 1. Load the data
        df = pd.read_csv(csv_file_path)
        
        print("--- Initial Data Exploration of Full Dataset ---")
        print(f"Dataset file: {csv_file_path}")
        
        # 2. Basic info
        print("\n1. Basic Info:")
        print(f"   Total number of tools: {len(df)}")
        print(f"   Number of columns: {len(df.columns)}")
        print(f"   Columns: {list(df.columns)}")
        
        # 3. Data types
        print("\n2. Data Types:")
        print(df.dtypes.to_string())
        
        # 4. Check for missing values
        print("\n3. Missing Values:")
        print(df.isnull().sum().to_string())
        
        # 5. Sample data
        print("\n4. Sample Data (first 5 rows):")
        print(df.head().to_string())
        
        # 6. Summary statistics for numerical columns
        print("\n5. Summary Statistics for Numerical Columns:")
        print(df.describe().to_string())
        
        # 7. Unique values in 'tags' (first few)
        print("\n6. Sample Unique Tags:")
        unique_tags = df['tags'].dropna().unique()
        for i in range(min(5, len(unique_tags))):
            print(f"   - {unique_tags[i]}")
            
        # 8. Plan for next steps
        print("\n--- Analysis Plan for Full Dataset ---")
        print("1. Data Cleaning:")
        print("   - Handle missing values.")
        print("   - Standardize 'tags' column (split, strip, lowercase).")
        print("   - Parse 'created_at' datetime.")
        print("2. Exploratory Data Analysis (EDA):")
        print("   - Distribution of monthly visits, growth, growth rate.")
        print("   - Correlation analysis.")
        print("   - Trend analysis over 'date' if applicable.")
        print("3. Text Preprocessing:")
        print("   - Clean 'description' text.")
        print("4. Advanced Analysis:")
        print("   - Keyword/Tag analysis.")
        print("   - Clustering (tags, descriptions).")
        print("   - Predictive modeling (if goal is prediction).")
        print("5. Visualization:")
        print("   - Create dashboards or static plots for insights.")

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except pd.errors.EmptyDataError:
        print(f"Error: File {csv_file_path} is empty.")
    except Exception as e:
        print(f"An unexpected error occurred during initial exploration: {e}")


if __name__ == "__main__":
    CSV_FILE = "all_ai_tools.csv"
    initial_data_exploration(CSV_FILE)