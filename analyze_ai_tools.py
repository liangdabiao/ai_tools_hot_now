import pandas as pd


def analyze_ai_tools(csv_file_path: str) -> None:
    """
    Performs basic analysis on the AI tools data.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        print("--- AI Tools Data Analysis ---")
        print(f"Total number of tools: {len(df)}")
        print("\n--- Column Names ---")
        print(df.columns.tolist())
        
        # Basic statistics for numerical columns
        print("\n--- Numerical Data Statistics ---")
        print(df.describe())
        
        # Top tools by monthly visits
        print("\n--- Top 10 Tools by Monthly Visits ---")
        top_by_visits = df.nlargest(10, 'month_visited_count')[['name', 'month_visited_count', 'growth_rate']]
        print(top_by_visits.to_string(index=False))
        
        # Top tools by growth rate (filtering out potential anomalies or very low base numbers)
        # Let's filter for tools with at least 1000 monthly visits to make growth rate more meaningful
        filtered_df = df[df['month_visited_count'] >= 1000]
        print("\n--- Top 10 Tools by Growth Rate (Min. 1000 monthly visits) ---")
        top_by_growth = filtered_df.nlargest(10, 'growth_rate')[['name', 'month_visited_count', 'growth_rate']]
        print(top_by_growth.to_string(index=False))
        
        # Analyze tags
        print("\n--- Tag Analysis ---")
        # Split tags and explode them for counting
        all_tags = df['tags'].str.split(', ').explode()
        tag_counts = all_tags.value_counts()
        print(f"Total unique tags: {len(tag_counts)}")
        print("\n--- Top 20 Most Common Tags ---")
        print(tag_counts.head(20).to_string())
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except pd.errors.EmptyDataError:
        print(f"Error: File {csv_file_path} is empty.")
    except Exception as e:
        print(f"An unexpected error occurred during analysis: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_from_json.csv"
    analyze_ai_tools(CSV_FILE)