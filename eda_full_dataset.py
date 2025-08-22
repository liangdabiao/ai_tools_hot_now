import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def eda_full_dataset(csv_file_path: str) -> None:
    """
    Performs Exploratory Data Analysis (EDA) on the cleaned full AI tools dataset.

    Args:
        csv_file_path: Path to the cleaned dataset CSV file.
    """
    try:
        # 1. Load the cleaned data
        df = pd.read_csv(csv_file_path)
        # Re-parse 'created_at' as it might have been saved as string
        df['created_at'] = pd.to_datetime(df['created_at'])
        
        print("--- Exploratory Data Analysis (EDA) of Full Dataset ---")
        print(f"Dataset file: {csv_file_path}")
        print(f"Dataset shape: {df.shape}")

        # 2. Distribution of key metrics
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Distribution of Key Metrics (Full Dataset)', fontsize=16)

        # Monthly Visits (use log scale due to wide range)
        axes[0, 0].hist(df['month_visited_count'], bins=50, edgecolor='black', color='skyblue')
        axes[0, 0].set_xlabel('Monthly Visits')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Monthly Visits')
        axes[0, 0].set_xscale('log') # Log scale for better visualization

        # Growth (use log scale)
        axes[0, 1].hist(df['growth'], bins=50, edgecolor='black', color='lightgreen')
        axes[0, 1].set_xlabel('Growth')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Growth')
        axes[0, 1].set_xscale('log')

        # Growth Rate (filtered for better visualization, e.g., < 100)
        filtered_gr = df[df['growth_rate'] < 100]
        axes[1, 0].hist(filtered_gr['growth_rate'], bins=50, edgecolor='black', color='salmon')
        axes[1, 0].set_xlabel('Growth Rate')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Growth Rate (< 100)')

        # Tag Count
        axes[1, 1].hist(df['tag_count'], bins=20, edgecolor='black', color='orchid')
        axes[1, 1].set_xlabel('Number of Tags')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Distribution of Tag Count')

        plt.tight_layout()
        plt.show()
        fig.savefig('eda_distributions_full.png')
        print("EDA distribution plots saved to 'eda_distributions_full.png'")

        # 3. Correlation Analysis
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        corr_matrix = df[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax2)
        ax2.set_title('Correlation Matrix of Key Metrics')
        plt.show()
        fig2.savefig('eda_correlation_full.png')
        print("EDA correlation plot saved to 'eda_correlation_full.png'")
        
        # 4. Top tools by metrics
        print("\n--- Top 10 Tools by Key Metrics ---")
        top_by_visits = df.nlargest(10, 'month_visited_count')[['name', 'month_visited_count']]
        print("Top 10 by Monthly Visits:")
        print(top_by_visits.to_string(index=False))

        top_by_growth = df.nlargest(10, 'growth')[['name', 'growth']]
        print("\nTop 10 by Growth:")
        print(top_by_growth.to_string(index=False))

        # Filter for meaningful growth rate calculation
        filtered_df_gr = df[df['month_visited_count'] > 1000]
        top_by_growth_rate = filtered_df_gr.nlargest(10, 'growth_rate')[['name', 'growth_rate', 'month_visited_count']]
        print("\nTop 10 by Growth Rate (Min. 1000 visits):")
        print(top_by_growth_rate.to_string(index=False))

        # 5. Tag Analysis
        print("\n--- Tag Analysis ---")
        # Flatten tag lists
        all_tags = [tag for sublist in df['tag_list'] for tag in sublist]
        tag_counts = pd.Series(all_tags).value_counts()
        
        print(f"Total unique tags: {len(tag_counts)}")
        print("Top 20 Most Common Tags:")
        print(tag_counts.head(20).to_string())
        
        # 6. Time Series Analysis (if 'date' column is useful)
        # For now, let's just check the range of 'created_at'
        print(f"\n--- Time Analysis ---")
        print(f"Data creation date range: {df['created_at'].min()} to {df['created_at'].max()}")
        # If 'date' column represents different time points, we could group by it.
        # Here, it seems to be a static snapshot date.

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during EDA: {e}")


if __name__ == "__main__":
    CSV_FILE = "all_ai_tools_cleaned.csv"
    eda_full_dataset(CSV_FILE)