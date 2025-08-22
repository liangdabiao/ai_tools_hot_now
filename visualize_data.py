import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_data(csv_file_path: str) -> None:
    """
    Creates visualizations for key metrics in the AI tools data.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # Preprocess data to add 'tag_count' column
        df['tag_count'] = df['tags'].apply(lambda x: len(x.split(',')) if pd.notna(x) else 0)
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('AI Tools Data Analysis Visualizations', fontsize=16)

        # 1. Top 10 tools by monthly visits (Bar chart)
        top_by_visits = df.nlargest(10, 'month_visited_count')
        axes[0, 0].barh(top_by_visits['name'], top_by_visits['month_visited_count'], color='skyblue')
        axes[0, 0].set_xlabel('Monthly Visits')
        axes[0, 0].set_title('Top 10 Tools by Monthly Visits')
        axes[0, 0].tick_params(axis='y', labelsize=8) # Adjust font size for tool names

        # 2. Distribution of monthly visits (Histogram)
        axes[0, 1].hist(df['month_visited_count'], bins=20, color='lightgreen', edgecolor='black')
        axes[0, 1].set_xlabel('Monthly Visits')
        axes[0, 1].set_ylabel('Number of Tools')
        axes[0, 1].set_title('Distribution of Monthly Visits')

        # 3. Top 10 tools by growth rate (filtered) (Bar chart)
        filtered_df = df[df['month_visited_count'] >= 1000]
        top_by_growth = filtered_df.nlargest(10, 'growth_rate')
        axes[1, 0].barh(top_by_growth['name'], top_by_growth['growth_rate'], color='salmon')
        axes[1, 0].set_xlabel('Growth Rate')
        axes[1, 0].set_title('Top 10 Tools by Growth Rate (Min. 1000 monthly visits)')
        axes[1, 0].tick_params(axis='y', labelsize=8)

        # 4. Correlation heatmap for numerical features
        numerical_cols = ['month_visited_count', 'growth', 'growth_rate', 'tag_count']
        corr_matrix = df[numerical_cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=axes[1, 1])
        axes[1, 1].set_title('Correlation Matrix')

        # Adjust layout to prevent overlapping
        plt.tight_layout()
        plt.show()
        
        # Save the figure
        fig.savefig('ai_tools_analysis_visualizations.png')
        print("Visualizations saved to 'ai_tools_analysis_visualizations.png'")
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during visualization: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_from_json.csv"
    visualize_data(CSV_FILE)