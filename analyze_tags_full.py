import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import ast # Import ast for literal_eval


def analyze_tags_full_dataset(csv_file_path: str) -> None:
    """
    Performs in-depth tag analysis on the cleaned full AI tools dataset.

    Args:
        csv_file_path: Path to the cleaned dataset CSV file.
    """
    try:
        # 1. Load the cleaned data
        df = pd.read_csv(csv_file_path)
        # Re-parse 'created_at' and 'tag_list' columns
        df['created_at'] = pd.to_datetime(df['created_at'])
        # Use ast.literal_eval to convert string representation of list back to list
        df['tag_list'] = df['tag_list'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        
        print("--- In-Depth Tag Analysis of Full Dataset ---")
        print(f"Dataset file: {csv_file_path}")
        print(f"Dataset shape: {df.shape}")

        # 2. Flatten tag lists and count
        all_tags = [tag for sublist in df['tag_list'] for tag in sublist]
        tag_counts = Counter(all_tags)
        
        print(f"\nTotal tag instances: {len(all_tags)}")
        print(f"Total unique tags: {len(tag_counts)}")
        print("Top 30 Most Common Tags:")
        for tag, count in tag_counts.most_common(30):
            print(f"  {tag}: {count}")

        # 3. Relationship between tags and metrics
        print("\n--- Tag vs. Metrics Analysis ---")
        
        # Create a dataframe for exploded tags
        tags_exploded_df = df.explode('tag_list').rename(columns={'tag_list': 'tag'})
        tags_exploded_df = tags_exploded_df[tags_exploded_df['tag'] != ''] # Remove any empty strings

        # Group by tag and calculate average metrics
        tag_metrics = tags_exploded_df.groupby('tag').agg(
            count=('name', 'size'),
            avg_monthly_visits=('month_visited_count', 'mean'),
            avg_growth=('growth', 'mean'),
            avg_growth_rate=('growth_rate', 'mean'),
            avg_tag_count=('tag_count', 'mean') # Average number of tags for tools with this tag
        ).reset_index()
        
        # Filter for tags that appear in at least 10 tools for more reliable stats
        tag_metrics_filtered = tag_metrics[tag_metrics['count'] >= 10]
        print(f"Analyzing {len(tag_metrics_filtered)} tags that appear in 10+ tools.")
        
        # Top tags by average metrics
        top_visits_tags = tag_metrics_filtered.nlargest(15, 'avg_monthly_visits')
        print("\nTop 15 Tags by Average Monthly Visits (10+ tool occurrences):")
        print(top_visits_tags[['tag', 'count', 'avg_monthly_visits']].to_string(index=False))

        top_growth_tags = tag_metrics_filtered.nlargest(15, 'avg_growth')
        print("\nTop 15 Tags by Average Growth (10+ tool occurrences):")
        print(top_growth_tags[['tag', 'count', 'avg_growth']].to_string(index=False))

        # Filter for growth rate analysis (e.g., tools with > 1000 visits)
        tag_metrics_gr_filtered = tag_metrics_filtered[tag_metrics_filtered['avg_monthly_visits'] > 1000]
        top_growth_rate_tags = tag_metrics_gr_filtered.nlargest(15, 'avg_growth_rate')
        print("\nTop 15 Tags by Average Growth Rate (10+ tool occurrences, avg visits > 1000):")
        print(top_growth_rate_tags[['tag', 'count', 'avg_growth_rate', 'avg_monthly_visits']].to_string(index=False))

        # 4. Correlation between tag-based metrics
        print("\n--- Correlation of Tag-Based Average Metrics ---")
        corr_matrix = tag_metrics_filtered[['avg_monthly_visits', 'avg_growth', 'avg_growth_rate']].corr(method='spearman')
        print("Spearman correlation matrix:")
        print(corr_matrix.to_string())

        # 5. Tag Co-occurrence Analysis (Simple Example)
        print("\n--- Tag Co-occurrence Example ---")
        # Find tools with a very common tag, e.g., 'ai'
        tools_with_ai = df[df['tags_combined'].str.contains('ai', case=False, na=False)]
        ai_co_tags = [tag for sublist in tools_with_ai['tag_list'] for tag in sublist if tag != 'ai']
        ai_co_tag_counts = Counter(ai_co_tags)
        print("Top 15 tags co-occurring with 'ai':")
        for tag, count in ai_co_tag_counts.most_common(15):
            print(f"  {tag}: {count}")

        # 6. Visualization
        print("\n--- Generating Tag Visualizations ---")
        
        # Word Cloud (using tag counts)
        # We need to convert the Counter to a dict for WordCloud
        tag_counts_dict = dict(tag_counts)
        # Remove very short or potentially non-informative tags for wordcloud
        tag_counts_dict = {k: v for k, v in tag_counts_dict.items() if len(k) > 2}
        
        # Check if tag_counts_dict is not empty before creating wordcloud
        if not tag_counts_dict:
            print("Warning: No tags available for word cloud after filtering.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle('Tag Analysis Visualizations (Full Dataset)', fontsize=16)

        # Word Cloud
        ax1 = axes[0, 0]
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(tag_counts_dict)
        ax1.imshow(wordcloud, interpolation='bilinear')
        ax1.axis("off")
        ax1.set_title("Keyword Frequency Word Cloud")

        # Top Tags by Count
        ax2 = axes[0, 1]
        top_tags_count = tag_counts.most_common(15)
        tags, counts = zip(*top_tags_count)
        bars2 = ax2.barh(tags, counts, color='skyblue')
        ax2.set_xlabel('Frequency')
        ax2.set_title('Top 15 Tags by Frequency')
        ax2.tick_params(axis='y', labelsize=8)

        # Top Tags by Average Monthly Visits
        ax3 = axes[1, 0]
        bars3 = ax3.barh(top_visits_tags['tag'], top_visits_tags['avg_monthly_visits'], color='lightgreen')
        ax3.set_xlabel('Average Monthly Visits')
        ax3.set_title('Top 15 Tags by Avg. Monthly Visits (10+ tools)')
        ax3.tick_params(axis='y', labelsize=8)

        # Correlation Heatmap
        ax4 = axes[1, 1]
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax4)
        ax4.set_title('Correlation of Tag-Based Average Metrics (Spearman)')

        plt.tight_layout()
        plt.show()
        fig.savefig('tag_analysis_full.png')
        print("Tag analysis visualizations saved to 'tag_analysis_full.png'")

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during tag analysis: {e}")


if __name__ == "__main__":
    CSV_FILE = "all_ai_tools_cleaned.csv"
    analyze_tags_full_dataset(CSV_FILE)