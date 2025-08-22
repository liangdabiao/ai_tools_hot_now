import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


def visualize_keyword_insights(csv_file_path: str) -> None:
    """
    Creates visualizations for keyword/tag insights.

    Args:
        csv_file_path: Path to the processed CSV file.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # 1. Explode tags to get individual keywords per tool
        df['tag_list'] = df['tags'].str.split(',').apply(lambda x: [tag.strip().lower() for tag in x] if isinstance(x, list) or isinstance(x, str) else [])
        keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
        keywords_df = keywords_df[keywords_df['keyword'] != ''] # Remove empty strings

        # 2. Keyword Frequency Analysis for Word Cloud
        keyword_counts = keywords_df['keyword'].value_counts()
        
        # 3. Relationship Analysis: Keyword vs Metrics
        keyword_metrics = keywords_df.groupby('keyword').agg(
            count=('name', 'size'),
            avg_monthly_visits=('month_visited_count', 'mean'),
            avg_growth=('growth', 'mean'),
            avg_growth_rate=('growth_rate', 'mean')
        ).reset_index()
        
        # Filter for keywords that appear in at least 2 tools
        keyword_metrics_filtered = keyword_metrics[keyword_metrics['count'] >= 2]
        
        # --- Visualizations ---
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Word Cloud
        ax1 = plt.subplot2grid((3, 3), (0, 0), colspan=2)
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(keyword_counts)
        ax1.imshow(wordcloud, interpolation='bilinear')
        ax1.axis("off")
        ax1.set_title("Keyword Frequency Word Cloud", fontsize=16)

        # 2. Top Keywords by Average Monthly Visits
        ax2 = plt.subplot2grid((3, 3), (0, 2))
        top_visits = keyword_metrics_filtered.nlargest(10, 'avg_monthly_visits')
        bars2 = ax2.barh(top_visits['keyword'], top_visits['avg_monthly_visits'], color='skyblue')
        ax2.set_xlabel('Average Monthly Visits')
        ax2.set_title('Top 10 Keywords by Avg. Monthly Visits')
        ax2.tick_params(axis='y', labelsize=8)

        # 3. Top Keywords by Average Growth
        ax3 = plt.subplot2grid((3, 3), (1, 0))
        top_growth = keyword_metrics_filtered.nlargest(10, 'avg_growth')
        bars3 = ax3.barh(top_growth['keyword'], top_growth['avg_growth'], color='lightgreen')
        ax3.set_xlabel('Average Growth')
        ax3.set_title('Top 10 Keywords by Avg. Growth')
        ax3.tick_params(axis='y', labelsize=8)

        # 4. Top Keywords by Average Growth Rate
        ax4 = plt.subplot2grid((3, 3), (1, 1))
        # Filter for meaningful growth rate
        keyword_metrics_gr_filtered = keyword_metrics_filtered[keyword_metrics_filtered['avg_monthly_visits'] > 10000]
        top_growth_rate = keyword_metrics_gr_filtered.nlargest(10, 'avg_growth_rate')
        bars4 = ax4.barh(top_growth_rate['keyword'], top_growth_rate['avg_growth_rate'], color='salmon')
        ax4.set_xlabel('Average Growth Rate')
        ax4.set_title('Top 10 Keywords by Avg. Growth Rate (>10k visits)')
        ax4.tick_params(axis='y', labelsize=8)

        # 5. Scatter Plot: Avg. Monthly Visits vs Avg. Growth
        ax5 = plt.subplot2grid((3, 3), (1, 2))
        scatter = ax5.scatter(keyword_metrics_filtered['avg_monthly_visits'], keyword_metrics_filtered['avg_growth'], 
                              s=keyword_metrics_filtered['count']*20, alpha=0.6, edgecolors="w", linewidth=0.5)
        ax5.set_xlabel('Average Monthly Visits')
        ax5.set_ylabel('Average Growth')
        ax5.set_title('Keywords: Avg. Visits vs Avg. Growth (Size = Count)')
        # Add labels for a few top keywords for clarity
        for i in range(min(5, len(top_visits))):
            kw = top_visits.iloc[i]['keyword']
            x = top_visits.iloc[i]['avg_monthly_visits']
            y = top_visits.iloc[i]['avg_growth']
            ax5.annotate(kw, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)

        # 6. Correlation Heatmap
        ax6 = plt.subplot2grid((3, 3), (2, 0), colspan=2)
        corr_matrix = keyword_metrics_filtered[['avg_monthly_visits', 'avg_growth', 'avg_growth_rate']].corr(method='spearman')
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax6)
        ax6.set_title('Correlation Matrix of Average Keyword Metrics (Spearman)')

        # 7. Keyword Co-occurrence Example (Bar chart for 'ai' related keywords)
        ax7 = plt.subplot2grid((3, 3), (2, 2))
        tools_with_ai = df[df['tags'].str.lower().str.contains('ai', na=False)]
        ai_keywords = tools_with_ai['tag_list'].explode()
        ai_keyword_counts = ai_keywords.value_counts().drop('ai', errors='ignore').head(10)
        bars7 = ax7.barh(ai_keyword_counts.index, ai_keyword_counts.values, color='orchid')
        ax7.set_xlabel('Frequency')
        ax7.set_title("Top Co-occurring Keywords with 'ai'")
        ax7.tick_params(axis='y', labelsize=8)

        plt.tight_layout()
        plt.show()
        fig.savefig('keyword_insights_visualizations.png')
        print("Keyword insights visualizations saved to 'keyword_insights_visualizations.png'")
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during keyword visualization: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv"
    visualize_keyword_insights(CSV_FILE)