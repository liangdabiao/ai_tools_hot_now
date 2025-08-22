import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import ast


def analyze_growth_potential(csv_file_path: str) -> None:
    """
    Analyzes the full AI tools dataset to identify tools, tags, and clusters with high growth potential.

    Args:
        csv_file_path: Path to the clustered dataset CSV file.
    """
    try:
        # 1. Load the data
        df = pd.read_csv(csv_file_path)
        # Re-parse columns
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['tag_list'] = df['tag_list'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        
        print("--- Growth Potential Analysis ---")
        print(f"Dataset file: {csv_file_path}")
        print(f"Dataset shape: {df.shape}")

        # --- 1. High Growth Potential Tools ---
        print("\n--- 1. High Growth Potential Tools ---")
        # Filter for tools with meaningful scale to avoid noise from tiny tools
        # Let's use a threshold, e.g., > 1000 monthly visits
        filtered_tools_df = df[df['month_visited_count'] > 1000].copy()
        print(f"Analyzing {len(filtered_tools_df)} tools with > 1000 monthly visits.")
        
        # Top tools by Growth Rate
        top_growth_rate_tools = filtered_tools_df.nlargest(15, 'growth_rate')[['name', 'month_visited_count', 'growth', 'growth_rate']]
        print("\nTop 15 Tools by Growth Rate (Min. 1000 visits):")
        print(top_growth_rate_tools.to_string(index=False))
        
        # Top tools by Growth (absolute)
        top_growth_tools = filtered_tools_df.nlargest(15, 'growth')[['name', 'month_visited_count', 'growth', 'growth_rate']]
        print("\nTop 15 Tools by Absolute Growth (Min. 1000 visits):")
        print(top_growth_tools.to_string(index=False))

        # --- 2. High Growth Potential Tags/Keywords ---
        print("\n--- 2. High Growth Potential Tags/Keywords ---")
        
        # Explode tags
        keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
        keywords_df = keywords_df[keywords_df['keyword'] != '']

        # Aggregate metrics for each keyword
        keyword_metrics = keywords_df.groupby('keyword').agg(
            count=('name', 'size'),
            avg_monthly_visits=('month_visited_count', 'mean'),
            median_monthly_visits=('month_visited_count', 'median'),
            avg_growth=('growth', 'mean'),
            median_growth=('growth', 'median'),
            avg_growth_rate=('growth_rate', 'mean'),
            median_growth_rate=('growth_rate', 'median')
        ).reset_index()

        # Filter for keywords that appear in a reasonable number of tools (e.g., >= 10)
        min_tool_count = 10
        keyword_metrics_filtered = keyword_metrics[keyword_metrics['count'] >= min_tool_count]
        print(f"Analyzing {len(keyword_metrics_filtered)} tags that appear in >= {min_tool_count} tools.")
        
        # Further filter for tags where the associated tools have a meaningful average scale
        # E.g., avg monthly visits > 5000
        scale_threshold = 5000
        keyword_metrics_filtered = keyword_metrics_filtered[keyword_metrics_filtered['avg_monthly_visits'] > scale_threshold]
        print(f"Further filtered to {len(keyword_metrics_filtered)} tags with avg visits > {scale_threshold}.")

        # Rank by different growth metrics
        top_growth_rate_keywords = keyword_metrics_filtered.nlargest(15, 'avg_growth_rate')
        print(f"\nTop 15 Tags by Average Growth Rate (>= {min_tool_count} tools, avg visits > {scale_threshold}):")
        print(top_growth_rate_keywords[['keyword', 'count', 'avg_monthly_visits', 'avg_growth_rate']].to_string(index=False))

        top_growth_keywords = keyword_metrics_filtered.nlargest(15, 'avg_growth')
        print(f"\nTop 15 Tags by Average Growth (>= {min_tool_count} tools, avg visits > {scale_threshold}):")
        print(top_growth_keywords[['keyword', 'count', 'avg_monthly_visits', 'avg_growth']].to_string(index=False))

        # --- 3. High Growth Potential Clusters ---
        print("\n--- 3. High Growth Potential Clusters ---")
        # Check if cluster columns exist
        if 'cluster_tags' in df.columns and 'cluster_desc' in df.columns:
            
            # --- Tag-Based Clusters ---
            cluster_metrics_tags = df.groupby('cluster_tags').agg(
                tool_count=('name', 'size'),
                avg_monthly_visits=('month_visited_count', 'mean'),
                median_monthly_visits=('month_visited_count', 'median'),
                avg_growth=('growth', 'mean'),
                median_growth=('growth', 'median'),
                avg_growth_rate=('growth_rate', 'mean'),
                median_growth_rate=('growth_rate', 'median')
            ).reset_index()

            # Filter clusters with a minimum number of tools for reliability (e.g., > 50)
            min_cluster_size = 50
            cluster_metrics_tags_filtered = cluster_metrics_tags[cluster_metrics_tags['tool_count'] > min_cluster_size]
            print(f"Analyzing {len(cluster_metrics_tags_filtered)} tag-based clusters with > {min_cluster_size} tools.")

            top_growth_rate_clusters_tags = cluster_metrics_tags_filtered.nlargest(5, 'avg_growth_rate')
            print(f"\nTop 5 Tag-Based Clusters by Avg. Growth Rate (Size > {min_cluster_size}):")
            print(top_growth_rate_clusters_tags.to_string(index=False))

            top_growth_clusters_tags = cluster_metrics_tags_filtered.nlargest(5, 'avg_growth')
            print(f"\nTop 5 Tag-Based Clusters by Avg. Growth (Size > {min_cluster_size}):")
            print(top_growth_clusters_tags.to_string(index=False))

            # --- Description-Based Clusters ---
            cluster_metrics_desc = df.groupby('cluster_desc').agg(
                tool_count=('name', 'size'),
                avg_monthly_visits=('month_visited_count', 'mean'),
                median_monthly_visits=('month_visited_count', 'median'),
                avg_growth=('growth', 'mean'),
                median_growth=('growth', 'median'),
                avg_growth_rate=('growth_rate', 'mean'),
                median_growth_rate=('growth_rate', 'median')
            ).reset_index()

            cluster_metrics_desc_filtered = cluster_metrics_desc[cluster_metrics_desc['tool_count'] > min_cluster_size]
            print(f"\nAnalyzing {len(cluster_metrics_desc_filtered)} description-based clusters with > {min_cluster_size} tools.")

            top_growth_rate_clusters_desc = cluster_metrics_desc_filtered.nlargest(5, 'avg_growth_rate')
            print(f"\nTop 5 Description-Based Clusters by Avg. Growth Rate (Size > {min_cluster_size}):")
            print(top_growth_rate_clusters_desc.to_string(index=False))

            top_growth_clusters_desc = cluster_metrics_desc_filtered.nlargest(5, 'avg_growth')
            print(f"\nTop 5 Description-Based Clusters by Avg. Growth (Size > {min_cluster_size}):")
            print(top_growth_clusters_desc.to_string(index=False))
        else:
            print("Cluster data not found. Skipping cluster analysis.")

        # --- 4. Visualization Plan ---
        print("\n--- Visualization Plan for Growth Potential ---")
        print("1. Scatter Plot: Avg. Monthly Visits vs. Avg. Growth Rate for Tags/Keywords (bubble size = count).")
        print("2. Scatter Plot: Avg. Monthly Visits vs. Avg. Growth Rate for Clusters (bubble size = tool count).")
        print("3. Scatter Plot: Monthly Visits vs. Growth Rate for individual Tools (highlight top ones).")
        print("4. Bar Charts: Top N High-Growth Tags/Clusters by different metrics.")
        print("5. Heatmap: Correlation between cluster/tag average metrics (e.g., avg visits vs avg growth rate).")


    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during growth potential analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    CSV_FILE = "all_ai_tools_clustered.csv"
    analyze_growth_potential(CSV_FILE)