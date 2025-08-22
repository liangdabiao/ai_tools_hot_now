import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import ast


def visualize_growth_potential(csv_file_path: str) -> None:
    """
    Creates visualizations for the growth potential analysis of the AI tools dataset.

    Args:
        csv_file_path: Path to the clustered dataset CSV file.
    """
    try:
        # 1. Load the data
        df = pd.read_csv(csv_file_path)
        # Re-parse columns
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['tag_list'] = df['tag_list'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        
        print("--- Generating Growth Potential Visualizations ---")
        
        # --- 1. Scatter Plot: Tools - Monthly Visits vs. Growth Rate ---
        fig_tools = px.scatter(
            df, 
            x='month_visited_count', 
            y='growth_rate',
            size='growth', # Size by absolute growth
            hover_data=['name'],
            title='Tools: Monthly Visits vs. Growth Rate (Size = Absolute Growth)',
            labels={'month_visited_count': 'Monthly Visits', 'growth_rate': 'Growth Rate'},
            log_x=True # Use log scale for visits due to wide range
        )
        # Highlight top growth rate tools
        top_growth_rate_tools = df.nlargest(10, 'growth_rate')
        fig_tools.add_trace(
            go.Scatter(
                x=top_growth_rate_tools['month_visited_count'],
                y=top_growth_rate_tools['growth_rate'],
                mode='markers+text',
                text=top_growth_rate_tools['name'],
                textposition="top center",
                marker=dict(size=10, color='red', symbol='x'),
                name='Top Growth Rate Tools',
                showlegend=True
            )
        )
        fig_tools.update_layout(xaxis_tickformat=',')
        fig_tools.show()
        fig_tools.write_html("viz_growth_tools_scatter.html")
        print("Saved Tools scatter plot to 'viz_growth_tools_scatter.html'")

        # --- 2. High Growth Potential Tags/Keywords Analysis ---
        keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
        keywords_df = keywords_df[keywords_df['keyword'] != '']

        keyword_metrics = keywords_df.groupby('keyword').agg(
            count=('name', 'size'),
            avg_monthly_visits=('month_visited_count', 'mean'),
            avg_growth=('growth', 'mean'),
            avg_growth_rate=('growth_rate', 'mean')
        ).reset_index()

        # Filter for keywords that appear in a reasonable number of tools (e.g., >= 10)
        # and have a meaningful average scale (e.g., avg visits > 5000)
        keyword_metrics_filtered = keyword_metrics[
            (keyword_metrics['count'] >= 10) & 
            (keyword_metrics['avg_monthly_visits'] > 5000)
        ]
        
        # --- 2a. Scatter Plot: Tags - Avg. Monthly Visits vs. Avg. Growth Rate ---
        fig_tags = px.scatter(
            keyword_metrics_filtered,
            x='avg_monthly_visits',
            y='avg_growth_rate',
            size='count', # Size by number of tools
            hover_data=['keyword'],
            title='Tags: Avg. Monthly Visits vs. Avg. Growth Rate (Size = Tool Count)',
            labels={'avg_monthly_visits': 'Avg. Monthly Visits', 'avg_growth_rate': 'Avg. Growth Rate'},
            log_x=True
        )
        # Highlight top growth rate tags
        top_growth_rate_tags = keyword_metrics_filtered.nlargest(10, 'avg_growth_rate')
        fig_tags.add_trace(
            go.Scatter(
                x=top_growth_rate_tags['avg_monthly_visits'],
                y=top_growth_rate_tags['avg_growth_rate'],
                mode='markers+text',
                text=top_growth_rate_tags['keyword'],
                textposition="top center",
                marker=dict(size=10, color='red', symbol='x'),
                name='Top Growth Rate Tags',
                showlegend=True
            )
        )
        fig_tags.update_layout(xaxis_tickformat=',')
        fig_tags.show()
        fig_tags.write_html("viz_growth_tags_scatter.html")
        print("Saved Tags scatter plot to 'viz_growth_tags_scatter.html'")

        # --- 2b. Bar Chart: Top Tags by Avg. Growth Rate ---
        top_tags_bar = keyword_metrics_filtered.nlargest(15, 'avg_growth_rate')
        fig_tags_bar = px.bar(
            top_tags_bar,
            x='avg_growth_rate',
            y='keyword',
            orientation='h',
            title='Top 15 Tags by Avg. Growth Rate (10+ tools, >5k avg visits)',
            labels={'avg_growth_rate': 'Avg. Growth Rate', 'keyword': 'Tag'}
        )
        fig_tags_bar.show()
        fig_tags_bar.write_html("viz_growth_tags_bar.html")
        print("Saved Tags bar chart to 'viz_growth_tags_bar.html'")

        # --- 3. High Growth Potential Clusters Analysis ---
        if 'cluster_tags' in df.columns and 'cluster_desc' in df.columns:
            
            # --- 3a. Tag-Based Clusters Metrics ---
            cluster_metrics_tags = df.groupby('cluster_tags').agg(
                tool_count=('name', 'size'),
                avg_monthly_visits=('month_visited_count', 'mean'),
                avg_growth=('growth', 'mean'),
                avg_growth_rate=('growth_rate', 'mean')
            ).reset_index()
            # Filter for clusters with > 50 tools
            cluster_metrics_tags_filtered = cluster_metrics_tags[cluster_metrics_tags['tool_count'] > 50]

            # Scatter Plot: Tag Clusters
            fig_clusters_tags = px.scatter(
                cluster_metrics_tags_filtered,
                x='avg_monthly_visits',
                y='avg_growth_rate',
                size='tool_count',
                hover_data=['cluster_tags'],
                title='Tag-Based Clusters: Avg. Monthly Visits vs. Avg. Growth Rate (Size = Tool Count)',
                labels={'avg_monthly_visits': 'Avg. Monthly Visits', 'avg_growth_rate': 'Avg. Growth Rate'},
                log_x=True
            )
            fig_clusters_tags.update_layout(xaxis_tickformat=',')
            fig_clusters_tags.show()
            fig_clusters_tags.write_html("viz_growth_clusters_tags_scatter.html")
            print("Saved Tag-Based Clusters scatter plot to 'viz_growth_clusters_tags_scatter.html'")

            # --- 3b. Description-Based Clusters Metrics ---
            cluster_metrics_desc = df.groupby('cluster_desc').agg(
                tool_count=('name', 'size'),
                avg_monthly_visits=('month_visited_count', 'mean'),
                avg_growth=('growth', 'mean'),
                avg_growth_rate=('growth_rate', 'mean')
            ).reset_index()
            # Filter for clusters with > 50 tools
            cluster_metrics_desc_filtered = cluster_metrics_desc[cluster_metrics_desc['tool_count'] > 50]

            # Scatter Plot: Description Clusters
            fig_clusters_desc = px.scatter(
                cluster_metrics_desc_filtered,
                x='avg_monthly_visits',
                y='avg_growth_rate',
                size='tool_count',
                hover_data=['cluster_desc'],
                title='Description-Based Clusters: Avg. Monthly Visits vs. Avg. Growth Rate (Size = Tool Count)',
                labels={'avg_monthly_visits': 'Avg. Monthly Visits', 'avg_growth_rate': 'Avg. Growth Rate'},
                log_x=True
            )
            fig_clusters_desc.update_layout(xaxis_tickformat=',')
            fig_clusters_desc.show()
            fig_clusters_desc.write_html("viz_growth_clusters_desc_scatter.html")
            print("Saved Description-Based Clusters scatter plot to 'viz_growth_clusters_desc_scatter.html'")

        print("\n--- Visualization Summary ---")
        print("1. viz_growth_tools_scatter.html: Individual tools' growth potential.")
        print("2. viz_growth_tags_scatter.html: Tags' average growth potential.")
        print("3. viz_growth_tags_bar.html: Top high-growth tags.")
        print("4. viz_growth_clusters_tags_scatter.html: Tag-based clusters' average growth potential.")
        print("5. viz_growth_clusters_desc_scatter.html: Description-based clusters' average growth potential.")


    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during growth potential visualization: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    CSV_FILE = "all_ai_tools_clustered.csv"
    visualize_growth_potential(CSV_FILE)