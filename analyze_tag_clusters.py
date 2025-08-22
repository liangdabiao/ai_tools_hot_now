import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


def analyze_tag_clusters(csv_file_path: str) -> None:
    """
    Performs in-depth analysis of tag-based clusters.

    Args:
        csv_file_path: Path to the processed CSV file with 'cluster' column.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        if 'cluster' not in df.columns:
            print("Error: 'cluster' column not found. Please run clustering first.")
            return

        print("--- In-Depth Analysis of Tag-Based Clusters ---")
        
        # 1. Cluster Sizes
        cluster_counts = df['cluster'].value_counts().sort_index()
        print("\n1. Cluster Sizes:")
        for cluster_id, count in cluster_counts.items():
            print(f"  Cluster {cluster_id}: {count} tools")

        # 2. Metrics Distribution within each cluster
        print("\n2. Metrics Distribution per Cluster:")
        cluster_metrics = df.groupby('cluster')[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].agg(['mean', 'median', 'std'])
        print(cluster_metrics.to_string())
        
        # 3. Top tools by metrics within each cluster
        print("\n3. Top Tools by Metrics within each Cluster:")
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_df = df[df['cluster'] == cluster_id]
            print(f"\n  --- Cluster {cluster_id} ---")
            
            # Top by visits
            top_visits = cluster_df.nlargest(3, 'month_visited_count')[['name', 'month_visited_count']]
            print("  Top 3 by Monthly Visits:")
            print(top_visits.to_string(index=False))
            
            # Top by growth
            top_growth = cluster_df.nlargest(3, 'growth')[['name', 'growth']]
            print("  Top 3 by Growth:")
            print(top_growth.to_string(index=False))
            
            # Top by growth rate (filtered)
            filtered_growth_rate = cluster_df[cluster_df['month_visited_count'] > 1000]
            if not filtered_growth_rate.empty:
                top_growth_rate = filtered_growth_rate.nlargest(3, 'growth_rate')[['name', 'growth_rate']]
                print("  Top 3 by Growth Rate (filtered):")
                print(top_growth_rate.to_string(index=False))
            else:
                print("  Top 3 by Growth Rate: No tools with >1000 visits")

        # 4. Visualization Plan (descriptive)
        print("\n--- Visualization Plan for Tag-Based Clusters ---")
        print("1. Box plots for Monthly Visits, Growth, and Growth Rate by Cluster.")
        print("2. Bar charts for Average Metrics (Visits, Growth, Growth Rate) by Cluster.")
        print("3. Scatter plot of Avg. Monthly Visits vs Avg. Growth Rate, colored by Cluster, with size representing Avg. Tag Count.")
        print("4. Histograms of Metric Distributions within each Cluster (faceted).")

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during tag cluster analysis: {e}")


def visualize_tag_clusters(csv_file_path: str) -> None:
    """
    Creates visualizations for tag-based cluster analysis.

    Args:
        csv_file_path: Path to the processed CSV file with 'cluster' column.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        if 'cluster' not in df.columns:
            print("Error: 'cluster' column not found. Please run clustering first.")
            return
            
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Box plots for key metrics
        metrics = ['month_visited_count', 'growth', 'growth_rate']
        for i, metric in enumerate(metrics):
            ax = plt.subplot2grid((3, 3), (0, i))
            df.boxplot(column=metric, by='cluster', ax=ax)
            ax.set_title(f'Box Plot of {metric} by Cluster')
            ax.set_xlabel('Cluster')
            ax.set_ylabel(metric)
            plt.setp(ax.get_xticklabels(), rotation=45)
        
        # 2. Bar chart for average metrics
        ax2 = plt.subplot2grid((3, 3), (1, 0), colspan=3)
        cluster_avg_metrics = df.groupby('cluster')[metrics].mean().reset_index()
        cluster_avg_metrics = pd.melt(cluster_avg_metrics, id_vars=['cluster'], value_vars=metrics, var_name='Metric', value_name='Average')
        sns.barplot(data=cluster_avg_metrics, x='cluster', y='Average', hue='Metric', ax=ax2)
        ax2.set_title('Average Metrics by Cluster')
        ax2.set_xlabel('Cluster')
        ax2.set_ylabel('Average Value')
        plt.setp(ax2.get_xticklabels(), rotation=0)
        
        # 3. Scatter plot: Avg. Visits vs Avg. Growth Rate
        ax3 = plt.subplot2grid((3, 3), (2, 0), colspan=2)
        cluster_agg = df.groupby('cluster').agg(
            avg_visits=('month_visited_count', 'mean'),
            avg_growth_rate=('growth_rate', 'mean'),
            avg_tag_count=('tag_count', 'mean'),
            tool_count=('name', 'count')
        ).reset_index()
        
        scatter = ax3.scatter(cluster_agg['avg_visits'], cluster_agg['avg_growth_rate'], 
                              s=cluster_agg['avg_tag_count']*50, alpha=0.7, c=cluster_agg['cluster'], cmap='viridis', edgecolors="w", linewidth=0.5)
        ax3.set_xlabel('Average Monthly Visits')
        ax3.set_ylabel('Average Growth Rate')
        ax3.set_title('Clusters: Avg. Visits vs Avg. Growth Rate (Size = Avg. Tag Count)')
        
        # Add labels for clusters
        for i in range(len(cluster_agg)):
            ax3.annotate(f"C{cluster_agg.iloc[i]['cluster']}", 
                         (cluster_agg.iloc[i]['avg_visits'], cluster_agg.iloc[i]['avg_growth_rate']),
                         xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('Cluster')
        
        # 4. Histogram of visits for each cluster (example for one metric)
        ax4 = plt.subplot2grid((3, 3), (2, 2))
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == cluster_id]['month_visited_count']
            ax4.hist(cluster_data, alpha=0.5, label=f'Cluster {cluster_id}', bins=10)
        ax4.set_xlabel('Monthly Visits')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Monthly Visits by Cluster')
        ax4.legend()
        
        plt.tight_layout()
        plt.show()
        fig.savefig('tag_cluster_analysis_visualizations.png')
        print("Tag cluster analysis visualizations saved to 'tag_cluster_analysis_visualizations.png'")

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during tag cluster visualization: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv"
    
    analyze_tag_clusters(CSV_FILE)
    visualize_tag_clusters(CSV_FILE)