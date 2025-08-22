import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr


def analyze_keywords_insights(csv_file_path: str) -> None:
    """
    Analyzes the relationship between individual keywords/tags and tool metrics.

    Args:
        csv_file_path: Path to the processed CSV file.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # 1. Explode tags to get individual keywords per tool
        # Split tags and explode them for analysis
        df['tag_list'] = df['tags'].str.split(',').apply(lambda x: [tag.strip().lower() for tag in x] if isinstance(x, list) or isinstance(x, str) else [])
        keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
        keywords_df = keywords_df[keywords_df['keyword'] != ''] # Remove empty strings
        
        print("--- 关键词洞察分析 ---")
        print(f"数据集中总共有 {len(keywords_df)} 个关键词实例 (工具-关键词对)。")
        print(f"其中 unique 关键词数量为 {keywords_df['keyword'].nunique()}。")
        
        # 2. Keyword Frequency Analysis
        keyword_counts = keywords_df['keyword'].value_counts()
        print(f"\n--- Top 20 最常见关键词 ---")
        print(keyword_counts.head(20).to_string())
        
        # 3. Relationship Analysis: Keyword vs Metrics
        # For each keyword, calculate average metrics for tools that have it
        keyword_metrics = keywords_df.groupby('keyword').agg(
            count=('name', 'size'),
            avg_monthly_visits=('month_visited_count', 'mean'),
            avg_growth=('growth', 'mean'),
            avg_growth_rate=('growth_rate', 'mean')
        ).reset_index()
        
        # Filter for keywords that appear in at least 2 tools to make stats more meaningful
        keyword_metrics_filtered = keyword_metrics[keyword_metrics['count'] >= 2]
        print(f"\n--- 分析了 {len(keyword_metrics_filtered)} 个出现至少 2 次的关键词的指标关系 ---")

        # a. Keywords associated with high monthly visits
        top_visits_keywords = keyword_metrics_filtered.nlargest(10, 'avg_monthly_visits')
        print(f"\n--- Top 10 关键词 (按平均月访问量) ---")
        print(top_visits_keywords[['keyword', 'count', 'avg_monthly_visits']].to_string(index=False))

        # b. Keywords associated with high growth
        top_growth_keywords = keyword_metrics_filtered.nlargest(10, 'avg_growth')
        print(f"\n--- Top 10 关键词 (按平均增长量) ---")
        print(top_growth_keywords[['keyword', 'count', 'avg_growth']].to_string(index=False))

        # c. Keywords associated with high growth rate
        # Filter again for meaningful growth rate calculation
        keyword_metrics_gr_filtered = keyword_metrics_filtered[keyword_metrics_filtered['avg_monthly_visits'] > 10000]
        top_growth_rate_keywords = keyword_metrics_gr_filtered.nlargest(10, 'avg_growth_rate')
        print(f"\n--- Top 10 关键词 (按平均增长率, 且工具平均访问量>10000) ---")
        print(top_growth_rate_keywords[['keyword', 'count', 'avg_growth_rate', 'avg_monthly_visits']].to_string(index=False))
        
        # 4. Correlation Analysis
        print(f"\n--- 关键词指标相关性分析 ---")
        # We'll use the filtered keyword metrics dataframe
        corr_matrix = keyword_metrics_filtered[['avg_monthly_visits', 'avg_growth', 'avg_growth_rate']].corr(method='spearman')
        print("Spearman correlation matrix between average keyword metrics:")
        print(corr_matrix.to_string())
        
        # 5. Keyword Co-occurrence Analysis (Simple)
        print(f"\n--- 关键词共现分析 (示例) ---")
        # Let's find keywords that often appear with 'ai'
        tools_with_ai = df[df['tags'].str.lower().str.contains('ai', na=False)]
        ai_keywords = tools_with_ai['tag_list'].explode()
        ai_keyword_counts = ai_keywords.value_counts()
        print("与 'ai' 标签一起出现的其他高频关键词 (Top 10):")
        # Exclude 'ai' itself and show top 10
        print(ai_keyword_counts.drop('ai', errors='ignore').head(10).to_string())
        
        # 6. Visualization Plan (descriptive)
        print(f"\n--- 可视化计划 ---")
        print("1. 词云图: 展示关键词频率。")
        print("2. 条形图: Top N 关键词及其平均月访问量、平均增长量、平均增长率。")
        print("3. 散点图: 关键词的平均月访问量 vs 平均增长量，点大小表示关键词出现次数。")
        print("4. 热力图: 展示关键词之间的共现关系。")
        print("5. 分组柱状图: 对比不同关键词簇的平均指标。")


    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during keyword insight analysis: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv"
    analyze_keywords_insights(CSV_FILE)