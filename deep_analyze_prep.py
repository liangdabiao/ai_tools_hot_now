import pandas as pd
import re
from collections import Counter


def clean_and_analyze_tags(csv_file_path: str) -> None:
    """
    Cleans tags and performs preliminary analysis on them.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # 1. Clean tags: strip whitespace, convert to lowercase
        all_tags_cleaned = []
        tag_lists_per_tool = []
        for tags_str in df['tags'].dropna():
            # Split by comma and strip whitespace, then convert to lowercase
            tags_list = [tag.strip().lower() for tag in tags_str.split(',')]
            tag_lists_per_tool.append(tags_list)
            all_tags_cleaned.extend(tags_list)
            
        # Count cleaned tags
        tag_counts_cleaned = Counter(all_tags_cleaned)
        
        print("--- 标签清洗与分析 ---")
        print(f"清洗前唯一标签数: {df['tags'].str.split(', ').explode().nunique()}")
        print(f"清洗后唯一标签数: {len(tag_counts_cleaned)}")
        print("\n--- 清洗后Top 20标签 ---")
        for tag, count in tag_counts_cleaned.most_common(20):
            print(f"{tag}: {count}")
            
        # 2. Analyze number of tags per tool
        df['tag_count'] = df['tags'].apply(lambda x: len(x.split(',')) if pd.notna(x) else 0)
        print("\n--- 每个工具的标签数量分布 ---")
        print(df['tag_count'].describe())
        
        # 3. Correlation between tag count and metrics (simple)
        print("\n--- 标签数量与月访问量的相关性 (Spearman) ---")
        corr_visits = df[['tag_count', 'month_visited_count']].corr(method='spearman')
        print(corr_visits)
        
        print("\n--- 标签数量与增长率的相关性 (Spearman) ---")
        # Filter for tools with meaningful growth rate calculation
        filtered_df = df[df['month_visited_count'] > 1000]
        corr_growth = filtered_df[['tag_count', 'growth_rate']].corr(method='spearman')
        print(corr_growth)
        
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during tag analysis: {e}")


def basic_text_preprocessing(csv_file_path: str) -> None:
    """
    Performs basic text preprocessing on the 'description' column.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Function to clean text
        def clean_text(text):
            if pd.isna(text):
                return ""
            # Convert to lowercase
            text = text.lower()
            # Remove punctuation and special characters, keep letters and spaces
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            # Remove extra whitespace
            text = ' '.join(text.split())
            return text
        
        df['cleaned_description'] = df['description'].apply(clean_text)
        
        print("\n--- 文本预处理示例 ---")
        print("原始描述:")
        print(df.iloc[0]['description'])
        print("\n清洗后描述:")
        print(df.iloc[0]['cleaned_description'])
        
        # Simple word count
        df['word_count'] = df['cleaned_description'].apply(lambda x: len(x.split()))
        print("\n--- 描述文本词数统计 ---")
        print(df['word_count'].describe())
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during text preprocessing: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_from_json.csv"
    
    clean_and_analyze_tags(CSV_FILE)
    basic_text_preprocessing(CSV_FILE)