import pandas as pd
import re
from collections import Counter


def clean_and_analyze_tags_and_text(csv_file_path: str, output_csv_path: str) -> None:
    """
    Cleans tags and text, performs preliminary analysis, and saves the processed data.

    Args:
        csv_file_path: Path to the input CSV file.
        output_csv_path: Path to save the processed CSV file with new columns.
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # 1. Clean tags: strip whitespace, convert to lowercase
        all_tags_cleaned = []
        for tags_str in df['tags'].dropna():
            # Split by comma and strip whitespace, then convert to lowercase
            tags_list = [tag.strip().lower() for tag in tags_str.split(',')]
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
        
        # 3. Text preprocessing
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
        
        # Save the updated DataFrame
        df.to_csv(output_csv_path, index=False)
        print(f"\nProcessed data saved to {output_csv_path}")
        
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")


if __name__ == "__main__":
    INPUT_CSV = "ai_tools_from_json.csv"
    OUTPUT_CSV = "ai_tools_processed.csv"
    
    clean_and_analyze_tags_and_text(INPUT_CSV, OUTPUT_CSV)