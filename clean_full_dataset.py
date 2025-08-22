import pandas as pd
import re
from collections import Counter


def clean_full_dataset(csv_file_path: str, output_csv_path: str) -> None:
    """
    Cleans the full AI tools dataset.

    Args:
        csv_file_path: Path to the raw full dataset CSV file.
        output_csv_path: Path to save the cleaned dataset.
    """
    try:
        # 1. Load the data
        df = pd.read_csv(csv_file_path)
        
        print("--- Data Cleaning of Full Dataset ---")
        print(f"Original dataset shape: {df.shape}")
        
        # 2. Handle missing values
        # 'tags' has 16 missing values. We'll fill them with an empty string for now.
        df['tags'] = df['tags'].fillna('')
        print(f"Missing values in 'tags' after filling: {df['tags'].isnull().sum()}")

        # 3. Standardize 'tags' column
        def standardize_tags(tags_str):
            if not tags_str:
                return []
            # Split by comma, strip whitespace, convert to lowercase, and remove empty strings
            return [tag.strip().lower() for tag in tags_str.split(',') if tag.strip()]

        df['tag_list'] = df['tags'].apply(standardize_tags)
        # Create a combined string for potential TF-IDF or other analyses
        df['tags_combined'] = df['tag_list'].apply(lambda x: ' '.join(x))
        
        # 4. Parse 'created_at' datetime
        df['created_at'] = pd.to_datetime(df['created_at'])
        
        # 5. Text preprocessing for 'description'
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

        # 6. Add 'tag_count' and 'word_count' columns
        df['tag_count'] = df['tag_list'].apply(len)
        df['word_count'] = df['cleaned_description'].apply(lambda x: len(x.split()))

        # 7. Save the cleaned data
        # Select relevant columns to save
        columns_to_save = [
            'id', 'date', 'handle', 'name', 'month_visited_count', 'growth', 'growth_rate',
            'description', 'created_at', 'tool_id', 'tags', 'tag_list', 'tags_combined',
            'cleaned_description', 'tag_count', 'word_count'
        ]
        df_to_save = df[columns_to_save]
        df_to_save.to_csv(output_csv_path, index=False)
        
        print(f"Cleaned dataset saved to: {output_csv_path}")
        print(f"Cleaned dataset shape: {df_to_save.shape}")
        print(f"Sample of cleaned data (first row 'tag_list'): {df_to_save.iloc[0]['tag_list']}")
        
        # 8. Basic statistics after cleaning
        print(f"\n--- Basic Statistics After Cleaning ---")
        print(f"Total unique tags (before cleaning): {df['tags'].str.split(',').explode().nunique()}")
        
        # Flatten all tag lists to count unique cleaned tags
        all_cleaned_tags = [tag for sublist in df['tag_list'] for tag in sublist]
        print(f"Total unique cleaned tags: {len(set(all_cleaned_tags))}")
        print(f"Most common cleaned tags: {Counter(all_cleaned_tags).most_common(10)}")

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during data cleaning: {e}")


if __name__ == "__main__":
    INPUT_CSV = "all_ai_tools.csv"
    OUTPUT_CSV = "all_ai_tools_cleaned.csv"
    clean_full_dataset(INPUT_CSV, OUTPUT_CSV)