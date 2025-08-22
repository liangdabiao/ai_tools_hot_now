import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns


def extract_tfidf_keywords(csv_file_path: str, top_n: int = 10) -> None:
    """
    Extracts top TF-IDF keywords from the 'cleaned_description' column.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
        top_n: Number of top keywords to display per tool.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Ensure 'cleaned_description' exists (from previous step)
        if 'cleaned_description' not in df.columns:
            print("Error: 'cleaned_description' column not found. Please run text preprocessing first.")
            return

        # Fill NaN values in 'cleaned_description' with empty string
        df['cleaned_description'] = df['cleaned_description'].fillna('')
        
        # Initialize TF-IDF Vectorizer
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        # Fit and transform the descriptions
        tfidf_matrix = vectorizer.fit_transform(df['cleaned_description'])
        
        # Get feature names (words)
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"--- Top {top_n} TF-IDF Keywords for Each Tool ---")
        for idx, row in df.iterrows():
            tool_name = row['name']
            # Get TF-IDF scores for this tool
            tfidf_scores = tfidf_matrix[idx].toarray()[0]
            # Create a list of (word, score) tuples and sort by score
            word_scores = list(zip(feature_names, tfidf_scores))
            word_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Print top N keywords
            top_keywords = [word for word, score in word_scores[:top_n] if score > 0]
            print(f"{tool_name}: {', '.join(top_keywords)}")
            
        # Aggregate TF-IDF scores across all tools to find global top keywords
        aggregated_scores = tfidf_matrix.sum(axis=0).A1 # .A1 converts matrix to 1D array
        global_word_scores = list(zip(feature_names, aggregated_scores))
        global_word_scores.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n--- Global Top {top_n} TF-IDF Keywords ---")
        global_top_keywords = [word for word, score in global_word_scores[:top_n]]
        print(", ".join(global_top_keywords))
            
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during TF-IDF analysis: {e}")


def perform_lda_topic_modeling(csv_file_path: str, n_topics: int = 5, n_top_words: int = 10) -> None:
    """
    Performs LDA topic modeling on the 'cleaned_description' column.

    Args:
        csv_file_path: Path to the CSV file containing AI tools data.
        n_topics: Number of topics to discover.
        n_top_words: Number of top words to display per topic.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Ensure 'cleaned_description' exists (from previous step)
        if 'cleaned_description' not in df.columns:
            print("Error: 'cleaned_description' column not found. Please run text preprocessing first.")
            return

        # Fill NaN values in 'cleaned_description' with empty string
        df['cleaned_description'] = df['cleaned_description'].fillna('')
        
        # Initialize TF-IDF Vectorizer for LDA (LDA works better with counts, but TF-IDF can be used)
        # Using CountVectorizer might be more traditional, but we'll stick with TF-IDF for consistency
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(df['cleaned_description'])
        feature_names = vectorizer.get_feature_names_out()
        
        # Initialize and fit LDA model
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(tfidf_matrix)
        
        print(f"--- LDA Topic Modeling Results ({n_topics} topics) ---")
        for idx, topic in enumerate(lda.components_):
            # Get top words for this topic
            top_words_idx = topic.argsort()[::-1][:n_top_words]
            top_words = [feature_names[i] for i in top_words_idx]
            print(f"Topic {idx+1}: {', '.join(top_words)}")
            
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during LDA topic modeling: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv" # Updated to use the processed file
    
    extract_tfidf_keywords(CSV_FILE)
    print("\n" + "="*50 + "\n")
    perform_lda_topic_modeling(CSV_FILE)