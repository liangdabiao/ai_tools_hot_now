import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns


def cluster_tools_by_tags(csv_file_path: str, n_clusters: int = 5) -> None:
    """
    Clusters AI tools based on their tags using K-Means on TF-IDF vectors.

    Args:
        csv_file_path: Path to the processed CSV file.
        n_clusters: Number of clusters to form.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Combine all tags for each tool into a single string
        df['tags_combined'] = df['tags'].fillna('').apply(lambda x: ' '.join([tag.strip().lower() for tag in x.split(',')]))
        
        # Initialize TF-IDF Vectorizer for tags
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(df['tags_combined'])
        
        # Perform K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(tfidf_matrix)
        
        # Add cluster labels to the dataframe
        df['cluster'] = cluster_labels
        
        print(f"--- K-Means Clustering Results (Tags, {n_clusters} clusters) ---")
        for i in range(n_clusters):
            cluster_tools = df[df['cluster'] == i]['name'].tolist()
            print(f"Cluster {i+1}: {', '.join(cluster_tools)}")
            
        # Analyze top terms per cluster
        print("\n--- Top Terms per Cluster ---")
        feature_names = vectorizer.get_feature_names_out()
        order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
        for i in range(n_clusters):
            top_terms = [feature_names[ind] for ind in order_centroids[i, :10]]
            print(f"Cluster {i+1} top terms: {', '.join(top_terms)}")
            
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during tag-based clustering: {e}")


def cluster_tools_by_description(csv_file_path: str, n_clusters: int = 5) -> None:
    """
    Clusters AI tools based on their descriptions using K-Means on TF-IDF vectors.

    Args:
        csv_file_path: Path to the processed CSV file.
        n_clusters: Number of clusters to form.
    """
    try:
        df = pd.read_csv(csv_file_path)
        
        # Ensure 'cleaned_description' exists
        if 'cleaned_description' not in df.columns:
            print("Error: 'cleaned_description' column not found.")
            return

        # Fill NaN values
        df['cleaned_description'] = df['cleaned_description'].fillna('')
        
        # Initialize TF-IDF Vectorizer for descriptions
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(df['cleaned_description'])
        
        # Perform K-Means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(tfidf_matrix)
        
        # Add cluster labels to the dataframe
        df['desc_cluster'] = cluster_labels
        
        print(f"\n--- K-Means Clustering Results (Descriptions, {n_clusters} clusters) ---")
        for i in range(n_clusters):
            cluster_tools = df[df['desc_cluster'] == i]['name'].tolist()
            print(f"Cluster {i+1}: {', '.join(cluster_tools)}")
            
        # Analyze top terms per cluster
        print("\n--- Top Terms per Cluster (from descriptions) ---")
        feature_names = vectorizer.get_feature_names_out()
        order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
        for i in range(n_clusters):
            top_terms = [feature_names[ind] for ind in order_centroids[i, :10]]
            print(f"Cluster {i+1} top terms: {', '.join(top_terms)}")
            
    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during description-based clustering: {e}")


if __name__ == "__main__":
    CSV_FILE = "ai_tools_processed.csv"
    
    cluster_tools_by_tags(CSV_FILE)
    cluster_tools_by_description(CSV_FILE)