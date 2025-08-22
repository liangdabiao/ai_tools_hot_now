import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns


def perform_clustering_on_full_dataset(csv_file_path: str, output_csv_path: str) -> None:
    """
    Performs K-Means clustering on the full AI tools dataset based on tags and descriptions.
    Adds cluster labels to the dataframe and saves it.

    Args:
        csv_file_path: Path to the cleaned full dataset CSV file.
        output_csv_path: Path to save the dataset with cluster labels.
    """
    try:
        # 1. Load the cleaned data
        df = pd.read_csv(csv_file_path)
        print(f"Loaded dataset with {len(df)} tools.")
        
        # 2. Clustering based on Tags
        print("\n--- Clustering based on Tags ---")
        # Ensure 'tags_combined' has no NaNs
        df['tags_combined'] = df['tags_combined'].fillna('')
        
        # Check for any non-string entries
        if not all(isinstance(x, str) for x in df['tags_combined']):
            print("Warning: Non-string entries found in 'tags_combined'. Converting to string.")
            df['tags_combined'] = df['tags_combined'].astype(str)

        vectorizer_tags = TfidfVectorizer(max_features=5000, stop_words='english', lowercase=True)
        tfidf_matrix_tags = vectorizer_tags.fit_transform(df['tags_combined'])
        
        # Determine number of clusters (for now, let's use 10 as an example)
        n_clusters_tags = 10
        kmeans_tags = KMeans(n_clusters=n_clusters_tags, random_state=42, n_init=10)
        cluster_labels_tags = kmeans_tags.fit_predict(tfidf_matrix_tags)
        df['cluster_tags'] = cluster_labels_tags
        
        # Analyze top terms per tag cluster
        print("Top terms for each tag-based cluster:")
        feature_names_tags = vectorizer_tags.get_feature_names_out()
        order_centroids_tags = kmeans_tags.cluster_centers_.argsort()[:, ::-1]
        for i in range(n_clusters_tags):
            top_terms = [feature_names_tags[ind] for ind in order_centroids_tags[i, :10]]
            print(f"  Cluster {i}: {', '.join(top_terms)}")

        # 3. Clustering based on Descriptions
        print("\n--- Clustering based on Descriptions ---")
        # Ensure 'cleaned_description' has no NaNs
        df['cleaned_description'] = df['cleaned_description'].fillna('')
        
        # Check for any non-string entries
        if not all(isinstance(x, str) for x in df['cleaned_description']):
            print("Warning: Non-string entries found in 'cleaned_description'. Converting to string.")
            df['cleaned_description'] = df['cleaned_description'].astype(str)
            
        vectorizer_desc = TfidfVectorizer(max_features=5000, stop_words='english', lowercase=True)
        tfidf_matrix_desc = vectorizer_desc.fit_transform(df['cleaned_description'])
        
        # Determine number of clusters (for now, let's use 10 as an example)
        n_clusters_desc = 10
        kmeans_desc = KMeans(n_clusters=n_clusters_desc, random_state=42, n_init=10)
        cluster_labels_desc = kmeans_desc.fit_predict(tfidf_matrix_desc)
        df['cluster_desc'] = cluster_labels_desc

        # Analyze top terms per description cluster
        print("Top terms for each description-based cluster:")
        feature_names_desc = vectorizer_desc.get_feature_names_out()
        order_centroids_desc = kmeans_desc.cluster_centers_.argsort()[:, ::-1]
        for i in range(n_clusters_desc):
            top_terms = [feature_names_desc[ind] for ind in order_centroids_desc[i, :10]]
            print(f"  Cluster {i}: {', '.join(top_terms)}")
            
        # 4. Save the dataframe with new cluster columns
        df.to_csv(output_csv_path, index=False)
        print(f"\nDataset with cluster labels saved to {output_csv_path}")

        # 5. Basic Cluster Analysis
        print("\n--- Basic Cluster Analysis ---")
        
        # Cluster sizes
        print("Tag-based cluster sizes:")
        print(df['cluster_tags'].value_counts().sort_index().to_string())
        print("\nDescription-based cluster sizes:")
        print(df['cluster_desc'].value_counts().sort_index().to_string())

        # Metrics per cluster
        print("\nAverage metrics per tag-based cluster:")
        cluster_metrics_tags = df.groupby('cluster_tags')[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].mean()
        print(cluster_metrics_tags.to_string())
        
        print("\nAverage metrics per description-based cluster:")
        cluster_metrics_desc = df.groupby('cluster_desc')[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].mean()
        print(cluster_metrics_desc.to_string())
        
        # Top tools per cluster (example for tag-based)
        print("\n--- Example: Top tools by visits in each tag-based cluster ---")
        for i in range(n_clusters_tags):
            top_tools = df[df['cluster_tags'] == i].nlargest(3, 'month_visited_count')[['name', 'month_visited_count']]
            print(f"  Cluster {i} top tools:")
            print(top_tools.to_string(index=False))

    except FileNotFoundError:
        print(f"Error: File {csv_file_path} not found.")
    except Exception as e:
        print(f"An unexpected error occurred during clustering: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    INPUT_CSV = "all_ai_tools_cleaned.csv"
    OUTPUT_CSV = "all_ai_tools_clustered.csv"
    perform_clustering_on_full_dataset(INPUT_CSV, OUTPUT_CSV)