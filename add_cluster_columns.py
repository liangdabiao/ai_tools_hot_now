import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# This script re-runs the clustering to add the 'cluster' and 'desc_cluster' columns to the processed data file,
# which the dashboard expects. It also prints the cluster details for reference.

CSV_FILE = "ai_tools_processed.csv"
df = pd.read_csv(CSV_FILE)

# --- Clustering by Tags (same as in cluster_analysis.py) ---
df['tags_combined'] = df['tags'].fillna('').apply(lambda x: ' '.join([tag.strip().lower() for tag in x.split(',')]))
vectorizer_tags = TfidfVectorizer()
tfidf_matrix_tags = vectorizer_tags.fit_transform(df['tags_combined'])
kmeans_tags = KMeans(n_clusters=5, random_state=42)
cluster_labels_tags = kmeans_tags.fit_predict(tfidf_matrix_tags)
df['cluster'] = cluster_labels_tags

# Get top terms per tag cluster
feature_names_tags = vectorizer_tags.get_feature_names_out()
order_centroids_tags = kmeans_tags.cluster_centers_.argsort()[:, ::-1]

# --- Clustering by Description (same as in cluster_analysis.py) ---
df['cleaned_description'] = df['cleaned_description'].fillna('')
vectorizer_desc = TfidfVectorizer(max_features=1000, stop_words='english')
tfidf_matrix_desc = vectorizer_desc.fit_transform(df['cleaned_description'])
kmeans_desc = KMeans(n_clusters=5, random_state=42)
cluster_labels_desc = kmeans_desc.fit_predict(tfidf_matrix_desc)
df['desc_cluster'] = cluster_labels_desc

# Get top terms per description cluster
feature_names_desc = vectorizer_desc.get_feature_names_out()
order_centroids_desc = kmeans_desc.cluster_centers_.argsort()[:, ::-1]

# Save the updated dataframe with the 'cluster' and 'desc_cluster' columns
df.to_csv(CSV_FILE, index=False)
print(f"Updated {CSV_FILE} with 'cluster' and 'desc_cluster' columns.")

# Print cluster details for reference in the dashboard
print("\n--- Tag-Based Cluster Details ---")
for i in range(5):
    cluster_tools = df[df['cluster'] == i]['name'].tolist()
    top_terms = [feature_names_tags[ind] for ind in order_centroids_tags[i, :10]]
    print(f"Cluster {i+1}:")
    print(f"  Tools: {', '.join(cluster_tools)}")
    print(f"  Top Tags: {', '.join(top_terms)}\n")

print("\n--- Description-Based Cluster Details ---")
for i in range(5):
    cluster_tools = df[df['desc_cluster'] == i]['name'].tolist()
    top_terms = [feature_names_desc[ind] for ind in order_centroids_desc[i, :10]]
    print(f"Cluster {i+1}:")
    print(f"  Tools: {', '.join(cluster_tools)}")
    print(f"  Top Description Terms: {', '.join(top_terms)}\n")