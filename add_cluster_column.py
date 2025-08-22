import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# This script re-runs the clustering to add the 'cluster' column to the processed data file,
# which the dashboard expects.

CSV_FILE = "ai_tools_processed.csv"
df = pd.read_csv(CSV_FILE)

# --- Clustering by Tags (same as in cluster_analysis.py) ---
df['tags_combined'] = df['tags'].fillna('').apply(lambda x: ' '.join([tag.strip().lower() for tag in x.split(',')]))
vectorizer_tags = TfidfVectorizer()
tfidf_matrix_tags = vectorizer_tags.fit_transform(df['tags_combined'])
kmeans_tags = KMeans(n_clusters=5, random_state=42)
cluster_labels_tags = kmeans_tags.fit_predict(tfidf_matrix_tags)
df['cluster'] = cluster_labels_tags

# Save the updated dataframe with the 'cluster' column
df.to_csv(CSV_FILE, index=False)
print(f"Updated {CSV_FILE} with 'cluster' column.")