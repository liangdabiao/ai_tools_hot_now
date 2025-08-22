import streamlit as st
import pandas as pd
import plotly.express as px
import ast


# Load the processed full dataset with clusters
@st.cache_data
def load_full_clustered_data():
    df = pd.read_csv("all_ai_tools_clustered.csv")
    # Re-parse 'created_at' and 'tag_list' columns
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['tag_list'] = df['tag_list'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
    return df


# --- Streamlit App ---
st.set_page_config(page_title="High Growth Potential AI Tools", layout="wide")

st.title("High Growth Potential AI Tools")
st.markdown("This dashboard highlights AI tools and categories that show strong signs of future growth.")

# Load data
df = load_full_clustered_data()

if df.empty:
    st.error("Error loading data. Please check the file.")
    st.stop()

# --- Main Content ---
st.header("1. Promising Individual Tools")

# Filter for tools with meaningful scale to avoid noise, but not too high to focus on growers
# Let's look at tools with visits between 1,000 and 5 million
filtered_tools_df = df[(df['month_visited_count'] > 1000) & (df['month_visited_count'] < 5_000_000)].copy()

# Find tools with high growth rate
top_growth_rate_tools = filtered_tools_df.nlargest(20, 'growth_rate')[['name', 'description', 'month_visited_count', 'growth', 'growth_rate']]

st.subheader("Top 20 Tools by Growth Rate (1K < Visits < 5M)")
st.dataframe(top_growth_rate_tools, use_container_width=True)
st.write("**Insight:** These tools are growing very fast relative to their current size. They could be emerging stars.")


st.header("2. Promising Technology Areas (Tags)")

# --- Keyword/Tag Analysis ---
keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
keywords_df = keywords_df[keywords_df['keyword'] != '']

# Aggregate metrics for each keyword
keyword_metrics = keywords_df.groupby('keyword').agg(
    count=('name', 'size'),
    avg_monthly_visits=('month_visited_count', 'mean'),
    avg_growth_rate=('growth_rate', 'mean')
).reset_index()

# Filter for keywords that are in multiple tools and have a reasonable average size
# This helps find growing trends, not just one-off viral tools
promising_keywords = keyword_metrics[
    (keyword_metrics['count'] >= 15) & 
    (keyword_metrics['avg_monthly_visits'] > 5000) &
    (keyword_metrics['avg_monthly_visits'] < 2_000_000) # Exclude very large, likely mature areas
]

# Find the tags with the highest average growth rate
top_growth_rate_keywords = promising_keywords.nlargest(20, 'avg_growth_rate')

st.subheader("Top 20 High-Growth Tags (15+ tools, 5K < Avg Visits < 2M)")
st.dataframe(top_growth_rate_keywords, use_container_width=True)
st.write("**Insight:** These tags represent technology areas or use cases where the average tool is growing rapidly. They are past the initial niche stage but not yet mature.")

# Show some example tools for the top tags
st.subheader("Example Tools for Top High-Growth Tags")
selected_tag = st.selectbox("Select a tag to see example tools:", top_growth_rate_keywords['keyword'].tolist())

if selected_tag:
    example_tools = df[df['tags_combined'].str.contains(selected_tag, case=False, na=False)].nlargest(5, 'growth_rate')[['name', 'description', 'month_visited_count', 'growth_rate']]
    st.write(f"**Tools tagged with '{selected_tag}':**")
    st.dataframe(example_tools, use_container_width=True)


st.header("3. Promising Categories (Clusters)")

# --- Cluster Analysis ---
if 'cluster_tags' in df.columns:
    # Calculate average metrics for tag-based clusters
    cluster_metrics_tags = df.groupby('cluster_tags').agg(
        tool_count=('name', 'size'),
        avg_monthly_visits=('month_visited_count', 'mean'),
        avg_growth_rate=('growth_rate', 'mean')
    ).reset_index()
    
    # Filter for meaningful clusters
    promising_clusters_tags = cluster_metrics_tags[
        (cluster_metrics_tags['tool_count'] >= 50) & 
        (cluster_metrics_tags['avg_monthly_visits'] > 10000) &
        (cluster_metrics_tags['avg_monthly_visits'] < 5_000_000)
    ]
    
    top_growth_rate_clusters_tags = promising_clusters_tags.nlargest(10, 'avg_growth_rate')
    
    st.subheader("Top 10 High-Growth Tag-Based Clusters (50+ tools, 10K < Avg Visits < 5M)")
    st.dataframe(top_growth_rate_clusters_tags, use_container_width=True)
    st.write("**Insight:** These clusters group tools with similar tags. A high growth rate for a cluster suggests the entire category is expanding quickly.")
    
    # Cluster definitions (from previous analysis)
    st.subheader("Tag Cluster Definitions")
    tag_cluster_details = {
        0: "Content, Writing, SEO, Generators",
        1: "AI, Management, Learning, Code, Automation",
        2: "Data, Analysis, Automation, Intelligence",
        3: "Customer, Chatbot, Support, Sales",
        4: "Resume, Job, Career, Interview",
        5: "Video, AI, Creation, Editing",
        6: "Design, AI, Logo, Website",
        7: "Music, Voice, Audio, Transcription",
        8: "Image, AI, Photo, Art",
        9: "Marketing, Email, Social Media, Automation"
    }
    for idx, row in top_growth_rate_clusters_tags.iterrows():
        cluster_id = int(row['cluster_tags'])
        st.write(f"- **Cluster {cluster_id}**: {tag_cluster_details.get(cluster_id, 'N/A')}")

st.markdown("---")
st.caption("Dashboard generated based on analysis of 'all_ai_tools_clustered.csv'")