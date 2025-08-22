import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import io
import base64
import ast


# Load the processed full dataset with clusters
@st.cache_data
def load_full_clustered_data():
    df = pd.read_csv("all_ai_tools_clustered.csv")
    # Re-parse 'created_at' and 'tag_list' columns
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['tag_list'] = df['tag_list'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
    return df


# Function for full dataset keyword/tag analysis
@st.cache_data
def analyze_full_keywords(df):
    keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
    keywords_df = keywords_df[keywords_df['keyword'] != ''] # Remove empty strings
    
    keyword_metrics = keywords_df.groupby('keyword').agg(
        count=('name', 'size'),
        avg_monthly_visits=('month_visited_count', 'mean'),
        avg_growth=('growth', 'mean'),
        avg_growth_rate=('growth_rate', 'mean')
    ).reset_index()
    
    # Filter for keywords that appear in at least 10 tools for more reliable stats
    keyword_metrics_filtered = keyword_metrics[keyword_metrics['count'] >= 10]
    
    return keywords_df, keyword_metrics_filtered


# Function to create a wordcloud image
def create_wordcloud_image(keyword_counts):
    # Remove very short or potentially non-informative tags for wordcloud
    filtered_counts = {k: v for k, v in keyword_counts.items() if len(k) > 2}
    
    if not filtered_counts:
        # Return an empty figure if no keywords
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No keywords available for word cloud", ha='center', va='center', transform=ax.transAxes)
        ax.axis("off")
        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        plt.close(fig)
        return buf
        
    fig, ax = plt.subplots(figsize=(8, 4))
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(filtered_counts)
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close(fig)
    return buf


# Function to convert image buffer to base64 for display
def get_image_base64(image_buf):
    return base64.b64encode(image_buf.getvalue()).decode()


# --- Streamlit App ---
st.set_page_config(page_title="AI Tools Full Dataset Analysis Dashboard", layout="wide")

st.title("AI Tools Full Dataset Analysis Dashboard")
st.markdown("This dashboard visualizes comprehensive insights from the analysis of the **full** AI tools dataset (`all_ai_tools_clustered.csv`).")

# Load data
df = load_full_clustered_data()

if df.empty:
    st.error("Error loading data. Please check the file.")
    st.stop()

# Perform keyword analysis
keywords_df, keyword_metrics_filtered = analyze_full_keywords(df)

# --- Main Dashboard Content ---
# 1. Data Overview
st.header("1. Data Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Tools", f"{len(df):,}")
col2.metric("Total Keyword Instances", f"{len(keywords_df):,}")
col3.metric("Unique Keywords", f"{keywords_df['keyword'].nunique():,}")
col4.metric("Avg. Tags per Tool", f"{df['tag_count'].mean():.1f}")

# 2. Key Metrics Overview
st.header("2. Key Metrics Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Avg. Monthly Visits", f"{df['month_visited_count'].mean():,.0f}")
col2.metric("Avg. Growth", f"{df['growth'].mean():,.0f}")
col3.metric("Avg. Growth Rate", f"{df['growth_rate'].mean():.2f}")

# 3. Top Tools Visualizations
st.header("3. Top Tools")
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("By Monthly Visits")
    top_visits = df.nlargest(10, 'month_visited_count')[['name', 'month_visited_count']]
    fig_visits = px.bar(top_visits, x='month_visited_count', y='name', orientation='h', title='Top 10 Tools by Monthly Visits')
    # Format the x-axis labels for better readability
    fig_visits.update_layout(xaxis_tickformat=',')
    st.plotly_chart(fig_visits, use_container_width=True)

with col2:
    st.subheader("By Growth")
    top_growth = df.nlargest(10, 'growth')[['name', 'growth']]
    fig_growth = px.bar(top_growth, x='growth', y='name', orientation='h', title='Top 10 Tools by Growth')
    fig_growth.update_layout(xaxis_tickformat=',')
    st.plotly_chart(fig_growth, use_container_width=True)

with col3:
    st.subheader("By Growth Rate")
    # Filter for tools with meaningful growth rate
    filtered_growth_df = df[df['month_visited_count'] > 1000]
    top_growth_rate = filtered_growth_df.nlargest(10, 'growth_rate')[['name', 'growth_rate']]
    fig_growth_rate = px.bar(top_growth_rate, x='growth_rate', y='name', orientation='h', title='Top 10 Tools by Growth Rate (>1k visits)')
    st.plotly_chart(fig_growth_rate, use_container_width=True)

# 4. Distributions
st.header("4. Data Distributions")
# Use log scale for visits and growth due to wide range
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Monthly Visits Distribution")
    # Add a small constant to handle log(0) if needed, though with real data it's unlikely to be zero
    # Let's just ensure we are using the right column and not applying log scale inappropriately in plotly
    # The EDA script used log scale, but plotly might need it specified differently or data might not be suitable for auto log binning here.
    # Let's first inspect the data range.
    # st.write(f"Min Monthly Visits: {df['month_visited_count'].min()}, Max: {df['month_visited_count'].max()}")
    # The data spans many orders of magnitude, so log scale is appropriate. Let's try type='log' for x-axis
    fig_hist_visits = px.histogram(df, x='month_visited_count', nbins=50, title='Distribution of Monthly Visits')
    fig_hist_visits.update_xaxes(type='log')
    fig_hist_visits.update_layout(xaxis_tickformat=',') # This formats the axis labels with commas
    st.plotly_chart(fig_hist_visits, use_container_width=True)
    # Debug: Check if data is being passed
    # st.write(df['month_visited_count'].describe())

with col2:
    st.subheader("Growth Distribution")
    fig_hist_growth = px.histogram(df, x='growth', nbins=50, title='Distribution of Growth')
    fig_hist_growth.update_xaxes(type='log')
    fig_hist_growth.update_layout(xaxis_tickformat=',')
    st.plotly_chart(fig_hist_growth, use_container_width=True)
    # Debug: Check if data is being passed
    # st.write(df['growth'].describe())

with col3:
    st.subheader("Growth Rate Distribution")
    # Filter for better visualization
    filtered_gr = df[df['growth_rate'] < 100]
    fig_hist_growth_rate = px.histogram(filtered_gr, x='growth_rate', nbins=50, title='Distribution of Growth Rate (< 100)')
    st.plotly_chart(fig_hist_growth_rate, use_container_width=True)

# 5. Correlation Analysis
st.header("5. Correlation Analysis")
corr_matrix = df[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].corr()
fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Correlation Matrix of Tool Metrics")
st.plotly_chart(fig_corr, use_container_width=True)

# 6. Cluster Analysis
st.header("6. Cluster Analysis")

# Check if cluster columns exist
if 'cluster_tags' in df.columns and 'cluster_desc' in df.columns:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Tag-Based Clusters")
        cluster_counts_tags = df['cluster_tags'].value_counts().sort_index()
        fig_cluster_counts_tags = px.bar(x=cluster_counts_tags.index, y=cluster_counts_tags.values, 
                                         labels={'x':'Tag Cluster', 'y':'Number of Tools'}, 
                                         title='Number of Tools per Tag-Based Cluster')
        st.plotly_chart(fig_cluster_counts_tags, use_container_width=True)
        
        # Average metrics per tag cluster
        st.subheader("Tag Cluster Characteristics")
        cluster_metrics_tags = df.groupby('cluster_tags')[['month_visited_count', 'growth_rate', 'tag_count']].mean().reset_index()
        fig_cluster_metrics_tags = px.scatter(cluster_metrics_tags, x='month_visited_count', y='growth_rate', size='tag_count', 
                                             color='cluster_tags', hover_data=['cluster_tags'], 
                                             title='Tag Clusters: Avg. Visits vs Avg. Growth Rate (Size = Avg. Tag Count)')
        fig_cluster_metrics_tags.update_layout(xaxis_tickformat=',')
        st.plotly_chart(fig_cluster_metrics_tags, use_container_width=True)
        
        # Display cluster definitions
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
        for i in range(10):
            st.write(f"**Cluster {i}**: {tag_cluster_details.get(i, 'N/A')}")

    with col2:
        st.subheader("Description-Based Clusters")
        cluster_counts_desc = df['cluster_desc'].value_counts().sort_index()
        fig_cluster_counts_desc = px.bar(x=cluster_counts_desc.index, y=cluster_counts_desc.values, 
                                         labels={'x':'Desc Cluster', 'y':'Number of Tools'}, 
                                         title='Number of Tools per Description-Based Cluster')
        st.plotly_chart(fig_cluster_counts_desc, use_container_width=True)
        
        # Average metrics per description cluster
        st.subheader("Description Cluster Characteristics")
        cluster_metrics_desc = df.groupby('cluster_desc')[['month_visited_count', 'growth_rate', 'tag_count']].mean().reset_index()
        fig_cluster_metrics_desc = px.scatter(cluster_metrics_desc, x='month_visited_count', y='growth_rate', size='tag_count', 
                                             color='cluster_desc', hover_data=['cluster_desc'], 
                                             title='Desc Clusters: Avg. Visits vs Avg. Growth Rate (Size = Avg. Tag Count)')
        fig_cluster_metrics_desc.update_layout(xaxis_tickformat=',')
        st.plotly_chart(fig_cluster_metrics_desc, use_container_width=True)
        
        # Display cluster definitions
        st.subheader("Description Cluster Definitions")
        desc_cluster_details = {
            0: "AI Content Generators (Image, Video, Music)",
            1: "AI Content & Marketing Platforms",
            2: "AI-Powered Apps (Mobile/Web)",
            3: "AI-Powered Management & Job Platforms",
            4: "AI Tools for Generating Content/Design",
            5: "AI Assistants & Tool Platforms",
            6: "Text, Image, Video AI Tools",
            7: "Customer Support & Sales Platforms",
            8: "AI-Driven Management Software/Solutions",
            9: "Data Analytics & Insights Platforms"
        }
        for i in range(10):
            st.write(f"**Cluster {i}**: {desc_cluster_details.get(i, 'N/A')}")
else:
    st.write("Cluster data not found in the dataset. Please run the clustering script first.")

# 7. Keyword Insights (Full Dataset)
st.header("7. Keyword Insights (Full Dataset)")

# 7.1 Keyword Frequency Word Cloud
st.subheader("Keyword Frequency Word Cloud")
keyword_counts = keywords_df['keyword'].value_counts()
wordcloud_buf = create_wordcloud_image(keyword_counts.to_dict())
wordcloud_base64 = get_image_base64(wordcloud_buf)
st.markdown(f"![Word Cloud](data:image/png;base64,{wordcloud_base64})")

# 7.2 Top Keywords by Metrics
st.subheader("Top Keywords by Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    top_visits_kw = keyword_metrics_filtered.nlargest(15, 'avg_monthly_visits')
    fig_kw_visits = px.bar(top_visits_kw, x='avg_monthly_visits', y='keyword', orientation='h', title='Top 15 by Avg. Monthly Visits (10+ tools)')
    fig_kw_visits.update_layout(xaxis_tickformat=',')
    st.plotly_chart(fig_kw_visits, use_container_width=True)

with col2:
    top_growth_kw = keyword_metrics_filtered.nlargest(15, 'avg_growth')
    fig_kw_growth = px.bar(top_growth_kw, x='avg_growth', y='keyword', orientation='h', title='Top 15 by Avg. Growth (10+ tools)')
    fig_kw_growth.update_layout(xaxis_tickformat=',')
    st.plotly_chart(fig_kw_growth, use_container_width=True)

with col3:
    # Filter for meaningful growth rate
    keyword_metrics_gr_filtered = keyword_metrics_filtered[keyword_metrics_filtered['avg_monthly_visits'] > 1000]
    top_growth_rate_kw = keyword_metrics_gr_filtered.nlargest(15, 'avg_growth_rate')
    fig_kw_growth_rate = px.bar(top_growth_rate_kw, x='avg_growth_rate', y='keyword', orientation='h', title='Top 15 by Avg. Growth Rate (10+ tools, >1k visits)')
    st.plotly_chart(fig_kw_growth_rate, use_container_width=True)

# 7.3 Keyword Correlation
st.subheader("Correlation of Average Keyword Metrics")
corr_kw_matrix = keyword_metrics_filtered[['avg_monthly_visits', 'avg_growth', 'avg_growth_rate']].corr(method='spearman')
fig_kw_corr = px.imshow(corr_kw_matrix, text_auto=True, aspect="auto", title="Correlation Matrix of Avg. Keyword Metrics (Spearman)")
st.plotly_chart(fig_kw_corr, use_container_width=True)

# 7.4 Keyword Co-occurrence Example
st.subheader("Keyword Co-occurrence Example")
# Example: Keywords co-occurring with 'ai'
tools_with_ai = df[df['tags_combined'].str.contains('ai', case=False, na=False)]
ai_keywords = [tag for sublist in tools_with_ai['tag_list'] for tag in sublist if tag != 'ai']
ai_keyword_counts = pd.Series(ai_keywords).value_counts().head(15)
fig_cooccur = px.bar(x=ai_keyword_counts.values, y=ai_keyword_counts.index, orientation='h', labels={'x':'Frequency', 'y':'Keyword'}, title="Top Co-occurring Keywords with 'ai'")
st.plotly_chart(fig_cooccur, use_container_width=True)

st.markdown("---")
st.caption("Dashboard generated based on analysis of 'all_ai_tools_clustered.csv'")