import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import io
import base64


# Load the processed data
@st.cache_data
def load_data():
    df = pd.read_csv("ai_tools_processed.csv")
    # Ensure 'tag_list' column exists for keyword analysis
    if 'tags' in df.columns:
        df['tag_list'] = df['tags'].str.split(',').apply(lambda x: [tag.strip().lower() for tag in x] if isinstance(x, list) or isinstance(x, str) else [])
    else:
        st.error("Error: 'tags' column not found in the data.")
        return pd.DataFrame() # Return empty DataFrame on error
    return df


# Function for keyword analysis
@st.cache_data
def analyze_keywords(df):
    keywords_df = df.explode('tag_list').rename(columns={'tag_list': 'keyword'})
    keywords_df = keywords_df[keywords_df['keyword'] != ''] # Remove empty strings
    
    keyword_metrics = keywords_df.groupby('keyword').agg(
        count=('name', 'size'),
        avg_monthly_visits=('month_visited_count', 'mean'),
        avg_growth=('growth', 'mean'),
        avg_growth_rate=('growth_rate', 'mean')
    ).reset_index()
    
    # Filter for keywords that appear in at least 2 tools
    keyword_metrics_filtered = keyword_metrics[keyword_metrics['count'] >= 2]
    
    return keywords_df, keyword_metrics_filtered


# Function to create a wordcloud image
def create_wordcloud_image(keyword_counts):
    # Remove 'ai' and 'ai tools' from the counts for the wordcloud
    filtered_counts = keyword_counts.drop(['ai', 'ai tools'], errors='ignore')
    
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
st.set_page_config(page_title="AI Tools Analysis Dashboard", layout="wide")

st.title("AI Tools Analysis Dashboard")
st.markdown("This dashboard visualizes comprehensive insights from the analysis of AI tools data.")

# Load data
df = load_data()

if df.empty:
    st.stop()

# Perform keyword analysis
keywords_df, keyword_metrics_filtered = analyze_keywords(df)

# --- Main Dashboard Content ---
# 1. Data Overview
st.header("1. Data Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Tools", len(df))
col2.metric("Total Keyword Instances", len(keywords_df))
col3.metric("Unique Keywords", keywords_df['keyword'].nunique())
col4.metric("Avg. Tags per Tool", f"{df['tag_count'].mean():.1f}")

# 2. Key Metrics Overview
st.header("2. Key Metrics Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Avg. Monthly Visits (Millions)", f"{df['month_visited_count'].mean() / 1_000_000:.2f}")
col2.metric("Avg. Growth (Millions)", f"{df['growth'].mean() / 1_000_000:.2f}")
col3.metric("Avg. Growth Rate", f"{df['growth_rate'].mean():.2f}")

# 3. Top Tools Visualizations
st.header("3. Top Tools")
col1, col2 = st.columns(2)

with col1:
    st.subheader("By Monthly Visits")
    top_visits = df.nlargest(10, 'month_visited_count')[['name', 'month_visited_count']]
    fig_visits = px.bar(top_visits, x='month_visited_count', y='name', orientation='h', title='Top 10 Tools by Monthly Visits')
    st.plotly_chart(fig_visits, use_container_width=True)

with col2:
    st.subheader("By Growth Rate")
    # Filter for tools with meaningful growth rate
    filtered_growth_df = df[df['month_visited_count'] >= 1000]
    top_growth = filtered_growth_df.nlargest(10, 'growth_rate')[['name', 'growth_rate']]
    fig_growth = px.bar(top_growth, x='growth_rate', y='name', orientation='h', title='Top 10 Tools by Growth Rate (Min. 1000 visits)')
    st.plotly_chart(fig_growth, use_container_width=True)

# 4. Distributions
st.header("4. Data Distributions")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Monthly Visits Distribution")
    fig_hist_visits = px.histogram(df, x='month_visited_count', nbins=20, title='Distribution of Monthly Visits')
    st.plotly_chart(fig_hist_visits, use_container_width=True)

with col2:
    st.subheader("Growth Rate Distribution")
    fig_hist_growth = px.histogram(df, x='growth_rate', nbins=20, title='Distribution of Growth Rate')
    st.plotly_chart(fig_hist_growth, use_container_width=True)

# 5. Correlation Analysis
st.header("5. Correlation Analysis")
corr_matrix = df[['month_visited_count', 'growth', 'growth_rate', 'tag_count', 'word_count']].corr()
fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Correlation Matrix of Tool Metrics")
st.plotly_chart(fig_corr, use_container_width=True)

# 6. Cluster Analysis
st.header("6. Cluster Analysis")

# 6.1 Cluster Details
st.subheader("Cluster Definitions")

# These details are from the output of add_cluster_columns.py
tag_cluster_details = {
    0: {"name": "Design/Dev/Reading Tools", "tools": "Free Paraphrasing Tool-Toolsmart, Arena, Bitbucket, Lovart, Framer AI, The StoryGraph", "top_terms": "design, website, reading, code, book, rewriter, tool, community, integration, content"},
    1: {"name": "General AI/Chat/Assistants", "tools": "Toolsmart Free Humanize AI, Babe Chat AI, PTE APEUni, Talkie AI, mercor.com, Dippy Widget - AI Character Chat, MiniMax, Z.ai, Unlucid AI, AI Hay, Candy.ai, Creative Fabrica, Tactiq, Trae, Miro, Studydrive, CrushOn.AI, intercom.com, Fathom 2.0, HeraHaven, venice.ai, Superhuman, CHAI APP", "top_terms": "ai, generation, chat, assistant, writing, code, integration, character, girlfriend, meeting"},
    2: {"name": "Image Editing/Enhancement", "tools": "Pixelcut, PhotoGrid | Collage Maker, PicWish, Pixlr, Upscale.media, Adobe Podcast, airbrush.com, myimg.ai, Img Upscaler", "top_terms": "image, photo, editor, ai, enhancer, editing, background, removal, generator, remover"},
    3: {"name": "AI Music Generator", "tools": "Brev.ai: AI Music Generator Free Online", "top_terms": "music, generator, sound, royalty, lyrics, vocal, effects, remover, free, to"},
    4: {"name": "Multimedia Converters/Video", "tools": "Free YouTube to MP3 Converter, Vidfly, Deevid.ai., Transkriptor, Clideo, VidIq, Beacons AI 2.0, Pollo AI, Uhmegle, Kapwing, Image To Video AI - ImageMover", "top_terms": "video, to, generator, ai, text, audio, youtube, image, converter, tools"}
}

desc_cluster_details = {
    0: {"name": "Web/Design Tools", "tools": "Bitbucket, Lovart, Framer AI", "top_terms": "design, tool, web, nocode, publishing, features, cms, jira, optimized, cicd"},
    1: {"name": "Platforms/Collab/Content", "tools": "Arena, Clideo, VidIq, Pixlr, mercor.com, Beacons AI 2.0, Adobe Podcast, Miro, Uhmegle, The StoryGraph, Kapwing", "top_terms": "platform, editing, aipowered, online, video, tools, collaborative, content, creators, adobe"},
    2: {"name": "Image Processing/Learning", "tools": "Pixelcut, PhotoGrid | Collage Maker, PicWish, Dippy Widget - AI Character Chat, MiniMax, airbrush.com, AI Hay, Tactiq, myimg.ai, Studydrive, Fathom 2.0, HeraHaven", "top_terms": "ai, photo, editor, removal, background, tools, learning, assistant, unblurring, enhancements"},
    3: {"name": "AI Chat/Role-Playing", "tools": "Vidfly, Transkriptor, Babe Chat AI, Talkie AI, Candy.ai, CrushOn.AI, intercom.com, CHAI APP", "top_terms": "ai, platform, chat, video, character, creation, service, characters, voice, companion"},
    4: {"name": "General AI Generation", "tools": "Toolsmart Free Humanize AI, Free Paraphrasing Tool-Toolsmart, Free YouTube to MP3 Converter, Deevid.ai., PTE APEUni, Upscale.media, Z.ai, Pollo AI, Unlucid AI, Creative Fabrica, Trae, Brev.ai: AI Music Generator Free Online, Img Upscaler, venice.ai, Superhuman, Image To Video AI - ImageMover", "top_terms": "free, images, aipowered, ai, tool, videos, generator, text, online, creating"}
}

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Tag-Based Clusters**")
    for i in range(5):
        details = tag_cluster_details[i]
        with st.expander(f"Cluster {i} - {details['name']}"):
            st.write(f"**Top Terms:** {details['top_terms']}")
            st.write(f"**Tools:** {details['tools']}")

with col2:
    st.markdown("**Description-Based Clusters**")
    for i in range(5):
        details = desc_cluster_details[i]
        with st.expander(f"Cluster {i} - {details['name']}"):
            st.write(f"**Top Terms:** {details['top_terms']}")
            st.write(f"**Tools:** {details['tools']}")

# 6.2 Cluster Visualizations
col1, col2 = st.columns(2)

with col1:
    st.subheader("Tag-Based Cluster Sizes")
    cluster_counts = df['cluster'].value_counts().sort_index()
    fig_cluster_counts = px.bar(x=cluster_counts.index, y=cluster_counts.values, labels={'x':'Tag Cluster', 'y':'Number of Tools'}, title='Number of Tools per Tag-Based Cluster')
    st.plotly_chart(fig_cluster_counts, use_container_width=True)

with col2:
    st.subheader("Description-Based Cluster Sizes")
    desc_cluster_counts = df['desc_cluster'].value_counts().sort_index()
    fig_desc_cluster_counts = px.bar(x=desc_cluster_counts.index, y=desc_cluster_counts.values, labels={'x':'Desc Cluster', 'y':'Number of Tools'}, title='Number of Tools per Description-Based Cluster')
    st.plotly_chart(fig_desc_cluster_counts, use_container_width=True)

# 6.3 Cluster Characteristics
st.subheader("Cluster Characteristics")
col1, col2 = st.columns(2)

with col1:
    # Average metrics per tag cluster
    cluster_metrics = df.groupby('cluster')[['month_visited_count', 'growth_rate', 'tag_count', 'word_count']].mean().reset_index()
    fig_cluster_metrics = px.scatter(cluster_metrics, x='month_visited_count', y='growth_rate', size='tag_count', color='cluster', hover_data=['cluster'], title='Tag Clusters: Visits vs Growth Rate (Size = Avg Tag Count)')
    st.plotly_chart(fig_cluster_metrics, use_container_width=True)

with col2:
    # Average metrics per description cluster
    desc_cluster_metrics = df.groupby('desc_cluster')[['month_visited_count', 'growth_rate', 'tag_count', 'word_count']].mean().reset_index()
    fig_desc_cluster_metrics = px.scatter(desc_cluster_metrics, x='month_visited_count', y='growth_rate', size='tag_count', color='desc_cluster', hover_data=['desc_cluster'], title='Desc Clusters: Visits vs Growth Rate (Size = Avg Tag Count)')
    st.plotly_chart(fig_desc_cluster_metrics, use_container_width=True)

# 7. Keyword Insights
st.header("7. Keyword Insights")

# 7.1 Keyword Frequency Word Cloud
st.subheader("Keyword Frequency Word Cloud")
keyword_counts = keywords_df['keyword'].value_counts()
wordcloud_buf = create_wordcloud_image(keyword_counts)
wordcloud_base64 = get_image_base64(wordcloud_buf)
st.markdown(f"![Word Cloud](data:image/png;base64,{wordcloud_base64})")

# 7.2 Top Keywords by Metrics
st.subheader("Top Keywords by Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    top_visits_kw = keyword_metrics_filtered.nlargest(10, 'avg_monthly_visits')
    fig_kw_visits = px.bar(top_visits_kw, x='avg_monthly_visits', y='keyword', orientation='h', title='Top 10 by Avg. Monthly Visits')
    st.plotly_chart(fig_kw_visits, use_container_width=True)

with col2:
    top_growth_kw = keyword_metrics_filtered.nlargest(10, 'avg_growth')
    fig_kw_growth = px.bar(top_growth_kw, x='avg_growth', y='keyword', orientation='h', title='Top 10 by Avg. Growth')
    st.plotly_chart(fig_kw_growth, use_container_width=True)

with col3:
    # Filter for meaningful growth rate
    keyword_metrics_gr_filtered = keyword_metrics_filtered[keyword_metrics_filtered['avg_monthly_visits'] > 10000]
    top_growth_rate_kw = keyword_metrics_gr_filtered.nlargest(10, 'avg_growth_rate')
    fig_kw_growth_rate = px.bar(top_growth_rate_kw, x='avg_growth_rate', y='keyword', orientation='h', title='Top 10 by Avg. Growth Rate (>10k visits)')
    st.plotly_chart(fig_kw_growth_rate, use_container_width=True)

# 7.3 Keyword Correlation
st.subheader("Correlation of Average Keyword Metrics")
corr_kw_matrix = keyword_metrics_filtered[['avg_monthly_visits', 'avg_growth', 'avg_growth_rate']].corr(method='spearman')
fig_kw_corr = px.imshow(corr_kw_matrix, text_auto=True, aspect="auto", title="Correlation Matrix of Avg. Keyword Metrics (Spearman)")
st.plotly_chart(fig_kw_corr, use_container_width=True)

# 7.4 Keyword Co-occurrence Example
st.subheader("Keyword Co-occurrence Example")
# Example: Keywords co-occurring with 'ai'
tools_with_ai = df[df['tags'].str.lower().str.contains('ai', na=False)]
ai_keywords = tools_with_ai['tag_list'].explode()
ai_keyword_counts = ai_keywords.value_counts().drop('ai', errors='ignore').head(10)
fig_cooccur = px.bar(x=ai_keyword_counts.values, y=ai_keyword_counts.index, orientation='h', labels={'x':'Frequency', 'y':'Keyword'}, title="Top Co-occurring Keywords with 'ai'")
st.plotly_chart(fig_cooccur, use_container_width=True)

st.markdown("---")
st.caption("Dashboard generated based on analysis of 'ai_tools_processed.csv'")