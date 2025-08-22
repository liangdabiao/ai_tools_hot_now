# AI Tools Analyse

This project involves the comprehensive analysis of a large dataset of AI tools to uncover market trends, popular categories, and high-growth potential areas. The dataset contains information on thousands of AI tools, including their names, descriptions, monthly visit counts, growth metrics, and associated tags/keywords.

## Project Structure

- `month-top.json`: An initial sample JSON data file.
- `all_ai_tools.csv`: The main raw dataset containing information on 8,000 AI tools.
- `all_ai_tools_cleaned.csv`: The dataset after initial data cleaning and preprocessing (standardizing tags, cleaning descriptions).
- `all_ai_tools_clustered.csv`: The final processed dataset with added cluster labels from K-Means analysis.
- `QWEN.md`: A detailed log of the analysis process, steps taken, and key findings.
- Scripts (e.g., `explore_full_dataset.py`, `clean_full_dataset.py`, `eda_full_dataset.py`, `analyze_tags_full.py`, `cluster_full_dataset.py`, `analyze_growth_potential.py`): Python scripts used for various stages of data analysis.
- Visualization Scripts (e.g., `dashboard_full.py`, `dashboard_growth_potential.py`): Streamlit applications for interactive data exploration.
- Generated Visualizations (e.g., `eda_distributions_full.png`, `tag_analysis_full.png`, various `viz_growth_*.html`): Static plots and interactive HTML charts produced during analysis.

## Key Findings Summary

Based on the analysis of the `all_ai_tools_clustered.csv` dataset:

1.  **Data Overview**: The analysis covered 8,000 AI tools. Tools were clustered into 10 groups based on their tags and descriptions, revealing distinct market segments.

2.  **Popular and Established Tools/Tags**: Tools like ChatGPT, Gemini, and Adobe dominate in terms of absolute monthly visits and overall growth. Common tags like "ai", "automation", and "content creation" are ubiquitous, indicating core application areas.

3.  **High-Growth Potential Areas**: By focusing on tools and categories with high growth rates (relative growth) rather than just high absolute numbers, several promising areas were identified:
    *   **Niche Creative AI**: Tags like `ai lyrics generator`, `text-to-music`, `songwriting`, `ai video creation`, and `music production` show exceptionally high average growth rates. This suggests a burgeoning market for specialized AI creative tools.
    *   **Data-Centric AI**: Tags such as `data pipeline`, `data cleaning`, `data transformation`, `rank tracking`, and `github integration` also exhibit strong average growth rates. This points to increasing demand for AI tools that enhance data processing, management, and developer workflows.
    *   **Emerging Clusters**: Description-based clusters associated with "AI-Powered Management & Job Platforms" and "AI-Powered Apps (Mobile/Web)" showed above-average growth rates, indicating potential in these application domains.

4.  **Interactive Dashboards**: Streamlit dashboards (`dashboard_full.py` and `dashboard_growth_potential.py`) were created to allow for interactive exploration of the full dataset, including distributions, correlations, tag analysis, cluster analysis, and specific views on high-growth potential tools and categories.

## How to Run

### Prerequisites

- Python 3.x
- Libraries: `pandas`, `matplotlib`, `seaborn`, `plotly`, `scikit-learn`, `wordcloud`, `streamlit`, `numpy`

Install dependencies:
```bash
pip install pandas matplotlib seaborn plotly scikit-learn wordcloud streamlit numpy
```

### Running Analysis Scripts

Execute the Python scripts in the following general order to reproduce the analysis:
1.  `explore_full_dataset.py`: Initial data exploration.
2.  `clean_full_dataset.py`: Data cleaning.
3.  `eda_full_dataset.py`: Exploratory Data Analysis (distributions, correlations).
4.  `analyze_tags_full.py`: In-depth tag/keyword analysis.
5.  `cluster_full_dataset.py`: K-Means clustering of tools.
6.  `analyze_growth_potential.py`: Analysis focused on identifying high-growth items.

### Running Dashboards

To launch the interactive dashboards:
```bash
streamlit run dashboard_full.py
```
or
```bash
streamlit run dashboard_growth_potential.py
```