import streamlit as st
import pandas as pd
import joblib
import re
import plotly.express as px
import time
from streamlit_lottie import st_lottie
import requests

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Flipkart Sentiment Analysis",
    page_icon="🛒",
    layout="wide",
)

# --- (Optional) Custom CSS for a more polished look ---
st.markdown("""
<style>
    .stApp { background-color: #000000; }
</style>
""", unsafe_allow_html=True)


# --- 2. FUNCTIONS ---
def load_lottieurl(url: str):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code != 200:
            return None
        return r.json()
    except requests.exceptions.RequestException:
        return None

@st.cache_data
def load_data(filename):
    df = pd.read_csv(filename)
    df.dropna(subset=['product_title', 'review'], inplace=True)
    return df

@st.cache_resource
def load_model_and_vectorizer(model_file, vectorizer_file):
    model = joblib.load(model_file)
    vectorizer = joblib.load(vectorizer_file)
    return model, vectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# --- 3. LOAD ASSETS ---
df = load_data('flipkart_reviews_dataset.csv')
model, vectorizer = load_model_and_vectorizer('sentiment_model.pkl', 'tfidf_vectorizer.pkl')
lottie_animation_url = "https://assets5.lottiefiles.com/packages/lf20_Vz3a25.json"
lottie_anim = load_lottieurl(lottie_animation_url)


# --- 4. SIDEBAR & MAIN TITLE ---
with st.sidebar:
    st.title("🛒 **Controls**")
    product_list = sorted(df['product_title'].unique())
    selected_product = st.selectbox("Select a Product", product_list)
    st.markdown("---")
    st.info("This app analyzes customer reviews for Flipkart products using a Machine Learning model.")

st.title("Flipkart Sentiment Analysis Dashboard")
st.markdown(f"### Now analyzing: **{selected_product}**")
st.markdown("---")

# --- 5. ANALYSIS LOGIC ---
if selected_product:
    product_df = df[df['product_title'] == selected_product].copy()
    
    with st.spinner("🤖 Analyzing reviews..."):
        product_df['cleaned_review'] = product_df['review'].apply(clean_text)
        X_product = vectorizer.transform(product_df['cleaned_review'])
        product_df['predicted_sentiment'] = model.predict(X_product)
        time.sleep(1)
        st.toast('Analysis Complete!', icon='✅')

    sentiment_counts = product_df['predicted_sentiment'].value_counts()
    positive_count = sentiment_counts.get('Positive', 0)
    negative_count = sentiment_counts.get('Negative', 0)
    neutral_count = sentiment_counts.get('Neutral', 0)

    # --- 6. UI TABS ---
    tab1, tab2 = st.tabs(["📊 Summary Dashboard", "✍️ Review Explorer"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sentiment Breakdown")
            # This chart remains the same
            sentiment_df = sentiment_counts.reset_index()
            sentiment_df.columns = ['Sentiment', 'Count']
            fig = px.pie(
                sentiment_df, values='Count', names='Sentiment',
                color='Sentiment',
                color_discrete_map={'Positive': '#2ca02c', 'Negative': '#d62728', 'Neutral': '#7f7f7f'},
                hole=0.5
            )
            fig.update_layout(showlegend=False, height=350, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Overall Sentiment")
            
            # --- THIS IS THE FIX ---
            # The text color is now set to #000000 (black) for high contrast
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 10px; background-color: #e6ffed; margin-bottom: 10px;">
                <h3 style="color: #000000; margin: 0;">👍 Positive: {positive_count} Reviews</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 10px; background-color: #fff5f5; margin-bottom: 10px;">
                <h3 style="color: #000000; margin: 0;">👎 Negative: {negative_count} Reviews</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 10px; background-color: #f7fafc; border: 1px solid #e2e8f0;">
                <h3 style="color: #000000; margin: 0;">😐 Neutral: {neutral_count} Reviews</h3>
            </div>
            """, unsafe_allow_html=True)

    with tab2:
        st.subheader("Explore Individual Reviews")
        review_filter = st.selectbox(
            "Filter reviews by sentiment:",
            options=('All', 'Positive', 'Negative', 'Neutral')
        )

        if review_filter == 'All':
            reviews_to_show = product_df
        else:
            reviews_to_show = product_df[product_df['predicted_sentiment'] == review_filter]

        if not reviews_to_show.empty:
            for _, row in reviews_to_show.head(10).iterrows():
                st.markdown(f"> {row['review']}")
                col1, col2 = st.columns([1, 4])
                with col1:
                    st.write(f"**Rating:** {row['rating']} ⭐")
                with col2:
                    st.write(f"**Predicted Sentiment:** {row['predicted_sentiment']}")
                st.markdown("---")
        else:
            st.warning(f"No {review_filter} reviews found for this product.")