import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Mentor Match",
    page_icon="🤝",
    layout="wide",
)

# Apple-inspired CSS styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Main Title Styling */
    .main-title {
        font-weight: 700;
        font-size: 3rem;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -0.022em;
    }

    .sub-title {
        font-weight: 400;
        font-size: 1.5rem;
        text-align: center;
        margin-bottom: 3rem;
        color: #86868B;
    }

    /* Card Styling with Theme Awareness */
    .mentor-card {
        border-radius: 20px;
        padding: 24px;
        margin-bottom: 20px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.1);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.01), 0 1px 3px rgba(0, 0, 0, 0.08);
        transition: all 0.3s cubic-bezier(0, 0, 0.5, 1);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
    }

    .mentor-card:hover {
        transform: scale(1.02);
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
    }

    .mentor-name {
        font-weight: 600;
        font-size: 1.25rem;
        margin-bottom: 4px;
        color: var(--text-color);
    }

    .mentor-title {
        font-weight: 400;
        font-size: 0.9rem;
        color: #86868B;
        margin-bottom: 16px;
    }

    .mentor-detail {
        font-size: 0.95rem;
        margin-bottom: 8px;
        color: var(--text-color);
    }

    .detail-label {
        font-weight: 600;
        color: var(--text-color);
    }

    .similarity-badge {
        background-color: #0071E3;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 12px;
    }

    /* Button Styling */
    .stButton>button {
        background-color: #0071E3;
        color: white !important;
        border-radius: 20px;
        padding: 10px 24px;
        font-weight: 500;
        border: none;
        transition: all 0.2s ease;
    }

    .stButton>button:hover {
        background-color: #0077ED;
        transform: translateY(-1px);
    }

    /* Input styling */
    .stTextInput>div>div>input {
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Cache data loading and model training
@st.cache_data
def load_and_prep_data():
    data = pd.read_excel('mentor_data.xlsx')
    data['techStack'] = data['techStack'].fillna('')
    data['specialization'] = data['specialization'].fillna('')
    data['profile_text'] = data['specialization'] + " " + data['techStack']
    return data

@st.cache_resource
def train_model(data):
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(data['profile_text']).toarray()

    features = np.hstack((tfidf_matrix, data[['levelOfExperience']].values))

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=5, random_state=42)
    mentor_clusters = kmeans.fit_predict(features_scaled)
    data['cluster'] = mentor_clusters

    return tfidf, scaler, features_scaled, data

# Load data and model
data = load_and_prep_data()
tfidf, scaler, features_scaled, data = train_model(data)

# Header section
st.markdown('<h1 class="main-title">Mentor Match</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Find the perfect mentor to accelerate your career.</p>', unsafe_allow_html=True)

# Main layout
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown("### Your Preferences")
    with st.container():
        specialization = st.text_input("Desired Specialization", placeholder="e.g., Software Engineering")
        tech_stack = st.text_input("Preferred Tech Stack", placeholder="e.g., Python, React")
        experience_level = st.number_input("Preferred Mentor Experience (Years)", min_value=0, max_value=50, value=5)

        find_button = st.button("Find My Match")

with col2:
    if find_button:
        # Preprocess user input
        user_text = f"{specialization} {tech_stack}"
        user_tfidf = tfidf.transform([user_text]).toarray()
        user_features = np.hstack((user_tfidf, [[float(experience_level)]]))
        user_features_scaled = scaler.transform(user_features)

        # Recommendation logic
        similarities = cosine_similarity(user_features_scaled, features_scaled)[0]
        data['similarity'] = similarities
        top_mentors = data.sort_values(by='similarity', ascending=False).head(3)

        st.markdown("### Top Recommendations")

        for _, mentor in top_mentors.iterrows():
            st.markdown(f"""
                <div class="mentor-card">
                    <div class="mentor-name">{mentor['userName']}</div>
                    <div class="mentor-title">{mentor['professionalTitle']}</div>
                    <div class="mentor-detail"><span class="detail-label">Specialization:</span> {mentor['specialization']}</div>
                    <div class="mentor-detail"><span class="detail-label">Tech Stack:</span> {mentor['techStack']}</div>
                    <div class="mentor-detail"><span class="detail-label">Experience:</span> {mentor['levelOfExperience']} years</div>
                    <div class="mentor-detail"><span class="detail-label">LinkedIn:</span> <a href="{mentor['linkedin']}" target="_blank">View Profile</a></div>
                    <div class="mentor-detail"><span class="detail-label">Reviews:</span> {mentor['combined_reviews'][:200]}...</div>
                    <div class="similarity-badge">Match Score: {mentor['similarity']:.1%}</div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Enter your preferences on the left and click 'Find My Match' to see recommendations.")

# Footer
st.markdown("""
    <div style="text-align: center; margin-top: 5rem; color: #86868B; font-size: 0.8rem;">
        &copy; 2026 Mentor Match System. Designed with precision.
    </div>
""", unsafe_allow_html=True)
