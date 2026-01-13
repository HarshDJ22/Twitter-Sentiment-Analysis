import streamlit as st
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk
from ntscraper import Nitter


# ---------------------- Famous Personalities Database ----------------------
FAMOUS_TWEETS = {
    "Parth": [
        "Mars needs memes! 🚀 Working on making life multiplanetary while having fun doing it.",
        "Just had another sleepless night working on Tesla's next breakthrough. Worth every second!",
        "The future of humanity is looking bright. Innovation never stops!",
        "Sometimes I wonder if we're moving too fast with technology. But then I remember the possibilities.",
        "Twitter... I mean X is becoming the everything app. Free speech matters! 💪"
    ],
    "barackobama": [
        "Michelle and I are grateful for all the support. Together, we can build a better future for our kids.",
        "Climate change isn't a distant threat—it's happening now. We need to act decisively.",
        "Democracy requires participation from all of us. Your voice matters. Go vote!",
        "Hope is not blind optimism. It's the belief that we can make things better through hard work.",
        "Reading has always been my escape. Books open up new worlds and perspectives."
    ],
    "cristiano": [
        "Training hard every day! Age is just a number when you have passion and dedication! 💪⚽",
        "Family is everything. Spending quality time with my kids brings me the greatest joy. ❤️",
        "Another victory for the team! Together we are stronger! Siuuuu! 🏆",
        "Disappointed with today's performance. We'll come back stronger next time.",
        "Grateful for all the fans around the world. Your support means everything to me! 🙏"
    ],
    "narendramodi": [
        "India's youth is our greatest strength. Together we are building a New India! 🇮🇳",
        "Digital India is transforming lives. Technology should empower every citizen.",
        "Cleanliness is next to godliness. Swachh Bharat mission continues! 🧹",
        "Our farmers feed the nation. We must support them in every possible way.",
        "Unity in diversity is India's greatest strength. Jai Hind! 🇮🇳"
    ],
    "justinbieber": [
        "Life is beautiful when you focus on the good things. Grateful for everything! 🙏",
        "Music has the power to heal. Working on something special for you all! 🎵",
        "Hailey and I are blessed. Love is the most powerful force in the universe! ❤️",
        "Sometimes the pressure gets overwhelming. Taking care of mental health is important.",
        "My fans are incredible! Thank you for supporting my journey through everything! 💙"
    ],
    "katyperry": [
        "Feeling like a firework today! ✨ Remember to shine your light bright!",
        "Motherhood is the most challenging and rewarding job ever. Love you Daisy! 👶",
        "Climate change is real. We need to protect our planet for future generations! 🌍",
        "Orlando and I are so happy together. Love wins always! 💕",
        "Sometimes I feel like I'm swimming upstream. But I won't give up! 🏊‍♀️"
    ],
    "virat.kohli": [
        "Cricket is not just a game, it's my life! Playing for India is the greatest honor! 🏏🇮🇳",
        "Anushka and Vamika are my world. Family gives me strength to perform! ❤️",
        "Fitness is not a destination, it's a journey. Stay dedicated and consistent! 💪",
        "Disappointing loss today. The team and I will work harder and come back stronger.",
        "Thank you to all the fans for the incredible support! You make us champions! 🏆"
    ],
    "priyankachopra": [
        "Representing India on global platforms fills my heart with pride! 🇮🇳✨",
        "Nick and Malti have changed my life completely. Love knows no boundaries! ❤️",
        "Women empowerment is not just a hashtag, it's a movement we must support! 💪",
        "Missing India so much. Home is where the heart is! 🏠",
        "Sometimes the journey gets tough, but persistence pays off. Keep going! 🌟"
    ],
    "amitabhbachchan": [
        "T 4567 - The morning sun brings new hope and endless possibilities. Good morning! 🌅",
        "Work is worship. Every day is a gift to serve through cinema and connect with audiences.",
        "Family time is the most precious gift. Three generations under one roof! 👨‍👩‍👧‍👦",
        "Health challenges remind us to be grateful for every moment. Stay strong! 💪",
        "Cinema has been my life's journey. Grateful for 50+ years in this beautiful industry! 🎬"
    ],
    "aliaa08": [
        "Acting is my passion, but being a mother to Raha is my greatest role! 👶❤️",
        "Sustainable fashion and conscious living - small steps towards a better planet! 🌱",
        "Ranbir and I are living our beautiful love story. Grateful for this journey! 💕",
        "Some days are harder than others, but we keep moving forward with hope.",
        "Thank you for all the love for my films! Your support means everything! 🎭"
    ],
    "deepikapadukone": [
        "Mental health awareness is close to my heart. It's okay to not be okay. Seek help! 💚",
        "Ranveer brings so much joy and laughter into my life! Love you! 😂❤️",
        "Cinema has the power to change perspectives and touch hearts. Grateful for this journey! 🎬",
        "Some days anxiety gets the better of me. But I'm learning to cope better.",
        "India's diversity and culture inspire me every day. Proud to be Indian! 🇮🇳"
    ],
    "tigerjackieshroff": [
        "Fitness is not about being better than someone else. It's about being better than you were yesterday! 💪",
        "Action sequences push me to my limits, but I love every moment of it! 🎬",
        "Family has always been my strength. Mom and Krishna mean everything to me! ❤️",
        "Sometimes I doubt myself, but then I remember why I started this journey.",
        "Dancing and martial arts are my meditation. They keep me centered! 🥋💃"
    ]
}


# ---------------------- Cache Resources ----------------------
@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return stopwords.words('english')


@st.cache_resource
def load_model_and_vectorizer():
    with open('model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer


@st.cache_resource
def initialize_scraper():
    return Nitter(log_level=1)


# ---------------------- Sentiment Prediction ----------------------
def predict_sentiment(text, model, vectorizer, stop_words):
    text = re.sub('[^a-zA-Z]', ' ', text).lower().split()
    text = [word for word in text if word not in stop_words]
    text = ' '.join(text)
    text = vectorizer.transform([text])
    sentiment = model.predict(text)
    return "Negative" if sentiment == 0 else "Positive"


# ---------------------- Tweet Fetching ----------------------
def get_tweets_data(username, scraper):
    """
    Fetch tweets either from famous personalities database or from live scraping
    """
    # Check if username matches any famous personality
    if username.lower() in FAMOUS_TWEETS:
        tweets_list = []
        for tweet_text in FAMOUS_TWEETS[username.lower()]:
            tweets_list.append({'text': tweet_text})
        return {'tweets': tweets_list}
    
    # If not a famous personality, try live scraping
    try:
        return scraper.get_tweets(username, mode='user', number=5)
    except Exception as e:
        return {'tweets': []}


# ---------------------- Callback Functions ----------------------
def fetch_celebrity_tweets(username):
    """Callback function to fetch tweets for selected celebrity"""
    st.session_state.selected_celebrity = username
    st.session_state.fetch_tweets = True


# ---------------------- UI Helpers ----------------------
def create_card(tweet_text, sentiment, dark_mode):
    if dark_mode:
        bg_color = "#1e1e1e" if sentiment == "Positive" else "#3c0d0d"
        border_color = "#4CAF50" if sentiment == "Positive" else "#f44336"
        text_color = "white"
    else:
        bg_color = "#e8f5e9" if sentiment == "Positive" else "#ffebee"
        border_color = "#388e3c" if sentiment == "Positive" else "#d32f2f"
        text_color = "black"

    card_html = f"""
    <div style="
        background-color: {bg_color};
        border-left: 6px solid {border_color};
        padding: 15px;
        border-radius: 8px;
        margin: 12px 0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    ">
        <h5 style="color: {text_color}; margin-bottom: 5px;">{sentiment} Sentiment</h5>
        <p style="color: {text_color};">{tweet_text}</p>
    </div>
    """
    return card_html


def display_famous_personalities():
    """Display clickable famous personalities"""
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            text-align: center;
        ">
            <h3 style="color: white; margin: 0; font-size: 18px;">✨ Click on Famous Personalities to Analyze Their Tweets ✨</h3>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Create columns for better layout
    col1, col2, col3, col4 = st.columns(4)
    
    personalities = [
        ("Parth", "🚀 Elon Musk", "Tech Visionary"),
        ("barackobama", "🏛️ Barack Obama", "Former President"),
        ("cristiano", "⚽ Cristiano", "Football Legend"),
        ("narendramodi", "🇮🇳 Narendra Modi", "PM of India"),
        ("justinbieber", "🎵 Justin Bieber", "Pop Star"),
        ("katyperry", "💫 Katy Perry", "Singer"),
        ("virat.kohli", "🏏 Virat Kohli", "Cricket Captain"),
        ("priyankachopra", "🎬 Priyanka Chopra", "Global Actor"),
        ("amitabhbachchan", "🎭 Amitabh Bachchan", "Bollywood Legend"),
        ("aliaa08", "⭐ Alia Bhatt", "Bollywood Star"),
        ("deepikapadukone", "💚 Deepika Padukone", "Mental Health Advocate"),
        ("tigerjackieshroff", "🥋 Tiger Shroff", "Action Star")
    ]
    
    for i, (username, display_name, desc) in enumerate(personalities):
        col = [col1, col2, col3, col4][i % 4]
        with col:
            # Create custom styled button using CSS
            if st.button(
                f"{display_name}\n{desc}",
                key=f"celebrity_{username}",
                on_click=fetch_celebrity_tweets,
                args=[username],
                help=f"Click to analyze {display_name}'s tweets"
            ):
                pass  # The callback function handles the logic
    
    # Custom CSS for celebrity buttons
    st.markdown(
        f"""
        <style>
            div[data-testid="column"] button[kind="secondary"] {{
                width: 100% !important;
                height: 80px !important;
                background-color: {'#262730' if st.session_state.get('dark_mode', True) else '#f8f9fa'} !important;
                color: {'white' if st.session_state.get('dark_mode', True) else 'black'} !important;
                border: 2px solid {'#4a4a4a' if st.session_state.get('dark_mode', True) else '#dee2e6'} !important;
                border-radius: 8px !important;
                font-size: 12px !important;
                white-space: pre-line !important;
                text-align: center !important;
                margin: 5px 0 !important;
                transition: all 0.3s ease !important;
            }}
            
            div[data-testid="column"] button[kind="secondary"]:hover {{
                background-color: {'#3d3d4d' if st.session_state.get('dark_mode', True) else '#e9ecef'} !important;
                border-color: #667eea !important;
                transform: translateY(-2px) !important;
                box-shadow: 0 4px 8px rgba(0,0,0,0.2) !important;
            }}
        </style>
        """,
        unsafe_allow_html=True
    )


# ---------------------- Dark Mode Styling ----------------------
def set_dark_mode(dark_mode):
    # Store dark mode state for use in other functions
    st.session_state.dark_mode = dark_mode
    
    if dark_mode:
        st.markdown(
            """
            <style>
                /* Hide only the decoration bar, not the entire header */
                [data-testid="stDecoration"] {display: none;}
                footer {visibility: hidden;}
                
                /* Hide main menu items but keep sidebar functionality */
                #MainMenu > div:nth-child(1) {display: none !important;}
                #MainMenu > div:nth-child(2) {display: none !important;}
                #MainMenu > div:nth-child(3) {display: none !important;}
                
                /* Ensure hamburger button is always visible and properly styled */
                button[data-testid="collapsedControl"] {
                    display: block !important;
                    visibility: visible !important;
                    color: white !important;
                    background-color: #262730 !important;
                    border: 1px solid #4a4a4a !important;
                    border-radius: 4px !important;
                }
                
                button[data-testid="collapsedControl"]:hover {
                    background-color: #3d3d4d !important;
                }
                
                /* Navbar/header background for dark mode */
                header[data-testid="stHeader"] {
                    background-color: #262730 !important;
                    border-bottom: 1px solid #4a4a4a !important;
                }
                
                /* Reduce top padding after hiding decoration */
                #root > div:nth-child(1) > div > div > div > div > section > div {padding-top: 1rem;}
                
                .stApp {
                    background-color: #121212 !important;
                    color: white !important;
                }
                
                /* Sidebar styling for dark mode */
                section[data-testid="stSidebar"] {
                    background-color: #262730 !important;
                }
                
                /* Radio button styling */
                div[data-testid="stRadio"] > div {
                    color: white !important;
                }
                
                div[data-testid="stRadio"] label {
                    color: white !important;
                }
                
                /* Text input styling */
                div[data-testid="stTextInput"] > div > div > input {
                    color: white !important;
                    background-color: #262730 !important;
                }
                
                div[data-testid="stTextInput"] label {
                    color: white !important;
                }
                
                /* Text area styling */
                div[data-testid="stTextArea"] label {
                    color: white !important;
                }
                
                div[data-testid="stTextArea"] textarea {
                    color: white !important;
                    background-color: #262730 !important;
                }
                
                /* Button styling */
                div[data-testid="stButton"] button {
                    color: white !important;
                    background-color: #262730 !important;
                    border: 1px solid #4a4a4a !important;
                }
                
                /* Widget labels */
                [data-testid="stWidgetLabel"] {
                    color: white !important;
                }
                
                [data-testid="stWidgetLabel"] p {
                    color: white !important;
                }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
                /* Hide only the decoration bar, not the entire header */
                [data-testid="stDecoration"] {display: none;}
                footer {visibility: hidden;}
                
                /* Hide main menu items but keep sidebar functionality */
                #MainMenu > div:nth-child(1) {display: none !important;}
                #MainMenu > div:nth-child(2) {display: none !important;}
                #MainMenu > div:nth-child(3) {display: none !important;}
                
                /* Ensure hamburger button is always visible and properly styled for light mode */
                button[data-testid="collapsedControl"] {
                    display: block !important;
                    visibility: visible !important;
                    color: #262730 !important;
                    background-color: #ffffff !important;
                    border: 1px solid #ddd !important;
                    border-radius: 4px !important;
                }
                
                button[data-testid="collapsedControl"]:hover {
                    background-color: #f8f9fa !important;
                }
                
                button[data-testid="collapsedControl"] svg {
                    color: #262730 !important;
                }
                
                /* Navbar/header background for light mode */
                header[data-testid="stHeader"] {
                    background-color: #ffffff !important;
                    border-bottom: 1px solid #e0e0e0 !important;
                }
                
                /* Reduce top padding after hiding decoration */
                #root > div:nth-child(1) > div > div > div > div > section > div {padding-top: 1rem;}
                
                .stApp {
                    background-color: white !important;
                    color: black !important;
                }
                
                /* Sidebar styling for light mode */
                section[data-testid="stSidebar"] {
                    background-color: #f0f2f6 !important;
                }
                
                /* Radio button styling */
                div[data-testid="stRadio"] > div {
                    color: black !important;
                }
                
                div[data-testid="stRadio"] label {
                    color: black !important;
                }
                
                div[data-testid="stRadio"] span {
                    color: black !important;
                }
                
                /* Text input styling */
                div[data-testid="stTextInput"] > div > div > input {
                    color: black !important;
                    background-color: white !important;
                    border: 1px solid #ccc !important;
                }
                
                div[data-testid="stTextInput"] label {
                    color: black !important;
                }
                
                /* Text area styling */
                div[data-testid="stTextArea"] label {
                    color: black !important;
                }
                
                div[data-testid="stTextArea"] textarea {
                    color: black !important;
                    background-color: white !important;
                    border: 1px solid #ccc !important;
                }
                
                /* Button styling */
                div[data-testid="stButton"] button {
                    color: black !important;
                    background-color: white !important;
                    border: 1px solid #ccc !important;
                }
                
                /* Widget labels */
                [data-testid="stWidgetLabel"] {
                    color: black !important;
                }
                
                [data-testid="stWidgetLabel"] p {
                    color: black !important;
                }
                
                /* Main content text */
                .main .block-container {
                    color: black !important;
                }
                
                /* Ensure all text elements are black */
                p, span, div, label {
                    color: black !important;
                }
                
                /* Radio button text specifically */
                .stRadio > div > div > div > label > div:nth-child(2) {
                    color: black !important;
                }
            </style>
            """,
            unsafe_allow_html=True,
        )


# ---------------------- Main App ----------------------
def main():
    st.set_page_config(page_title="Twitter Sentiment Analysis", layout="wide")

    # Initialize session state
    if 'selected_celebrity' not in st.session_state:
        st.session_state.selected_celebrity = None
    if 'fetch_tweets' not in st.session_state:
        st.session_state.fetch_tweets = False

    # Sidebar for theme toggle
    st.sidebar.header("⚙️ Settings")
    dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=True)
    set_dark_mode(dark_mode)

    # Title with Twitter icon
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-top: 60px;">
            <img src="https://images.icon-icons.com/122/PNG/512/twitter_socialnetwork_20007.png" 
                 width="40" height="40">
            <h1 style="display: inline; margin: 0;">Twitter Sentiment Analysis</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("Analyze sentiments of tweets or your own text with an **interactive UI** ✨")

    # Load resources
    stop_words = load_stopwords()
    model, vectorizer = load_model_and_vectorizer()
    scraper = initialize_scraper()

    # User choice
    option = st.radio("Choose an option 👇", ["✍️ Input text", "👤 Get tweets from user"], horizontal=True)
    
    if option == "✍️ Input text":
        text_input = st.text_area("💬 Enter text to analyze sentiment")
        if st.button("🔍 Analyze"):
            if text_input.strip():
                sentiment = predict_sentiment(text_input, model, vectorizer, stop_words)
                st.markdown(create_card(text_input, sentiment, dark_mode), unsafe_allow_html=True)
            else:
                st.warning("⚠️ Please enter some text.")

    elif option == "👤 Get tweets from user":
        # Display clickable famous personalities section
        display_famous_personalities()
        
        # Handle celebrity tweet fetching
        if st.session_state.fetch_tweets and st.session_state.selected_celebrity:
            with st.spinner(f"Fetching tweets for {st.session_state.selected_celebrity}..."):
                tweets_data = get_tweets_data(st.session_state.selected_celebrity, scraper)
                
            if 'tweets' in tweets_data and tweets_data['tweets']:
                st.success(f"✨ Found {len(tweets_data['tweets'])} sample tweets for **{st.session_state.selected_celebrity}**!")
                
                for i, tweet in enumerate(tweets_data['tweets'], 1):
                    tweet_text = tweet['text']
                    sentiment = predict_sentiment(tweet_text, model, vectorizer, stop_words)
                    
                    # Add tweet number for better UX
                    enhanced_card = f"""
                    <div style="
                        background-color: {'#1e1e1e' if sentiment == 'Positive' else '#3c0d0d'} if dark_mode else {'#e8f5e9' if sentiment == 'Positive' else '#ffebee'};
                        border-left: 6px solid {'#4CAF50' if sentiment == 'Positive' else '#f44336'};
                        padding: 15px;
                        border-radius: 8px;
                        margin: 12px 0;
                        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
                    ">
                        <div style="display: flex; justify-content: between; align-items: center; margin-bottom: 8px;">
                            <h5 style="color: {'white' if dark_mode else 'black'}; margin: 0; flex-grow: 1;">{sentiment} Sentiment</h5>
                            <small style="color: {'#b0b0b0' if dark_mode else '#666'}; font-size: 12px;">Tweet {i}</small>
                        </div>
                        <p style="color: {'white' if dark_mode else 'black'}; margin: 0; line-height: 1.5;">{tweet_text}</p>
                    </div>
                    """
                    st.markdown(enhanced_card, unsafe_allow_html=True)
            else:
                st.error("❌ Error loading sample tweets. Please try again.")
            
            # Reset the fetch flag
            st.session_state.fetch_tweets = False
        
        # Manual username input
        st.markdown("---")
        st.markdown("**Or enter any Twitter username manually:**")
        username = st.text_input("Enter Twitter username (without @)")
        if st.button("📥 Fetch Tweets"):
            if username.strip():
                with st.spinner("Fetching tweets..."):
                    tweets_data = get_tweets_data(username, scraper)
                    
                if 'tweets' in tweets_data and tweets_data['tweets']:
                    if username.lower() in FAMOUS_TWEETS:
                        st.success(f"✨ Found {len(tweets_data['tweets'])} sample tweets for **{username}**!")
                    else:
                        st.success(f"📱 Fetched {len(tweets_data['tweets'])} live tweets for **{username}**!")
                    
                    for i, tweet in enumerate(tweets_data['tweets'], 1):
                        tweet_text = tweet['text']
                        sentiment = predict_sentiment(tweet_text, model, vectorizer, stop_words)
                        
                        # Add tweet number for better UX
                        enhanced_card = f"""
                        <div style="
                            background-color: {'#1e1e1e' if sentiment == 'Positive' else '#3c0d0d'} if dark_mode else {'#e8f5e9' if sentiment == 'Positive' else '#ffebee'};
                            border-left: 6px solid {'#4CAF50' if sentiment == 'Positive' else '#f44336'};
                            padding: 15px;
                            border-radius: 8px;
                            margin: 12px 0;
                            box-shadow: 0 2px 6px rgba(0,0,0,0.2);
                        ">
                            <div style="display: flex; justify-content: between; align-items: center; margin-bottom: 8px;">
                                <h5 style="color: {'white' if dark_mode else 'black'}; margin: 0; flex-grow: 1;">{sentiment} Sentiment</h5>
                                <small style="color: {'#b0b0b0' if dark_mode else '#666'}; font-size: 12px;">Tweet {i}</small>
                            </div>
                            <p style="color: {'white' if dark_mode else 'black'}; margin: 0; line-height: 1.5;">{tweet_text}</p>
                        </div>
                        """
                        st.markdown(enhanced_card, unsafe_allow_html=True)
                else:
                    if username.lower() in FAMOUS_TWEETS:
                        st.error("❌ Error loading sample tweets. Please try again.")
                    else:
                        st.error("❌ No tweets found or user doesn't exist. Try one of the famous personalities above!")
            else:
                st.warning("⚠️ Please enter a username.")


if __name__ == "__main__":
    main()
