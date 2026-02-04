"""
Fake News Detector V3 - With Groq AI + Web Search
Run with: streamlit run app.py
"""

import streamlit as st
import torch
import numpy as np
import re
from datetime import datetime
import time
import json
import requests
import nltk
from nltk.tokenize import sent_tokenize
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from groq import Groq

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)

download_nltk_data()

# Page configuration
st.set_page_config(
    page_title="Fake News Detector V3",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .ai-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        margin-left: 10px;
    }
    .search-badge {
        display: inline-block;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        margin-left: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Feature Extractor Class
class AdvancedFeatureExtractor:
    def __init__(self):
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.clickbait_words = [
            'shocking', 'unbelievable', 'amazing', 'incredible', 'secret',
            'revealed', 'exposed', 'hidden', 'truth', 'breaking', 'urgent', 'alert'
        ]
        
    def extract_features(self, text):
        if not isinstance(text, str) or len(text) == 0:
            return self._get_empty_features()
        
        features = {}
        text_lower = text.lower()
        
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['avg_word_length'] = np.mean([len(word) for word in text.split()])
        features['sentence_count'] = len(sent_tokenize(text))
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['all_caps_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        features['clickbait_score'] = sum(1 for word in self.clickbait_words if word in text_lower)
        
        sentiment = self.sentiment_analyzer.polarity_scores(text)
        features['sentiment_compound'] = sentiment['compound']
        features['sentiment_pos'] = sentiment['pos']
        features['sentiment_neg'] = sentiment['neg']
        
        blob = TextBlob(text)
        features['subjectivity'] = blob.sentiment.subjectivity
        features['number_count'] = len(re.findall(r'\d+', text))
        
        absolute_terms = ['always', 'never', 'all', 'none', 'everyone', 'nobody']
        features['absolute_count'] = sum(1 for word in absolute_terms if word in text_lower.split())
        
        return features
    
    def _get_empty_features(self):
        return {k: 0.0 for k in [
            'text_length', 'word_count', 'avg_word_length', 'sentence_count',
            'exclamation_count', 'question_count', 'all_caps_ratio',
            'clickbait_score', 'sentiment_compound', 'sentiment_pos', 
            'sentiment_neg', 'subjectivity', 'number_count', 'absolute_count'
        ]}

# Groq AI Handler with Tavily Web Search
# Groq AI Handler with Tavily Web Search - UPDATED
class GroqAIVerifier:
    def __init__(self, groq_key, tavily_key=None):
        self.groq_key = groq_key
        self.tavily_key = tavily_key
        # Updated models list (December 2024)
        self.models = [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",  # Faster fallback
            "mixtral-8x7b-32768",
            "gemma2-9b-it"
        ]
    
    def search_web(self, query):
        """Search web using Tavily API for recent information"""
        if not self.tavily_key:
            return None
        
        try:
            response = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.tavily_key,
                    "query": query,
                    "max_results": 3,
                    "search_depth": "basic"
                },
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                
                if results:
                    context = "\n\n".join([
                        f"Source: {r.get('title', 'Unknown')}\nContent: {r.get('content', '')[:400]}..."
                        for r in results[:3]
                    ])
                    return context
            
        except Exception as e:
            print(f"Tavily error: {e}")
        
        return None
        
    def verify_claim(self, statement):
        """Verify claim with web search - IMPROVED ERROR HANDLING"""
        
        # Search web first
        search_context = self.search_web(statement)
        
        # Build prompt
        if search_context:
            prompt = f"""You are a fact-checker with recent web search results.

Statement: "{statement}"

Recent search results:
{search_context}

Analyze using the search results. Respond with JSON:
{{
    "verdict": "TRUE" or "FALSE",
    "confidence": 0.85,
    "reasoning": "Explanation based on search results",
    "red_flags": []
}}"""
        else:
            prompt = f"""Fact-check this statement: "{statement}"

Respond with JSON:
{{
    "verdict": "TRUE" or "FALSE",
    "confidence": 0.85,
    "reasoning": "Explanation",
    "red_flags": []
}}"""

        # Try each model with detailed error tracking
        errors = []
        
        for model_name in self.models:
            try:
                # Initialize client fresh each time
                client = Groq(api_key=self.groq_key)
                
                chat_completion = client.chat.completions.create(
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a fact-checker. Respond ONLY with valid JSON. No markdown, no code blocks."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    model=model_name,
                    temperature=0.3,
                    max_tokens=500,
                    top_p=1,
                    stream=False
                )
                
                # Get response
                content = chat_completion.choices[0].message.content
                
                # Clean response
                content = content.strip()
                content = content.replace('```json', '').replace('```', '')
                content = content.replace('`', '')
                
                # Parse JSON
                result = json.loads(content)
                
                # Validate required fields
                if 'verdict' not in result or 'confidence' not in result:
                    raise ValueError("Missing required fields in response")
                
                return {
                    "status": "success",
                    "model_used": model_name,
                    "verdict": result.get("verdict", "UNKNOWN"),
                    "confidence": float(result.get("confidence", 0.5)),
                    "reasoning": result.get("reasoning", "No reasoning provided"),
                    "red_flags": result.get("red_flags", []),
                    "web_search_used": search_context is not None
                }
                
            except json.JSONDecodeError as e:
                errors.append(f"{model_name}: JSON parse error - {str(e)[:50]}")
                continue
                
            except Exception as e:
                error_msg = str(e)
                errors.append(f"{model_name}: {error_msg[:100]}")
                
                # Check for specific error types
                if "rate_limit" in error_msg.lower():
                    time.sleep(1)  # Wait before trying next model
                continue
        
        # All models failed - return detailed error
        return {
            "status": "error", 
            "message": f"All models failed. Errors: {'; '.join(errors[:2])}"
        }

# Load model
@st.cache_resource
def load_model():
    """Load the trained DistilBERT model"""
    try:
        current_dir = Path(__file__).parent
        model_path = str(current_dir / 'distilbert_fake_news')
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        return model, tokenizer, device
    except Exception as e:
        st.warning(f"⚠️ Trained model not available: {e}")
        st.info("💡 App will work with Groq AI only")
        return None, None, None

@st.cache_resource
def initialize_components():
    return AdvancedFeatureExtractor()

# Prediction function
def predict_with_model(statement, model, tokenizer, device, feature_extractor):
    """Make prediction using trained model"""
    if model is None:
        return None
    
    inputs = tokenizer(statement, padding=True, truncation=True, max_length=128, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[0]
        bert_pred = torch.argmax(probs).item()
        bert_confidence = probs[bert_pred].item()
    
    features = feature_extractor.extract_features(statement)
    
    return {
        'prediction': bert_pred,
        'confidence': bert_confidence,
        'true_prob': probs[1].item(),
        'fake_prob': probs[0].item(),
        'features': features
    }

# Main App
def main():
    # Header
    st.markdown('<div class="main-header">🔍 Fake News Detector V3</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Real-Time Verification <span class="ai-badge">✨ Groq AI</span><span class="search-badge">🌐 Web Search</span></div>', unsafe_allow_html=True)
    
    # Load components
    model, tokenizer, device = load_model()
    feature_extractor = initialize_components()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("🤖 AI Verification")
        use_groq = st.checkbox("Enable Groq AI", value=True, help="Real-time AI fact-checking")
        
        groq_api_key = None
        tavily_api_key = None
        
        if use_groq:
            groq_api_key = st.text_input(
                "Groq API Key",
                type="password",
                help="Get free key from console.groq.com"
            )
            
            st.markdown("---")
            st.subheader("🌐 Web Search (NEW!)")
            st.info("📰 Enable verification of recent news & current events")
            
            tavily_api_key = st.text_input(
                "Tavily API Key",
                type="password",
                help="Get free key from tavily.com"
            )
            
            if groq_api_key:
                st.success("✅ Groq AI: Active")
            else:
                st.info("🔑 Enter Groq key to enable")
                st.markdown("[Get Groq Key →](https://console.groq.com)")
            
            if tavily_api_key:
                st.success("✅ Web Search: Enabled")
                st.caption("Can verify recent events!")
            else:
                st.warning("⚠️ Web Search: Disabled")
                st.caption("Limited to AI's training knowledge")
                st.markdown("[Get Tavily Key →](https://tavily.com)")
        
        st.markdown("---")
        
        st.subheader("📊 System Status")
        if model is not None:
            st.success("✅ Trained Model: Ready")
            st.caption(f"Device: {device}")
        else:
            st.warning("⚠️ Model: Not loaded")
        
        if groq_api_key and tavily_api_key:
            st.success("✅ Full System: Active")
            st.caption("All features enabled")
        elif groq_api_key:
            st.info("⚪ Partial: AI only")
            st.caption("Add Tavily for recent news")
        else:
            st.warning("⚠️ AI: Inactive")
        
        st.markdown("---")
        
        st.subheader("ℹ️ About V3")
        st.info("""
        **Features:**
        - 🎓 Trained DistilBERT
        - 🤖 Groq AI (Llama 3.3 70B)
        - 🌐 Real-time web search
        - 📊 Ensemble predictions
        - 💡 Explainable results
        
        **Accuracy:** 76%+ on test data
        **NEW:** Verifies recent events!
        """)
    
    # Initialize handlers
    groq_handler = GroqAIVerifier(groq_api_key, tavily_api_key) if groq_api_key else None
    
    # Main content
    st.header("📝 Enter Statement to Analyze")
    
    statement = st.text_area(
        "Paste news statement or claim:",
        height=150,
        placeholder="e.g., 'PM Modi was elected as Prime Minister of India for the third time in 2024'"
    )
    
    col1, col2 = st.columns([1, 3])
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.rerun()
    
    if analyze_button and statement.strip():
        
        # Progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = {}
        
        # Model analysis
        if model is not None:
            status_text.text("🤖 Analyzing with trained model...")
            progress_bar.progress(25)
            results['model'] = predict_with_model(statement, model, tokenizer, device, feature_extractor)
            time.sleep(0.2)
        
        progress_bar.progress(40)
        
        # Groq AI analysis with web search
        if groq_handler:
            if tavily_api_key:
                status_text.text("🌐 Searching web for recent information...")
                progress_bar.progress(60)
                time.sleep(0.3)
                status_text.text("🧠 Consulting Groq AI with search results...")
            else:
                status_text.text("🧠 Consulting Groq AI (no web search)...")
            
            progress_bar.progress(80)
            results['ai'] = groq_handler.verify_claim(statement)
            time.sleep(0.3)
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        time.sleep(0.3)
        progress_bar.empty()
        status_text.empty()
        
        # Display Results
        st.markdown("---")
        st.subheader("📊 Analysis Results")
        
        # Calculate final verdict
        final_verdict = None
        final_confidence = 0.5
        
        if 'model' in results and 'ai' in results and results['ai'].get('status') == 'success':
            # Both available
            model_score = results['model']['true_prob']
            ai_verdict = results['ai']['verdict']
            ai_conf = results['ai']['confidence']
            
            ai_score = ai_conf if ai_verdict == "TRUE" else (1 - ai_conf)
            combined_score = (0.6 * ai_score) + (0.4 * model_score)
            
            final_verdict = "TRUE" if combined_score > 0.5 else "FALSE"
            final_confidence = combined_score if combined_score > 0.5 else (1 - combined_score)
            
        elif 'ai' in results and results['ai'].get('status') == 'success':
            # Only AI
            final_verdict = results['ai']['verdict']
            final_confidence = results['ai']['confidence']
            
        elif 'model' in results:
            # Only model
            final_verdict = "TRUE" if results['model']['prediction'] == 1 else "FALSE"
            final_confidence = results['model']['confidence']
        
        # Display verdict
        if final_verdict:
            is_true = final_verdict == "TRUE"
            color = "green" if is_true else "red"
            emoji = "✅" if is_true else "❌"
            
            # Show if web search was used
            web_search_badge = ""
            if 'ai' in results and results['ai'].get('web_search_used'):
                web_search_badge = '<span style="background: #4CAF50; color: white; padding: 0.2rem 0.5rem; border-radius: 10px; font-size: 0.8rem; margin-left: 10px;">🌐 Verified with Web Search</span>'
            
            st.markdown(f"""
                <div style='background-color: {"#d4edda" if is_true else "#f8d7da"}; 
                            padding: 2rem; border-radius: 0.5rem; 
                            border-left: 5px solid {color}; margin: 1rem 0;'>
                    <h2 style='color: {color}; margin: 0;'>
                        {emoji} {final_verdict} {web_search_badge}
                    </h2>
                    <p style='font-size: 1.2rem; margin: 0.5rem 0 0 0;'>
                        Overall Confidence: <strong>{final_confidence*100:.1f}%</strong>
                    </p>
                </div>
            """, unsafe_allow_html=True)
        
        # Detailed results
        col1, col2 = st.columns(2)
        
        with col1:
            if 'model' in results:
                st.subheader("🎓 Trained Model Analysis")
                r = results['model']
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Prediction", "TRUE" if r['prediction'] == 1 else "FALSE")
                    st.metric("True Probability", f"{r['true_prob']*100:.1f}%")
                with col_b:
                    st.metric("Confidence", f"{r['confidence']*100:.1f}%")
                    st.metric("False Probability", f"{r['fake_prob']*100:.1f}%")
                
                with st.expander("🔬 Linguistic Features"):
                    feat = r['features']
                    st.write(f"**Style Indicators:**")
                    st.write(f"• Clickbait Score: {feat['clickbait_score']}")
                    st.write(f"• Exclamations: {feat['exclamation_count']}")
                    st.write(f"• ALL CAPS: {feat['all_caps_ratio']*100:.1f}%")
                    st.write(f"• Absolute Terms: {feat['absolute_count']}")
                    st.write(f"\n**Sentiment:**")
                    st.write(f"• Compound: {feat['sentiment_compound']:.2f}")
                    st.write(f"• Subjectivity: {feat['subjectivity']:.2f}")
        
        with col2:
            if 'ai' in results and results['ai'].get('status') == 'success':
                st.subheader("🤖 Groq AI Real-Time Analysis")
                ai = results['ai']
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("AI Verdict", ai['verdict'])
                with col_b:
                    st.metric("AI Confidence", f"{ai['confidence']*100:.1f}%")
                
                st.caption(f"Model: {ai['model_used']}")
                
                # Show web search status
                if ai.get('web_search_used'):
                    st.success("🌐 Verified using current web information")
                else:
                    st.info("💭 Based on AI's training knowledge only")
                
                st.markdown("**💡 AI Reasoning:**")
                st.info(ai['reasoning'])
                
                if ai['red_flags']:
                    st.markdown("**⚠️ Red Flags Detected:**")
                    for flag in ai['red_flags']:
                        st.warning(f"• {flag}")
            
            elif 'ai' in results:
                st.subheader("🤖 Groq AI Analysis")
                st.error(f"❌ AI Error: {results['ai'].get('message', 'Unknown error')}")
                st.info("💡 Prediction based on trained model only")
        
        # Warnings
        if 'model' in results:
            warnings = []
            feat = results['model']['features']
            
            if feat['clickbait_score'] > 3:
                warnings.append("⚠️ High clickbait score detected")
            if feat['all_caps_ratio'] > 0.2:
                warnings.append("⚠️ Excessive capitalization")
            if feat['absolute_count'] > 2:
                warnings.append("⚠️ Overuse of absolute terms")
            if feat['exclamation_count'] > 3:
                warnings.append("⚠️ Excessive exclamation marks")
            
            if warnings:
                st.markdown("---")
                st.subheader("⚠️ Warning Signs")
                for warning in warnings:
                    st.warning(warning)
    
    elif analyze_button:
        st.warning("⚠️ Please enter a statement to analyze")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666; padding: 1rem;'>
            <p><strong>Powered by DistilBERT + Groq Llama 3.3 70B + Tavily Search</strong></p>
            <p>⚠️ AI predictions are not absolute truth. Always verify important claims through multiple sources.</p>
            <p style='font-size: 0.9rem; margin-top: 0.5rem;'>
                Built with Streamlit | Real-time web search for recent events
            </p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()