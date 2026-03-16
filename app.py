# ---------- IMPORT ORDER (Windows Safe) ----------
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

try:
    import torch
    from transformers import pipeline
    print("✅ Torch & Transformers imported successfully")
except ImportError as e:
    print(f"⚠️ Import Error: {e}")
    pipeline = None

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
import re
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from google import genai

app = Flask(__name__)

# ---------- GEMINI CONFIG ----------
GEMINI_API_KEY = "AIzaSyAFzSJE65H__th0hEADnCK24czgfLrSDdE" # From test_gemini_key.py
try:
    client = genai.Client(api_key=GEMINI_API_KEY)
    print("✅ Gemini Client Initialized")
except Exception as e:
    print(f"⚠️ Gemini Initialization Error: {e}")
    client = None


# ---------- LOAD DATASET FOR SAFETY PREDICTION ----------
try:
    df_data = pd.read_csv("dataset.csv")
    df_data.columns = [c.strip().lower() for c in df_data.columns]
    print(f"✅ Safety dataset loaded: {len(df_data)} records")
except Exception as e:
    print(f"⚠️ Could not load dataset.csv: {e}")
    df_data = pd.DataFrame()

tourist_locations = {}

# ---------- RAG KNOWLEDGE BASE ----------
tourist_df = pd.DataFrame()
embedding_model = None
embeddings_cache = None

def load_data_and_embed():
    global tourist_df, embedding_model, embeddings_cache
    try:
        print("⏳ Loading Embedding Model...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding Model Loaded")

        tourist_df = pd.read_csv("tourist_info.csv")
        tourist_df['content'] = tourist_df['content'].fillna('').astype(str)
        tourist_df['location'] = tourist_df['location'].fillna('').astype(str)
        tourist_df['category'] = tourist_df['category'].fillna('').astype(str)

        tourist_df['combined_text'] = (
            "Location: " + tourist_df['location'] +
            ", Category: " + tourist_df['category'] +
            ", Details: " + tourist_df['content']
        )

        print(f"✅ Tourist KB loaded: {len(tourist_df)} records")

        embeddings_cache = embedding_model.encode(
            tourist_df['combined_text'].tolist(),
            convert_to_numpy=True
        )

        print("✅ Embeddings Generated")

    except Exception as e:
        print(f"⚠️ RAG Initialization Failed: {e}")

load_data_and_embed()



# ---------- RAG RETRIEVAL ----------
def retrieve_relevant_info_rag(query):
    if tourist_df.empty or embeddings_cache is None:
        return []

    try:
        query_lower = query.lower()
        all_locations = tourist_df['location'].unique()
        
        # Detect categories in query
        categories = ["food", "hotel", "safety", "shopping", "place", "general"]
        detected_categories = [cat for cat in categories if cat in query_lower]
        
        # Detect locations in query
        mentioned_locations = []
        for loc in all_locations:
            if loc.lower() in query_lower:
                mentioned_locations.append(loc)
        
        # Fuzzy matching / Similarity search
        query_embedding = embedding_model.encode([query], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, embeddings_cache)[0]

        top_indices = similarities.argsort()[-15:][::-1] # Larger pool for filtering

        results = []
        for idx in top_indices:
            score = similarities[idx]
            loc_in_row = tourist_df.iloc[idx]['location'].lower()
            cat_in_row = tourist_df.iloc[idx]['category'].lower()
            
            # 1. Location Match (CRITICAL)
            is_loc_match = any(m.lower() == loc_in_row for m in mentioned_locations)
            if is_loc_match:
                score += 0.5
            elif mentioned_locations:
                # Severe penalty for wrong city
                score -= 0.6
            
            # 2. Category Match (CRITICAL)
            is_cat_match = any(c in cat_in_row for c in detected_categories)
            if detected_categories:
                if is_cat_match:
                    score += 0.6 # Big boost for correct category
                else:
                    score -= 0.5 # Big penalty for wrong category (e.g. food query getting hotel row)

            if score > 0.4:
                results.append(tourist_df.iloc[idx]['content'])

        return results[:3] 

    except Exception as e:
        print(f"⚠️ Retrieval Error: {e}")
        return []

# ---------- CHATBOT ----------
def get_chat_response(msg):
    msg_lower = msg.lower().strip()

    if msg_lower in ["hi", "hello", "hey", "vanakkam"]:
        return "Hello! I am your AI Guide for Tamil Nadu. Ask me about places, food, or safety."

    # Bypass strict context requirement for map clicks (which contain "latitude" and "longitude")
    is_map_query = "latitude" in msg_lower and "longitude" in msg_lower
    
    contexts = retrieve_relevant_info_rag(msg)
    context_text = "\n\n".join(contexts)

    # Stricter check: If nothing found but it's clearly a TN city, Gemini should use internal knowledge
    if not contexts:
        if is_map_query:
            context_text = "The user is asking for a safety explanation of a specific coordinate based on predicted safety data. Explain the safety intuitively as an AI guide."
        else:
            context_text = "No direct match in the provided dataset. Please use your built-in knowledge to answer if the query is about a Tamil Nadu district's food, hotels, or safety."

    
    if is_map_query:
        prompt = f"""
        You are a professional AI Tourist Guide for Tamil Nadu. 
        User Question: {msg}

        Instructions:
        1. The user has clicked on a location and received a safety prediction.
        2. Explain clearly and concisely why this location might be considered safe or unsafe based on the reason provided in the User Question.
        3. Provide 2-3 specific, actionable safety precautions a tourist should take in this type of environment.
        4. Be friendly, reassuring, and professional.
        
        Assistant:
        """
    else:
        prompt = f"""
        You are a professional AI Tourist Guide for Tamil Nadu. 
        User Question: {msg}

        Retrieved Context:
        {context_text}

        Instructions:
        1. STRICTURE CATEGORY MATCHING:
           - If the user asks for FOOD, your response MUST focus on food, restaurants, and local dishes mentioned in the context.
           - If the user asks for HOTELS, focused on accommodation.
           - NEVER swap food info for hotel info.
        2. If the 'Retrieved Context' does not match the requested CATEGORY (e.g. user asks for food but context only has hotels), you MUST say: "I have information about the city, but my database doesn't have specific details for [Category] yet."
        3. Be friendly, helpful, and provide high-quality communication.
        4. If it's a general question, use your knowledge about Tamil Nadu.
        
        Assistant:
        """

    try:
        # Check if client is initialized
        if client is None:
             raise Exception("Client not initialized")
             
        response = client.models.generate_content(
            model='gemini-1.5-flash',
            contents=prompt,
        )
        # Verify response has text
        if hasattr(response, 'text') and response.text:
            return response.text
        else:
            return "I'm processing your request, but I couldn't generate a clear answer. How else can I help?"
            
    except Exception as e:
        print(f"⚠️ Gemini Error: {e}")
        
        if is_map_query:
            # Parse the incoming prompt for the system data
            match = re.search(r'predicted this area is (SAFE|UNSAFE) with (\d+)% confidence because of (.*?)\.', msg)
            if match:
                status = match.group(1)
                conf = match.group(2)
                reason = match.group(3)
                
                fallback = f"*(AI Analysis Offline - Leaked API Key)*\n\nBased on the system's spatial data, this area is categorized as **{status}** with a {conf}% confidence rating.\n\n**Primary factor:** {reason}.\n\n"
                
                if status == "SAFE":
                    fallback += "✅ **Safety Advice:** This is generally a secure zone. Standard tourist precautions apply. It is safe for daytime exploration and walking."
                else:
                    fallback += "⚠️ **Warning Advice:** This area carries specific risks. Please maintain high situational awareness, secure your belongings, and avoid isolated spots, especially after dark."
                    
                return fallback

            return "My AI core is currently unavailable due to an API Key Error. Please update your API key in app.py to restore full AI explanations."
             
        # SMART FALLBACK: Category-aware manual filtering
        query_lower = msg.lower()
        categories = ["food", "hotel", "safety", "shopping", "place", "general"]
        target_cats = [c for c in categories if c in query_lower]
        
        all_locations = tourist_df['location'].unique()
        target_locs = [loc for loc in all_locations if loc.lower() in query_lower]
        
        if target_locs:
            # Filter tourist_df directly for better accuracy than the generic contexts list
            mask = tourist_df['location'].str.lower().isin([l.lower() for l in target_locs])
            if target_cats:
                # Prioritize identified categories
                cat_mask = tourist_df['category'].str.lower().str.contains('|'.join(target_cats))
                filtered = tourist_df[mask & cat_mask]
            else:
                filtered = tourist_df[mask]
                
            if not filtered.empty:
                info = "\n\n".join(filtered['content'].tolist()[:2])
                return f"I found this specific information for {', '.join(target_locs)}:\n\n{info}"
            else:
                return f"I see you're asking about {', '.join(target_locs)}, but I don't have matching details for that specific topic yet. Try asking about its famous food or places to visit!"
        
        if contexts:
            return "I found some general info for you:\n\n" + "\n\n".join(contexts[:1])
            
        return "I'm sorry, my AI brain is momentarily disconnected. Please try again in a few seconds."

# ---------- ROUTES ----------
@app.route('/')
def root():
    return render_template('login.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/signup')
def signup_page():
    return render_template('signup.html')

@app.route('/terms')
def terms_page():
    return render_template('terms.html')

@app.route('/user')
def user_page():
    return render_template('user.html')

@app.route('/benefits')
def benefits_page():
    return render_template('benefits.html')

@app.route('/map')
def map_page():
    return render_template('index.html')

@app.route('/ai_guide')
def ai_guide_page():
    return render_template('ai_guide.html')

@app.route('/reload_data')
def reload_data():
    global df_data
    try:
        df_data = pd.read_csv("dataset.csv")
        df_data.columns = [c.strip().lower() for c in df_data.columns]
        return jsonify({"status": "success", "records": len(df_data)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/get_geofences')
def get_geofences():
    # Return the core hotspots/geofences for map visualization
    hotspots = [
        {"lat": 10.9890, "lon": 77.0227, "radius": 800, "label": "Singanallur Lake", "safety": "Unsafe"},
        {"lat": 10.9816, "lon": 76.9547, "radius": 700, "label": "Ukkadam Lake", "safety": "Unsafe"},
        {"lat": 10.9997, "lon": 76.9744, "radius": 600, "label": "Valankulam Lake", "safety": "Unsafe"},
        {"lat": 10.9333, "lon": 76.9667, "radius": 800, "label": "Kurichi Lake", "safety": "Unsafe"},
        {"lat": 11.025,  "lon": 77.010,  "radius": 300, "label": "Avinashi Road", "safety": "Unsafe"},
        {"lat": 11.010,  "lon": 76.940,  "radius": 300, "label": "Mettupalayam Road", "safety": "Unsafe"},
        {"lat": 11.018,  "lon": 76.979,  "radius": 300, "label": "Trichy Road", "safety": "Unsafe"},
        {"lat": 11.018,  "lon": 76.968,  "radius": 500, "label": "Gandhipuram Market", "safety": "Unsafe"},
        {"lat": 11.078,  "lon": 77.005,  "radius": 700, "label": "Saravanampatti - Unsafe/Crowded Zone", "safety": "Unsafe"},
        {"lat": 11.015,  "lon": 76.985,  "radius": 1200,"label": "Race Course", "safety": "Safe"},
        {"lat": 11.040,  "lon": 76.940,  "radius": 1200,"label": "Sai Baba Colony", "safety": "Safe"},
        {"lat": 11.060,  "lon": 76.990,  "radius": 800, "label": "Saravanampatti Green Zone", "safety": "Safe"}
    ]
    return jsonify(hotspots)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    msg = data.get("message", "")
    response = get_chat_response(msg)
    return jsonify({"response": response})

# ---------- LOCATION UPDATE ----------
@app.route('/update_location', methods=['POST'])
def update_location():
    data = request.get_json()
    uid = data.get("uid")
    lat = data.get("lat")
    lon = data.get("lon")

    if uid and lat and lon:
        tourist_locations[uid] = {
            "lat": float(lat),
            "lon": float(lon),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return jsonify({"status": "success"})

    return jsonify({"status": "error"}), 400

@app.route('/get_locations')
def get_locations():
    return jsonify(tourist_locations)

# ---------- SAFETY PREDICTION ----------
def get_advanced_metrics(lat, lon):
    if df_data.empty:
        return "UNKNOWN", 0, "No data available"

    # Vectorized distance calculation
    df_data['dist'] = np.sqrt(
        (df_data['latitude'] - lat)**2 +
        (df_data['longitude'] - lon)**2
    )

    # Get closest point
    df_sorted = df_data.sort_values('dist')
    closest = df_sorted.iloc[0]
    
    # GEOFENCING LOGIC: If closer than ~300m (0.003 deg) to an Unsafe point, it's unsafe.
    # If closer to a SAFE point, it's safe.
    if closest['dist'] < 0.003:
        status = closest['safety'].upper()
        reason = closest['reason'] if 'reason' in closest else "Area Insight"
        confidence = 98
    else:
        # KNN check for more distant points (K=5)
        nearby = df_sorted.head(5)
        unsafe_count = nearby['safety'].astype(str).str.upper().str.contains('UNSAFE').sum()
        
        # If majority are unsafe, mark as unsafe
        if unsafe_count >= 3:
            status = "UNSAFE"
            confidence = int((unsafe_count / 5) * 100)
            reason = nearby[nearby['safety'].astype(str).str.upper().str.contains('UNSAFE')].iloc[0]['reason']
        else:
            status = "SAFE"
            confidence = int(((5 - unsafe_count) / 5) * 100)
            reason = "Safe Residential/Transit Area"

    return status, confidence, reason

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    lat = float(data.get("latitude"))
    lon = float(data.get("longitude"))

    status, confidence, reason = get_advanced_metrics(lat, lon)

    current_hour = datetime.now().hour
    time_of_day = "Daytime" if 6 <= current_hour < 18 else "Night"

    # Generate rule-based explanation
    explanation = generate_safety_advice(status, confidence, time_of_day, reason)

    return jsonify({
        "result": status,
        "confidence": confidence,
        "time_of_day": time_of_day,
        "explanation": explanation,
        "reason": reason
    })

def generate_safety_advice(status, confidence, time_of_day, reason):
    advice = ""
    prefix = f"[{reason}] " if reason != "Standard safe zone" else ""
    
    if status == "SAFE":
        if time_of_day == "Daytime":
            advice = f"{prefix}The area is predicted to be SAFE ({confidence}% confidence). It is a good time to explore."
        else:
            advice = f"{prefix}The area is currently SAFE ({confidence}% confidence), but since it is Night, stick to well-lit areas."
    elif status == "UNSAFE":
        if "Water" in reason or "Lake" in reason or "River" in reason:
            advice = f"🚨 WATER ALERT: You are in a potential drowning zone ({reason}). Stay away from the edge!"
        elif "Road" in reason or "Traffic" in reason or "Bypass" in reason:
            advice = f"⚠️ ROAD SAFETY ALERT: High traffic area ({reason}). Watch for fast vehicles and accidents."
        elif "Crowded" in reason or "Congested" in reason or "Crowd" in reason:
            advice = f"👥 CROWD ALERT: Extremely crowded area ({reason}). Watch out for pickpockets and stay close to your group."
        else:
            advice = f"🚨 ALERT: This area is marked as UNSAFE ({reason}). Confidence: {confidence}%. Please exercise extreme caution."
            
        if time_of_day == "Night":
            advice += " Especially dangerous after dark."
    else:
        advice = "Insufficient data. Please exercise caution."

    return advice

# ---------- RUN ----------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')