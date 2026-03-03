
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# --- Step 1: Load Trained Model ---
model = joblib.load("pantun_emotion_model.pkl")

# --- Step 2: Load Pantun Dataset ---
df = pd.read_excel("pantun_data.xlsx")  # Must match your training data format
pantun_list = df['pantun'].dropna().tolist()

# --- Step 3: Define Emoji Mapping ---
emotion_emojis = {
    "Gembira": "😄",
    "Sedih": "😢",
    "Marah": "😠"
}

# --- Step 4: Predict Emotion using Trained Model ---
def detect_emotion(pantun_text):
    predicted = model.predict([pantun_text])[0]
    emoji = emotion_emojis.get(predicted, "")
    return predicted, emoji

# --- Step 5: Recommend Pantun with the Same Predicted Emotion ---
def recommend_pantun(emotion_detected):
    recommendations = []

    for text in pantun_list:
        predicted = model.predict([text])[0]
        if predicted == emotion_detected:
            recommendations.append(text)

    if not recommendations:
        recommendations.append("Tiada pantun sesuai ditemui untuk emosi ini.")

    return recommendations[:10]

# --- Step 6: Flask Route ---
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        user_pantun = request.form['pantun']
        detected_emotion, emoji = detect_emotion(user_pantun)
        recommendations = recommend_pantun(detected_emotion)

        return render_template('result.html', 
                               user_pantun=user_pantun,
                               emotion=detected_emotion, 
                               recommendations=recommendations,
                               emoji=emoji)

    return render_template('FrontPage.html')

# --- Run Flask App ---
if __name__ == "__main__":
    app.run(debug=True)
