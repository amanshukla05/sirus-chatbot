import random, json, numpy as np, pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("chatbot_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl","rb"))
lbl_encoder = pickle.load(open("label_encoder.pkl","rb"))

with open("intents.json", encoding="utf-8") as f:
    data = json.load(f)

MAXLEN = 20
CONFIDENCE_THRESHOLD = 0.60

def chatbot_response(text:str)->str:
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, truncating="post", maxlen=MAXLEN)
    probs = model.predict(padded, verbose=0)[0]
    idx = int(np.argmax(probs))
    prob = float(probs[idx])
    tag = lbl_encoder.inverse_transform([idx])[0]
    if prob < CONFIDENCE_THRESHOLD:
        return "I'm not fully sure I understood that. Could you rephrase?"
    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "I'm not sure I understand."
