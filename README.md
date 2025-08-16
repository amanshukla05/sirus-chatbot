# Sirus — AI Chatbot (LSTM + Flask)

## Setup
python -m venv venv
.env\Scripts\activate
pip install -r requirements.txt

## Train
python train_chatbot.py

## Run
python app.py
# then open http://127.0.0.1:5000

If TensorFlow fails to install:
pip uninstall -y tensorflow
pip install tensorflow-cpu
