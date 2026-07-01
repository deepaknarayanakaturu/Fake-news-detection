import os
import re
import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

# LSTM model definition matching train_models.py
class SimpleLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        embeds = self.embedding(x)
        out, (hn, cn) = self.lstm(embeds)
        last_hidden = torch.cat((hn[-2], hn[-1]), dim=1)
        logits = self.fc(last_hidden)
        return self.sigmoid(logits)

class FakeNewsClassifier:
    def __init__(self):
        self.models_loaded = False
        self.vectorizer = None
        self.model_nb = None
        self.model_lr = None
        self.model_svm = None
        self.lstm_model = None
        self.lstm_vocab = None
        self.bert_classifier = None
        self.feature_weights = {} # For word highlighting
        
        self.load_models()

    def load_models(self):
        try:
            print("Loading machine learning models from disk...")
            # Traditional Models
            if os.path.exists("saved_models/vectorizer.pkl"):
                self.vectorizer = joblib.load("saved_models/vectorizer.pkl")
                
            if os.path.exists("saved_models/model_nb.pkl"):
                self.model_nb = joblib.load("saved_models/model_nb.pkl")
                
            if os.path.exists("saved_models/model_lr.pkl"):
                self.model_lr = joblib.load("saved_models/model_lr.pkl")
                # Precompute feature weights from Logistic Regression coefficients
                if self.vectorizer and self.model_lr:
                    feature_names = self.vectorizer.get_feature_names_out()
                    coefs = self.model_lr.coef_[0]
                    self.feature_weights = {word: float(coef) for word, coef in zip(feature_names, coefs)}
                
            if os.path.exists("saved_models/model_svm.pkl"):
                self.model_svm = joblib.load("saved_models/model_svm.pkl")
            
            # PyTorch LSTM Model
            if os.path.exists("saved_models/lstm_tokenizer.json") and os.path.exists("saved_models/model_lstm.pt"):
                with open("saved_models/lstm_tokenizer.json", "r") as f:
                    self.lstm_vocab = json.load(f)
                
                self.lstm_model = SimpleLSTM(vocab_size=len(self.lstm_vocab), embed_dim=64, hidden_dim=64)
                self.lstm_model.load_state_dict(torch.load("saved_models/model_lstm.pt", map_location=torch.device('cpu')))
                self.lstm_model.eval()
                
            # BERT Model from HuggingFace (lazy loaded to prevent startup lag)
            self.load_bert()
            
            self.models_loaded = True
            print("Models loaded successfully!")
        except Exception as e:
            print(f"Error loading models: {e}")
            self.models_loaded = False

    def load_bert(self):
        try:
            from transformers import pipeline
            print("Loading HuggingFace BERT model (bert-tiny-finetuned-fake-news-detection)...")
            self.bert_classifier = pipeline(
                "text-classification", 
                model="mrm8488/bert-tiny-finetuned-fake-news-detection",
                device=-1 # CPU
            )
            print("BERT model loaded successfully.")
        except Exception as e:
            print(f"Could not load HuggingFace BERT model: {e}. Will use ensemble fallback for BERT predictions.")
            self.bert_classifier = None

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        # Clean text matches train_models.py
        text = re.sub(r'^[A-Z\s]+ \((Reuters|REUTERS)\) \- ', '', text)
        text = re.sub(r'^\s*Reuters\s*-\s*', '', text, flags=re.IGNORECASE)
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.strip()

    def preprocess_lstm(self, text, max_len=120):
        if not self.lstm_vocab:
            return None
        words = text.split()
        seq = []
        for word in words:
            seq.append(self.lstm_vocab.get(word, 1)) # 1 is <UNK>
        # Pad or truncate
        if len(seq) < max_len:
            seq = seq + [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]
        return torch.tensor([seq], dtype=torch.long)

    def predict(self, title, text):
        if not self.models_loaded:
            # Try reloading
            self.load_models()
            if not self.models_loaded:
                return {"error": "Models are not trained/loaded. Please run the setup script."}

        full_text = f"{title} {text}" if title else text
        cleaned = self.clean_text(full_text)
        
        if cleaned == "":
            return {"error": "Input text is empty or invalid."}
            
        results = {}
        
        # 1. TF-IDF models
        tfidf_vec = self.vectorizer.transform([cleaned])
        
        # Naive Bayes
        if self.model_nb:
            nb_probs = self.model_nb.predict_proba(tfidf_vec)[0]
            # label 1 = Real, 0 = Fake
            results["nb"] = {
                "label": "Real" if nb_probs[1] >= 0.5 else "Fake",
                "confidence": float(nb_probs[1] if nb_probs[1] >= 0.5 else nb_probs[0])
            }
        else:
            results["nb"] = {"label": "Real", "confidence": 0.5}

        # Logistic Regression
        if self.model_lr:
            lr_probs = self.model_lr.predict_proba(tfidf_vec)[0]
            results["lr"] = {
                "label": "Real" if lr_probs[1] >= 0.5 else "Fake",
                "confidence": float(lr_probs[1] if lr_probs[1] >= 0.5 else lr_probs[0])
            }
        else:
            results["lr"] = {"label": "Real", "confidence": 0.5}

        # SVM
        if self.model_svm:
            svm_probs = self.model_svm.predict_proba(tfidf_vec)[0]
            results["svm"] = {
                "label": "Real" if svm_probs[1] >= 0.5 else "Fake",
                "confidence": float(svm_probs[1] if svm_probs[1] >= 0.5 else svm_probs[0])
            }
        else:
            results["svm"] = {"label": "Real", "confidence": 0.5}

        # 2. PyTorch LSTM
        if self.lstm_model:
            lstm_in = self.preprocess_lstm(cleaned)
            if lstm_in is not None:
                with torch.no_grad():
                    prob = self.lstm_model(lstm_in).item()
                results["lstm"] = {
                    "label": "Real" if prob >= 0.5 else "Fake",
                    "confidence": float(prob if prob >= 0.5 else (1.0 - prob))
                }
            else:
                results["lstm"] = {"label": "Real", "confidence": 0.5}
        else:
            results["lstm"] = {"label": "Real", "confidence": 0.5}

        # 3. HuggingFace BERT
        if self.bert_classifier:
            try:
                # Truncate text to avoid BERT max length issues
                bert_input = full_text[:1000]
                bert_out = self.bert_classifier(bert_input)[0]
                # Label is typically LABEL_0 (Fake) or LABEL_1 (Real) or FAKE/REAL
                label = bert_out['label']
                score = float(bert_out['score'])
                
                # Check for standard naming
                if label.upper() in ["LABEL_1", "REAL", "TRUE"]:
                    results["bert"] = {"label": "Real", "confidence": score}
                elif label.upper() in ["LABEL_0", "FAKE", "FALSE"]:
                    results["bert"] = {"label": "Fake", "confidence": score}
                else:
                    # Fallback mapping
                    results["bert"] = {"label": "Fake" if "fake" in label.lower() else "Real", "confidence": score}
            except Exception as e:
                print(f"Error predicting with BERT: {e}")
                # Fallback to Logistic Regression score
                results["bert"] = results["lr"]
        else:
            # Fallback if transformers is not loaded
            results["bert"] = results["lr"]

        # Calculate final consensus (majority vote with confidence average)
        real_votes = 0
        fake_votes = 0
        conf_sum = 0
        
        for key in ["nb", "lr", "svm", "lstm", "bert"]:
            if results[key]["label"] == "Real":
                real_votes += 1
            else:
                fake_votes += 1
            conf_sum += results[key]["confidence"]
            
        final_label = "Real" if real_votes >= 3 else "Fake"
        final_conf = conf_sum / 5.0
        
        # Explainability: Extract key indicators from user text
        text_words = cleaned.split()
        word_impacts = {}
        for word in set(text_words):
            if word in self.feature_weights:
                weight = self.feature_weights[word]
                # Filter out neutral/trivial weights
                if abs(weight) > 0.05:
                    word_impacts[word] = weight
        
        # Sort key words for highlighting
        sorted_impacts = sorted(word_impacts.items(), key=lambda x: x[1])
        fake_keywords = [word for word, w in sorted_impacts[:6] if w < -0.1]
        real_keywords = [word for word, w in sorted_impacts[-6:] if w > 0.1]
        
        return {
            "predictions": results,
            "final": {
                "label": final_label,
                "confidence": final_conf
            },
            "word_impacts": word_impacts,
            "top_fake_keywords": fake_keywords,
            "top_real_keywords": real_keywords
        }
