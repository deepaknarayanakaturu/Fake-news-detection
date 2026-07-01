import os
import re
import json
from datetime import datetime, timedelta, timezone
from collections import Counter
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template

from models import db, PredictionHistory
from ml_model import FakeNewsClassifier

app = Flask(__name__)

# Configure SQLite Database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

# Initialize Classifier
classifier = FakeNewsClassifier()

# Helper: Scrape article from URL
def scrape_article(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36'
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Extract title
        title = ""
        title_tag = soup.find('h1')
        if title_tag:
            title = title_tag.get_text().strip()
        else:
            meta_title = soup.find('meta', property='og:title')
            if meta_title:
                title = meta_title.get('content', '').strip()
                
        # Extract text body
        paragraphs = []
        # Look for article container first to avoid sidebar/footer boilerplate
        article_tag = soup.find('article') or soup.find('main')
        if article_tag:
            p_tags = article_tag.find_all('p')
        else:
            p_tags = soup.find_all('p')
            
        for p in p_tags:
            text = p.get_text().strip()
            # Filter out short fragments (like copyright or menus)
            if len(text.split()) > 6:
                paragraphs.append(text)
                
        body_text = "\n\n".join(paragraphs)
        
        # Clean up title if none found
        if not title:
            title = "Scraped Article"
            
        return title, body_text
    except Exception as e:
        raise Exception(f"Failed to fetch or parse URL: {str(e)}")

# Ensure Database Tables are Created
with app.app_context():
    db.create_all()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    
    url = data.get('url', '').strip()
    title = data.get('title', '').strip()
    text = data.get('text', '').strip()
    
    scraped_url = None
    
    # URL Input Mode
    if url:
        scraped_url = url
        try:
            title, text = scrape_article(url)
            if not text:
                return jsonify({"error": "Failed to extract readable content from URL."}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 400
            
    # Validation
    if not text:
        return jsonify({"error": "Please provide either article text or a valid URL."}), 400
        
    # Inference
    prediction_result = classifier.predict(title, text)
    if "error" in prediction_result:
        return jsonify({"error": prediction_result["error"]}), 500
        
    # Log to Database
    preds = prediction_result["predictions"]
    final = prediction_result["final"]
    fake_kw_str = ", ".join(prediction_result["top_fake_keywords"])
    
    record = PredictionHistory(
        title=title,
        text=text,
        url=scraped_url,
        nb_label=preds["nb"]["label"],
        nb_conf=preds["nb"]["confidence"],
        lr_label=preds["lr"]["label"],
        lr_conf=preds["lr"]["confidence"],
        svm_label=preds["svm"]["label"],
        svm_conf=preds["svm"]["confidence"],
        lstm_label=preds["lstm"]["label"],
        lstm_conf=preds["lstm"]["confidence"],
        bert_label=preds["bert"]["label"],
        bert_conf=preds["bert"]["confidence"],
        final_label=final["label"],
        final_conf=final["confidence"],
        fake_keywords=fake_kw_str,
        feedback='unrated'
    )
    
    try:
        db.session.add(record)
        db.session.commit()
        prediction_id = record.id
    except Exception as e:
        db.session.rollback()
        print(f"Database logging error: {e}")
        prediction_id = None
        
    # Response
    return jsonify({
        "id": prediction_id,
        "title": title,
        "text": text,
        "url": scraped_url,
        "predictions": preds,
        "final": {
            "label": final["label"],
            "confidence": round(final["confidence"] * 100, 1)
        },
        "word_impacts": prediction_result["word_impacts"],
        "top_fake_keywords": prediction_result["top_fake_keywords"],
        "top_real_keywords": prediction_result["top_real_keywords"]
    })

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json() or {}
    pred_id = data.get('id')
    rating = data.get('rating') # 'correct' or 'incorrect'
    
    if not pred_id or rating not in ['correct', 'incorrect']:
        return jsonify({"error": "Invalid request parameters."}), 400
        
    record = db.session.get(PredictionHistory, pred_id)
    if not record:
        return jsonify({"error": "Prediction record not found."}), 404
        
    try:
        record.feedback = rating
        db.session.commit()
        return jsonify({"success": True, "feedback": rating})
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": f"Database error: {str(e)}"}), 500

@app.route('/history', methods=['GET'])
def history():
    records = PredictionHistory.query.order_by(PredictionHistory.created_at.desc()).limit(50).all()
    return jsonify([r.to_dict() for r in records])

@app.route('/history/clear', methods=['POST'])
def clear_history():
    try:
        db.session.query(PredictionHistory).delete()
        db.session.commit()
        return jsonify({"success": True})
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500

@app.route('/analytics', methods=['GET'])
def analytics():
    # 1. Total predictions
    total = PredictionHistory.query.count()
    
    # 2. Real vs Fake ratio
    real_count = PredictionHistory.query.filter_by(final_label='Real').count()
    fake_count = PredictionHistory.query.filter_by(final_label='Fake').count()
    
    # 3. Feedback statistics
    correct = PredictionHistory.query.filter_by(feedback='correct').count()
    incorrect = PredictionHistory.query.filter_by(feedback='incorrect').count()
    unrated = PredictionHistory.query.filter_by(feedback='unrated').count()
    
    # 4. Most common fake keywords
    fake_records = PredictionHistory.query.filter(
        PredictionHistory.final_label == 'Fake',
        PredictionHistory.fake_keywords != None,
        PredictionHistory.fake_keywords != ''
    ).all()
    
    keyword_counter = Counter()
    for rec in fake_records:
        kws = [k.strip() for k in rec.fake_keywords.split(',') if k.strip()]
        keyword_counter.update(kws)
        
    top_keywords = [{"keyword": kw, "count": count} for kw, count in keyword_counter.most_common(8)]
    
    # 5. Prediction activity (last 7 days)
    activity = []
    today = datetime.now(timezone.utc).date()
    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        day_start = datetime.combine(day, datetime.min.time())
        day_end = datetime.combine(day, datetime.max.time())
        
        count = PredictionHistory.query.filter(
            PredictionHistory.created_at >= day_start,
            PredictionHistory.created_at <= day_end
        ).count()
        
        activity.append({
            "date": day.strftime('%b %d'),
            "count": count
        })
        
    # 6. Read model comparison metrics from json file
    model_metrics = {}
    metrics_path = "saved_models/model_metrics.json"
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                model_metrics = json.load(f)
        except Exception as e:
            print(f"Error reading metrics JSON: {e}")
            
    return jsonify({
        "total": total,
        "ratio": {
            "real": real_count,
            "fake": fake_count
        },
        "feedback": {
            "correct": correct,
            "incorrect": incorrect,
            "unrated": unrated
        },
        "top_keywords": top_keywords,
        "activity": activity,
        "model_metrics": model_metrics
    })

if __name__ == '__main__':
    # Bind to 0.0.0.0 for potential container accessibility
    app.run(host='0.0.0.0', port=5000, debug=True)
