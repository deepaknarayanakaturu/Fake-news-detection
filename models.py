from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class PredictionHistory(db.Model):
    __tablename__ = 'prediction_history'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    title = db.Column(db.String(255), nullable=True)
    text = db.Column(db.Text, nullable=False)
    url = db.Column(db.String(512), nullable=True)
    
    # Model individual predictions
    nb_label = db.Column(db.String(10))
    nb_conf = db.Column(db.Float)
    
    lr_label = db.Column(db.String(10))
    lr_conf = db.Column(db.Float)
    
    svm_label = db.Column(db.String(10))
    svm_conf = db.Column(db.Float)
    
    lstm_label = db.Column(db.String(10))
    lstm_conf = db.Column(db.Float)
    
    bert_label = db.Column(db.String(10))
    bert_conf = db.Column(db.Float)
    
    # Combined/Consensus Prediction
    final_label = db.Column(db.String(10), nullable=False)
    final_conf = db.Column(db.Float, nullable=False)
    
    # Keywords extracted (comma-separated list, e.g., "hoax, secret, hidden")
    fake_keywords = db.Column(db.Text, nullable=True)
    
    # User feedback: 'unrated', 'correct', 'incorrect'
    feedback = db.Column(db.String(20), default='unrated')
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title or "Untitled",
            'text': self.text[:200] + "..." if len(self.text) > 200 else self.text,
            'url': self.url,
            'nb_label': self.nb_label,
            'nb_conf': round(self.nb_conf * 100, 1) if self.nb_conf else 0,
            'lr_label': self.lr_label,
            'lr_conf': round(self.lr_conf * 100, 1) if self.lr_conf else 0,
            'svm_label': self.svm_label,
            'svm_conf': round(self.svm_conf * 100, 1) if self.svm_conf else 0,
            'lstm_label': self.lstm_label,
            'lstm_conf': round(self.lstm_conf * 100, 1) if self.lstm_conf else 0,
            'bert_label': self.bert_label,
            'bert_conf': round(self.bert_conf * 100, 1) if self.bert_conf else 0,
            'final_label': self.final_label,
            'final_conf': round(self.final_conf * 100, 1),
            'fake_keywords': self.fake_keywords or "",
            'feedback': self.feedback,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S')
        }
