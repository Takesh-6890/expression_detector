from flask_sqlalchemy import SQLAlchemy
from flask import Flask
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import os

# Initialize Flask app for database setup
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///emotions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)  # In production, use proper password hashing
    email = db.Column(db.String(100), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    emotions = db.relationship('EmotionRecord', backref='user', lazy=True)
    
    def __repr__(self):
        return f"User('{self.username}', '{self.email}')"

class EmotionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    emotion = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"EmotionRecord('{self.emotion}', '{self.confidence}', '{self.timestamp}')"

def init_db():
    with app.app_context():
        db.create_all()
        print("Database initialized.")

def save_emotion_data(user_id, emotion_results):
    with app.app_context():
        for result in emotion_results:
            record = EmotionRecord(
                user_id=user_id,
                emotion=result['emotion'],
                confidence=result['confidence'],
                timestamp=datetime.fromtimestamp(result['timestamp'])
            )
            db.session.add(record)
        db.session.commit()

def get_user_emotion_data(user_id):
    with app.app_context():
        records = EmotionRecord.query.filter_by(user_id=user_id).all()
        return records

def generate_accuracy_graph(user_id, save_path='static/graphs'):
    # Ensure directory exists
    os.makedirs(save_path, exist_ok=True)
    
    records = get_user_emotion_data(user_id)
    
    if not records:
        return None
    
    # Convert to DataFrame for easier analysis
    data = {
        'emotion': [r.emotion for r in records],
        'confidence': [r.confidence for r in records],
        'timestamp': [r.timestamp for r in records]
    }
    df = pd.DataFrame(data)
    
    # Generate graphs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Emotion distribution
    emotion_counts = df['emotion'].value_counts()
    emotion_counts.plot(kind='bar', ax=ax1)
    ax1.set_title('Emotion Distribution')
    ax1.set_ylabel('Count')
    ax1.set_xlabel('Emotion')
    
    # Average confidence by emotion
    avg_confidence = df.groupby('emotion')['confidence'].mean().sort_values(ascending=False)
    avg_confidence.plot(kind='bar', ax=ax2)
    ax2.set_title('Average Confidence by Emotion')
    ax2.set_ylabel('Confidence')
    ax2.set_xlabel('Emotion')
    ax2.set_ylim([0, 1])
    
    # Save figure
    file_path = f"{save_path}/user_{user_id}_analytics.png"
    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()
    
    return file_path