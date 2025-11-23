from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash
import os
from database import db, User, EmotionRecord, init_db, generate_accuracy_graph
from emotion_detector import EmotionDetector
import threading

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'  # Change this in production
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///emotions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

# Initialize emotion detector
detector = None
try:
    detector = EmotionDetector()
except Exception as e:
    print(f"Error initializing emotion detector: {e}")

# Ensure database tables exist
with app.app_context():
    db.create_all()

@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        # Check if user already exists
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists.')
            return redirect(url_for('register'))
        
        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email already registered.')
            return redirect(url_for('register'))
        
        # Create new user
        new_user = User(
            username=username,
            email=email,
            password=generate_password_hash(password)
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if not user or not check_password_hash(user.password, password):
            flash('Invalid username or password.')
            return redirect(url_for('login'))
        
        session['user_id'] = user.id
        session['username'] = user.username
        
        return redirect(url_for('dashboard'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    return redirect(url_for('home'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    
    # Get user's emotion records
    records = EmotionRecord.query.filter_by(user_id=user_id).order_by(EmotionRecord.timestamp.desc()).limit(50).all()
    
    # Generate accuracy graph
    graph_path = generate_accuracy_graph(user_id)
    graph_url = graph_path.replace('static/', '') if graph_path else None
    
    return render_template('dashboard.html', records=records, graph_url=graph_url)

@app.route('/start_detection')
def start_detection():
    if 'user_id' not in session or not detector:
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    
    # Function to save emotion data to database
    def save_callback(emotion_results):
        from database import save_emotion_data
        save_emotion_data(user_id, emotion_results)
    
    # Start detection in a separate thread
    detection_thread = threading.Thread(target=detector.start_webcam, args=(save_callback,))
    detection_thread.daemon = True
    detection_thread.start()
    
    flash('Emotion detection started. Press Q in the camera window to stop.')
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    init_db()
    app.run(debug=True)