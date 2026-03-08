"""
AI-Based Smart Crop Advisory System
====================================
A comprehensive agricultural decision support system using Machine Learning.

Features:
- Crop Recommendation using Random Forest
- Soil Classification using K-Means Clustering
- Rule-based Analysis using Decision Tree
- Weather Forecasting for Irrigation
- CNN Conceptual Model for Disease Detection
- Local SQLite Database Persistence

Author: AI Crop Advisory Team
Version: 1.0
"""

import os
import sys
import sqlite3
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding for Unicode characters
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================================
# LIBRARY IMPORTS WITH GRACEFUL FALLBACKS
# ============================================================================

try:
    import pandas as pd
    import numpy as np
    PANDAS_AVAILABLE = True
except ImportError:
    print("[WARNING] pandas/numpy not available. Install with: pip install pandas numpy")
    PANDAS_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    print("[WARNING] scikit-learn not available. Install with: pip install scikit-learn")
    SKLEARN_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except Exception:
    print("[WARNING] matplotlib/seaborn not available. Plotting disabled.")
    PLOTTING_AVAILABLE = False

try:
    import kagglehub
    KAGGLE_AVAILABLE = True
except ImportError:
    print("[INFO] kagglehub not available. Using sample dataset.")
    KAGGLE_AVAILABLE = False

# Check for TensorFlow (CNN - optional)
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

# ============================================================================
# DATABASE MODULE - SQLite Persistence
# ============================================================================

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crop_advisory.db')

def init_database():
    """Initialize SQLite database with required tables."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            district TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Soil data table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS soil_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            district TEXT,
            nitrogen REAL,
            phosphorus REAL,
            potassium REAL,
            temperature REAL,
            humidity REAL,
            ph REAL,
            rainfall REAL,
            recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    
    # Recommendations table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            soil_data_id INTEGER,
            district TEXT,
            recommended_crop TEXT,
            confidence_score REAL,
            soil_category TEXT,
            advisory TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (soil_data_id) REFERENCES soil_data(id)
        )
    ''')
    
    # Weather forecasts table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS weather_forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT,
            forecast_date DATE,
            temperature REAL,
            rainfall REAL,
            humidity REAL,
            irrigation_alert TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print("[✓] Database initialized successfully!")
    return True

def save_soil_data(district, n, p, k, temp, humidity, ph, rainfall):
    """Save soil data to database and return the record ID."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO soil_data (district, nitrogen, phosphorus, potassium, 
                               temperature, humidity, ph, rainfall)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (district, n, p, k, temp, humidity, ph, rainfall))
    
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id

def save_recommendation(soil_data_id, district, crop, confidence, soil_category, advisory):
    """Save crop recommendation to database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO recommendations (soil_data_id, district, recommended_crop, 
                                     confidence_score, soil_category, advisory)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (soil_data_id, district, crop, confidence, soil_category, advisory))
    
    conn.commit()
    conn.close()

def get_recommendation_history(limit=10):
    """Retrieve past recommendations from database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT r.id, r.district, r.recommended_crop, r.confidence_score, 
               r.soil_category, r.created_at, s.nitrogen, s.phosphorus, 
               s.potassium, s.ph
        FROM recommendations r
        LEFT JOIN soil_data s ON r.soil_data_id = s.id
        ORDER BY r.created_at DESC
        LIMIT ?
    ''', (limit,))
    
    records = cursor.fetchall()
    conn.close()
    return records

def save_weather_forecast(district, forecasts):
    """Save weather forecast data to database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    for forecast in forecasts:
        cursor.execute('''
            INSERT INTO weather_forecasts (district, forecast_date, temperature, 
                                           rainfall, humidity, irrigation_alert)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (district, forecast['date'], forecast['temperature'], 
              forecast['rainfall'], forecast['humidity'], forecast['alert']))
    
    conn.commit()
    conn.close()

# ============================================================================
# DATA LOADING & PREPROCESSING MODULE
# ============================================================================

def get_sample_dataset():
    """Return a sample dataset if Kaggle dataset is unavailable."""
    np.random.seed(42)
    n_samples = 500
    
    crops = ['rice', 'wheat', 'maize', 'chickpea', 'kidneybeans', 
             'pigeonpeas', 'mothbeans', 'mungbean', 'blackgram', 
             'lentil', 'pomegranate', 'banana', 'mango', 'grapes',
             'watermelon', 'muskmelon', 'apple', 'orange', 'papaya',
             'coconut', 'cotton', 'jute', 'coffee']
    
    data = {
        'N': np.random.randint(0, 140, n_samples),
        'P': np.random.randint(5, 145, n_samples),
        'K': np.random.randint(5, 205, n_samples),
        'temperature': np.random.uniform(10, 45, n_samples),
        'humidity': np.random.uniform(14, 100, n_samples),
        'ph': np.random.uniform(3.5, 9.5, n_samples),
        'rainfall': np.random.uniform(20, 300, n_samples),
        'label': np.random.choice(crops, n_samples)
    }
    
    return pd.DataFrame(data)

def load_crop_dataset():
    """Load crop recommendation dataset from local CSV, Kaggle, or use sample data."""
    global KAGGLE_AVAILABLE
    
    # First try to load local CSV file
    local_csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Crop_recommendation.csv')
    if os.path.exists(local_csv_path):
        try:
            df = pd.read_csv(local_csv_path)
            print(f"[OK] Loaded local dataset: {len(df)} records from Crop_recommendation.csv")
            return df
        except Exception as e:
            print(f"[WARNING] Could not load local CSV: {e}")
    
    if KAGGLE_AVAILABLE:
        try:
            print("[INFO] Attempting to download Kaggle dataset...")
            path = kagglehub.dataset_download("madhuraatmarambhagat/crop-recommendation-dataset")
            
            # Find CSV file in the downloaded path
            csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
            if csv_files:
                df = pd.read_csv(os.path.join(path, csv_files[0]))
                print(f"[OK] Loaded Kaggle dataset: {len(df)} records")
                return df
            else:
                print("[WARNING] No CSV found in Kaggle download. Using sample data.")
        except Exception as e:
            print(f"[WARNING] Kaggle download failed: {e}")
            print("[INFO] Using sample dataset instead.")
    
    # Fallback to sample dataset
    df = get_sample_dataset()
    print(f"[OK] Loaded sample dataset: {len(df)} records")
    return df

def preprocess_data(df):
    """Preprocess the dataset for ML models."""
    # Make a copy
    df = df.copy()
    
    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()
    
    # Ensure required columns exist
    required_cols = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
    if not all(col in df.columns for col in required_cols):
        # Try alternative column names
        col_mapping = {
            'nitrogen': 'n',
            'phosphorus': 'p', 
            'potassium': 'k',
            'temp': 'temperature',
            'hum': 'humidity',
            'crop': 'label'
        }
        df.rename(columns=col_mapping, inplace=True)
    
    return df

def prepare_features(df):
    """Prepare feature matrix and target variable."""
    feature_cols = ['n', 'p', 'k', 'temperature', 'humidity', 'ph', 'rainfall']
    
    X = df[feature_cols].values
    y = df['label'].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    return X, X_scaled, y, y_encoded, scaler, label_encoder, feature_cols

# ============================================================================
# MACHINE LEARNING MODELS MODULE
# ============================================================================

class CropAdvisoryModels:
    """Container class for all ML models."""
    
    def __init__(self):
        self.rf_model = None
        self.dt_model = None
        self.kmeans_model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_cols = None
        self.is_trained = False
        self.df = None
        
    def train_all_models(self, df):
        """Train all ML models on the dataset."""
        self.df = df
        print("\n" + "="*60)
        print("           TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        # Prepare features
        X, X_scaled, y, y_encoded, self.scaler, self.label_encoder, self.feature_cols = prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42
        )
        
        # 1. Train Random Forest
        print("\n[1/3] Training Random Forest Classifier...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X_train, y_train)
        rf_accuracy = accuracy_score(y_test, self.rf_model.predict(X_test))
        print(f"      ✓ Accuracy: {rf_accuracy*100:.2f}%")
        
        # 2. Train Decision Tree
        print("\n[2/3] Training Decision Tree Classifier...")
        self.dt_model = DecisionTreeClassifier(
            max_depth=8,
            random_state=42
        )
        self.dt_model.fit(X_train, y_train)
        dt_accuracy = accuracy_score(y_test, self.dt_model.predict(X_test))
        print(f"      ✓ Accuracy: {dt_accuracy*100:.2f}%")
        
        # 3. Train K-Means for soil classification
        print("\n[3/3] Training K-Means Clustering (Soil Classification)...")
        # Use NPK values for soil clustering
        X_soil = df[['n', 'p', 'k']].values
        X_soil_scaled = StandardScaler().fit_transform(X_soil)
        
        self.kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
        self.kmeans_model.fit(X_soil_scaled)
        print("      ✓ Clusters: Low Fertility, Medium Fertility, High Fertility")
        
        self.is_trained = True
        print("\n" + "="*60)
        print("         [✓] ALL MODELS TRAINED SUCCESSFULLY!")
        print("="*60)
        
        return rf_accuracy, dt_accuracy
    
    def predict_crop(self, n, p, k, temperature, humidity, ph, rainfall):
        """Predict the best crop for given conditions."""
        if not self.is_trained:
            return None, 0
        
        # Prepare input
        input_data = np.array([[n, p, k, temperature, humidity, ph, rainfall]])
        input_scaled = self.scaler.transform(input_data)
        
        # Get prediction and probability
        prediction = self.rf_model.predict(input_scaled)[0]
        probabilities = self.rf_model.predict_proba(input_scaled)[0]
        confidence = max(probabilities) * 100
        
        # Decode the label
        crop = self.label_encoder.inverse_transform([prediction])[0]
        
        return crop, confidence
    
    def classify_soil(self, n, p, k):
        """Classify soil based on nutrient levels using K-Means."""
        if not self.is_trained:
            return "Unknown", -1
        
        # Calculate average nutrient value for simple classification
        avg_nutrient = (n + p + k) / 3
        
        # Scale input
        input_data = np.array([[n, p, k]])
        scaler = StandardScaler()
        scaler.fit(self.df[['n', 'p', 'k']].values)
        input_scaled = scaler.transform(input_data)
        
        # Predict cluster
        cluster = self.kmeans_model.predict(input_scaled)[0]
        
        # Map cluster to fertility level based on centroid values
        centroids = self.kmeans_model.cluster_centers_
        centroid_sums = [sum(c) for c in centroids]
        sorted_indices = np.argsort(centroid_sums)
        
        fertility_map = {
            sorted_indices[0]: "Low Fertility",
            sorted_indices[1]: "Medium Fertility", 
            sorted_indices[2]: "High Fertility"
        }
        
        return fertility_map.get(cluster, "Medium Fertility"), cluster
    
    def get_decision_rules(self, n, p, k, temperature, humidity, ph, rainfall):
        """Get decision tree rules for the prediction."""
        if not self.is_trained:
            return "Model not trained"
        
        rules = []
        
        # Analyze based on feature importance
        importances = dict(zip(self.feature_cols, self.dt_model.feature_importances_))
        sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        
        rules.append("Decision Analysis (Most Important Factors):")
        for feat, imp in sorted_features[:3]:
            value = locals().get(feat, "N/A")
            rules.append(f"  • {feat.upper()}: {value:.1f} (importance: {imp*100:.1f}%)")
        
        return "\n".join(rules)

def cnn_conceptual_explanation():
    """
    Provide conceptual explanation of CNN for plant disease detection.
    Executes if TensorFlow is available, otherwise prints architecture.
    """
    print("\n" + "="*60)
    print("    CNN FOR PLANT DISEASE DETECTION (Conceptual)")
    print("="*60)
    
    architecture = """
    ┌─────────────────────────────────────────────────────────────┐
    │           CNN ARCHITECTURE FOR DISEASE DETECTION           │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  INPUT LAYER                                                │
    │  └── Image: 224 x 224 x 3 (RGB Leaf Image)                 │
    │                                                             │
    │  CONVOLUTIONAL BLOCK 1                                      │
    │  ├── Conv2D: 32 filters, 3x3 kernel, ReLU                  │
    │  ├── MaxPooling2D: 2x2                                      │
    │  └── Output: 112 x 112 x 32                                │
    │                                                             │
    │  CONVOLUTIONAL BLOCK 2                                      │
    │  ├── Conv2D: 64 filters, 3x3 kernel, ReLU                  │
    │  ├── MaxPooling2D: 2x2                                      │
    │  └── Output: 56 x 56 x 64                                  │
    │                                                             │
    │  CONVOLUTIONAL BLOCK 3                                      │
    │  ├── Conv2D: 128 filters, 3x3 kernel, ReLU                 │
    │  ├── MaxPooling2D: 2x2                                      │
    │  └── Output: 28 x 28 x 128                                 │
    │                                                             │
    │  FLATTEN LAYER                                              │
    │  └── Output: 100,352 neurons                               │
    │                                                             │
    │  DENSE LAYERS                                               │
    │  ├── Dense: 256 neurons, ReLU, Dropout(0.5)                │
    │  └── Dense: 128 neurons, ReLU, Dropout(0.3)                │
    │                                                             │
    │  OUTPUT LAYER                                               │
    │  └── Dense: N classes (Softmax) - Disease Categories       │
    │                                                             │
    │  DISEASES DETECTED:                                         │
    │  • Bacterial Blight    • Leaf Rust                         │
    │  • Powdery Mildew      • Leaf Spot                         │
    │  • Healthy Leaf        • Nutrient Deficiency               │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """
    print(architecture)
    
    if TENSORFLOW_AVAILABLE:
        print("\n[✓] TensorFlow is available. Building conceptual model...")
        try:
            model = tf.keras.Sequential([
                tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(256, activation='relu'),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(6, activation='softmax')
            ])
            model.summary()
            print("\n[✓] CNN model architecture created successfully!")
        except Exception as e:
            print(f"[!] Could not build model: {e}")
    else:
        print("\n[INFO] TensorFlow not installed. Install with: pip install tensorflow")
        print("[INFO] The above architecture shows the conceptual CNN design.")
    
    print("\n" + "="*60)

def time_series_forecast(historical_data=None, days=7):
    """
    Perform time series forecasting for weather-based irrigation scheduling.
    Uses moving average for simplicity.
    """
    print("\n" + "="*60)
    print("       WEATHER FORECAST & IRRIGATION SCHEDULING")
    print("="*60)
    
    # Generate sample historical weather data if not provided
    if historical_data is None:
        np.random.seed(42)
        dates = [datetime.now() - timedelta(days=i) for i in range(30, 0, -1)]
        historical_data = {
            'date': dates,
            'temperature': 25 + 5 * np.sin(np.linspace(0, 2*np.pi, 30)) + np.random.normal(0, 2, 30),
            'rainfall': np.maximum(0, 10 + 15 * np.random.normal(0, 1, 30)),
            'humidity': 60 + 10 * np.sin(np.linspace(0, 2*np.pi, 30)) + np.random.normal(0, 5, 30)
        }
        df_weather = pd.DataFrame(historical_data)
    else:
        df_weather = pd.DataFrame(historical_data)
    
    # Calculate moving averages
    window = 7
    df_weather['temp_ma'] = df_weather['temperature'].rolling(window=window).mean()
    df_weather['rain_ma'] = df_weather['rainfall'].rolling(window=window).mean()
    df_weather['humidity_ma'] = df_weather['humidity'].rolling(window=window).mean()
    
    # Forecast next days using last moving average + trend
    forecasts = []
    last_temp = df_weather['temp_ma'].iloc[-1]
    last_rain = df_weather['rain_ma'].iloc[-1]
    last_humidity = df_weather['humidity_ma'].iloc[-1]
    
    # Calculate trends
    temp_trend = (df_weather['temperature'].iloc[-1] - df_weather['temperature'].iloc[-7]) / 7
    rain_trend = (df_weather['rainfall'].iloc[-1] - df_weather['rainfall'].iloc[-7]) / 7
    
    print(f"\n{'Date':<15} {'Temp (°C)':<12} {'Rainfall (mm)':<15} {'Humidity (%)':<12} {'Irrigation Alert'}")
    print("-" * 70)
    
    for i in range(1, days + 1):
        forecast_date = datetime.now() + timedelta(days=i)
        
        # Simple forecast using MA + trend
        temp_forecast = last_temp + temp_trend * i + np.random.normal(0, 1)
        rain_forecast = max(0, last_rain + rain_trend * i + np.random.normal(0, 2))
        humidity_forecast = min(100, max(0, last_humidity + np.random.normal(0, 3)))
        
        # Determine irrigation alert
        if rain_forecast > 20:
            alert = "🌧️ No irrigation needed"
        elif rain_forecast > 10:
            alert = "💧 Light irrigation"
        elif rain_forecast > 5:
            alert = "💧💧 Moderate irrigation"
        else:
            alert = "💧💧💧 Heavy irrigation needed"
        
        forecast = {
            'date': forecast_date.strftime('%Y-%m-%d'),
            'temperature': round(temp_forecast, 1),
            'rainfall': round(rain_forecast, 1),
            'humidity': round(humidity_forecast, 1),
            'alert': alert
        }
        forecasts.append(forecast)
        
        print(f"{forecast['date']:<15} {forecast['temperature']:<12} {forecast['rainfall']:<15} {forecast['humidity']:<12} {alert}")
    
    print("\n" + "="*60)
    
    return forecasts

# ============================================================================
# CROP RECOMMENDATION MODULE
# ============================================================================

def recommend_crop(models, n, p, k, temperature, humidity, ph, rainfall):
    """Generate comprehensive crop recommendation."""
    # Get crop prediction
    crop, confidence = models.predict_crop(n, p, k, temperature, humidity, ph, rainfall)
    
    # Get soil classification
    soil_category, cluster = models.classify_soil(n, p, k)
    
    # Get decision rules
    rules = models.get_decision_rules(n, p, k, temperature, humidity, ph, rainfall)
    
    return {
        'crop': crop,
        'confidence': confidence,
        'soil_category': soil_category,
        'rules': rules
    }

# ============================================================================
# ADVISORY GENERATION MODULE
# ============================================================================

def generate_crop_advisory(crop, confidence):
    """Generate crop-specific advisory."""
    crop_info = {
        'rice': {
            'water': 'High water requirement (1200-1800mm)',
            'season': 'Kharif (June-November)',
            'tips': 'Requires standing water, transplant seedlings at 20-25 days'
        },
        'wheat': {
            'water': 'Moderate water (450-650mm)',
            'season': 'Rabi (November-April)',
            'tips': 'Irrigate at crown root, tillering, and grain filling stages'
        },
        'maize': {
            'water': 'Moderate water (500-800mm)',
            'season': 'Kharif/Spring',
            'tips': 'Critical irrigation at tasseling and silking stages'
        },
        'cotton': {
            'water': 'Moderate water (700-1300mm)',
            'season': 'Kharif',
            'tips': 'Avoid water stress during flowering and boll development'
        },
        'chickpea': {
            'water': 'Low water (300-400mm)',
            'season': 'Rabi',
            'tips': 'Pre-sowing irrigation important, avoid waterlogging'
        }
    }
    
    # Default info for crops not in dictionary
    default_info = {
        'water': 'Moderate water requirement',
        'season': 'Consult local agricultural office',
        'tips': 'Follow recommended practices for your region'
    }
    
    info = crop_info.get(crop.lower(), default_info)
    
    advisory = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    CROP RECOMMENDATION                           ║
╠══════════════════════════════════════════════════════════════════╣
║  Recommended Crop: {crop.upper():<45}║
║  Confidence Score: {confidence:.1f}%{' '*(42-len(f'{confidence:.1f}%'))}║
╠══════════════════════════════════════════════════════════════════╣
║  Water Requirement: {info['water']:<44}║
║  Best Season: {info['season']:<50}║
║  Growing Tips: {info['tips'][:48]:<49}║
╚══════════════════════════════════════════════════════════════════╝
"""
    return advisory

def generate_soil_advisory(n, p, k, soil_category):
    """Generate soil improvement suggestions."""
    suggestions = []
    
    # Nitrogen analysis
    if n < 30:
        suggestions.append("⚠️ LOW NITROGEN: Apply urea or ammonium sulfate (50-60 kg/ha)")
    elif n > 100:
        suggestions.append("ℹ️ HIGH NITROGEN: Reduce nitrogen fertilizer to prevent leaf burn")
    else:
        suggestions.append("✓ NITROGEN: Optimal levels. Maintain with organic matter")
    
    # Phosphorus analysis
    if p < 20:
        suggestions.append("⚠️ LOW PHOSPHORUS: Apply DAP or Single Super Phosphate (40-50 kg/ha)")
    elif p > 100:
        suggestions.append("ℹ️ HIGH PHOSPHORUS: Skip phosphatic fertilizers this season")
    else:
        suggestions.append("✓ PHOSPHORUS: Good levels. Apply maintenance dose")
    
    # Potassium analysis
    if k < 30:
        suggestions.append("⚠️ LOW POTASSIUM: Apply Muriate of Potash (30-40 kg/ha)")
    elif k > 150:
        suggestions.append("ℹ️ HIGH POTASSIUM: No additional potash needed")
    else:
        suggestions.append("✓ POTASSIUM: Adequate levels for most crops")
    
    advisory = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    SOIL ANALYSIS REPORT                          ║
╠══════════════════════════════════════════════════════════════════╣
║  Soil Category: {soil_category:<48}║
╠══════════════════════════════════════════════════════════════════╣
║  Nutrient Levels:                                                ║
║    • Nitrogen (N):   {n:>6.1f} kg/ha                               ║
║    • Phosphorus (P): {p:>6.1f} kg/ha                               ║
║    • Potassium (K):  {k:>6.1f} kg/ha                               ║
╠══════════════════════════════════════════════════════════════════╣
║  RECOMMENDATIONS:                                                ║
"""
    for suggestion in suggestions:
        advisory += f"║  {suggestion:<64}║\n"
    
    advisory += "╚══════════════════════════════════════════════════════════════════╝"
    return advisory

def generate_irrigation_advisory(rainfall, humidity, temperature):
    """Generate irrigation scheduling advice."""
    if rainfall > 200:
        irrigation_status = "NO IRRIGATION NEEDED"
        schedule = "Natural rainfall sufficient for most crops"
        frequency = "Skip irrigation for 7-10 days"
    elif rainfall > 100:
        irrigation_status = "LIGHT IRRIGATION"
        schedule = "Supplement natural rainfall as needed"
        frequency = "Irrigate every 5-7 days"
    elif rainfall > 50:
        irrigation_status = "MODERATE IRRIGATION"
        schedule = "Regular irrigation required"
        frequency = "Irrigate every 3-4 days"
    else:
        irrigation_status = "HEAVY IRRIGATION REQUIRED"
        schedule = "Frequent irrigation critical for crop survival"
        frequency = "Irrigate every 1-2 days"
    
    # Adjust for temperature
    if temperature > 35:
        frequency += " (increase frequency due to high temperature)"
    
    advisory = f"""
╔══════════════════════════════════════════════════════════════════╗
║                   IRRIGATION ADVISORY                            ║
╠══════════════════════════════════════════════════════════════════╣
║  Status: {irrigation_status:<55}║
║  Schedule: {schedule:<54}║
║  Frequency: {frequency[:52]:<53}║
╠══════════════════════════════════════════════════════════════════╣
║  Current Conditions:                                             ║
║    • Temperature: {temperature:.1f}°C                                        ║
║    • Humidity: {humidity:.1f}%                                           ║
║    • Rainfall: {rainfall:.1f}mm                                          ║
╚══════════════════════════════════════════════════════════════════╝
"""
    return advisory

def generate_disease_alert(crop):
    """Generate disease warning based on crop type."""
    disease_info = {
        'rice': ['Blast', 'Bacterial Leaf Blight', 'Brown Spot'],
        'wheat': ['Rust', 'Powdery Mildew', 'Leaf Blight'],
        'maize': ['Maize Streak Virus', 'Northern Leaf Blight', 'Rust'],
        'cotton': ['Bollworm', 'Whitefly', 'Leaf Curl Virus'],
        'chickpea': ['Wilt', 'Ascochyta Blight', 'Botrytis Grey Mold']
    }
    
    diseases = disease_info.get(crop.lower(), ['General fungal diseases', 'Pest attacks', 'Nutrient deficiency'])
    
    alert = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    DISEASE ALERT FOR {crop.upper():<26}║
╠══════════════════════════════════════════════════════════════════╣
║  Common Diseases to Watch:                                       ║
"""
    for i, disease in enumerate(diseases, 1):
        alert += f"║    {i}. {disease:<59}║\n"
    
    alert += """╠══════════════════════════════════════════════════════════════════╣
║  PREVENTION TIPS:                                                ║
║    • Regular field scouting every 7-10 days                     ║
║    • Use disease-resistant varieties                            ║
║    • Maintain proper plant spacing                              ║
║    • Apply preventive fungicides if risk is high                ║
╚══════════════════════════════════════════════════════════════════╝"""
    
    return alert

# ============================================================================
# USER INTERFACE MODULE (CLI)
# ============================================================================

def print_banner():
    """Display application banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║      🌾 AI-BASED SMART CROP ADVISORY SYSTEM 🌾                              ║
║                                                                              ║
║      Empowering Farmers with Data-Driven Agricultural Decisions             ║
║                                                                              ║
║      Features:                                                               ║
║        • Crop Recommendation using Random Forest                            ║
║        • Soil Health Classification using K-Means                           ║
║        • Weather Forecasting for Irrigation                                 ║
║        • Disease Detection (CNN Conceptual)                                 ║
║        • Intelligent Advisory Generation                                    ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)

def print_menu():
    """Display main menu."""
    menu = """
┌──────────────────────────────────────────────────────────────────┐
│                         MAIN MENU                                │
├──────────────────────────────────────────────────────────────────┤
│  1. 🌱 Get Crop Recommendation                                   │
│  2. 🔬 Analyze Soil Health                                       │
│  3. 🌦️  Weather Forecast & Irrigation Schedule                   │
│  4. 🦠 Disease Detection (CNN Explanation)                       │
│  5. 📊 View Recommendation History                               │
│  6. 📈 View Model Performance                                    │
│  7. ❌ Exit                                                       │
└──────────────────────────────────────────────────────────────────┘
"""
    print(menu)

def get_user_inputs():
    """Collect and validate user inputs."""
    print("\n" + "="*50)
    print("           ENTER CROP ADVISORY INPUTS")
    print("="*50)
    
    while True:
        try:
            district = input("\n📍 Enter District/Region Name: ").strip()
            if not district:
                district = "Unknown"
            
            print("\n📊 Enter Soil Nutrient Values:")
            print("   (Press Enter to use default values)")
            
            n_input = input("   Nitrogen (N) [0-140 kg/ha, default=50]: ").strip()
            n = float(n_input) if n_input else 50.0
            
            p_input = input("   Phosphorus (P) [5-145 kg/ha, default=40]: ").strip()
            p = float(p_input) if p_input else 40.0
            
            k_input = input("   Potassium (K) [5-205 kg/ha, default=45]: ").strip()
            k = float(k_input) if k_input else 45.0
            
            print("\n🌡️ Enter Environmental Conditions:")
            
            temp_input = input("   Temperature (°C) [10-45, default=28]: ").strip()
            temperature = float(temp_input) if temp_input else 28.0
            
            humidity_input = input("   Humidity (%) [14-100, default=70]: ").strip()
            humidity = float(humidity_input) if humidity_input else 70.0
            
            ph_input = input("   Soil pH [3.5-9.5, default=6.5]: ").strip()
            ph = float(ph_input) if ph_input else 6.5
            
            rainfall_input = input("   Rainfall (mm) [20-300, default=100]: ").strip()
            rainfall = float(rainfall_input) if rainfall_input else 100.0
            
            # Validate ranges
            if not (0 <= n <= 200):
                print("⚠️ Nitrogen should be between 0-200. Using 50.")
                n = 50.0
            if not (0 <= p <= 200):
                print("⚠️ Phosphorus should be between 0-200. Using 40.")
                p = 40.0
            if not (0 <= k <= 250):
                print("⚠️ Potassium should be between 0-250. Using 45.")
                k = 45.0
            if not (5 <= temperature <= 50):
                print("⚠️ Temperature should be between 5-50°C. Using 28.")
                temperature = 28.0
            if not (10 <= humidity <= 100):
                print("⚠️ Humidity should be between 10-100%. Using 70.")
                humidity = 70.0
            if not (3 <= ph <= 10):
                print("⚠️ pH should be between 3-10. Using 6.5.")
                ph = 6.5
            if not (0 <= rainfall <= 500):
                print("⚠️ Rainfall should be between 0-500mm. Using 100.")
                rainfall = 100.0
            
            return {
                'district': district,
                'n': n,
                'p': p,
                'k': k,
                'temperature': temperature,
                'humidity': humidity,
                'ph': ph,
                'rainfall': rainfall
            }
            
        except ValueError as e:
            print(f"\n❌ Invalid input: {e}")
            print("Please enter numeric values for nutrient and weather parameters.")
            continue

def display_recommendation_history():
    """Display past recommendations from database."""
    records = get_recommendation_history(10)
    
    if not records:
        print("\n📭 No recommendation history found.")
        return
    
    print("\n" + "="*80)
    print("                      RECOMMENDATION HISTORY")
    print("="*80)
    print(f"\n{'ID':<5} {'District':<15} {'Crop':<12} {'Confidence':<12} {'Soil':<15} {'Date'}")
    print("-"*80)
    
    for record in records:
        rec_id, district, crop, confidence, soil, date, n, p, k, ph = record
        print(f"{rec_id:<5} {district[:14]:<15} {crop[:11]:<12} {confidence:.1f}%{'':<8} {soil[:14]:<15} {date[:10]}")
    
    print("-"*80)

def display_model_performance(rf_acc, dt_acc):
    """Display model performance metrics."""
    print("\n" + "="*60)
    print("               MODEL PERFORMANCE METRICS")
    print("="*60)
    
    print(f"""
    ┌────────────────────────────────────────────────────────┐
    │  Model                        │  Accuracy              │
    ├────────────────────────────────────────────────────────┤
    │  Random Forest Classifier     │  {rf_acc*100:>6.2f}%               │
    │  Decision Tree Classifier     │  {dt_acc*100:>6.2f}%               │
    │  K-Means Clustering           │  3 Clusters (Unsup.)   │
    └────────────────────────────────────────────────────────┘
    """)

def main():
    """Main entry point for the application."""
    
    # Check dependencies
    if not PANDAS_AVAILABLE or not SKLEARN_AVAILABLE:
        print("\n❌ Critical dependencies missing!")
        print("Please install required packages:")
        print("   pip install pandas numpy scikit-learn matplotlib seaborn kagglehub")
        sys.exit(1)
    
    # Print banner
    print_banner()
    
    # Initialize database
    print("\n[INFO] Initializing system...")
    init_database()
    
    # Load and preprocess data
    print("\n[INFO] Loading agricultural dataset...")
    df = load_crop_dataset()
    df = preprocess_data(df)
    
    # Initialize and train models
    models = CropAdvisoryModels()
    rf_acc, dt_acc = models.train_all_models(df)
    
    print("\n[✓] System ready! Starting user interface...")
    
    # Main loop
    while True:
        print_menu()
        choice = input("Enter your choice (1-7): ").strip()
        
        if choice == '1':
            # Get crop recommendation
            inputs = get_user_inputs()
            
            # Get recommendation
            result = recommend_crop(
                models,
                inputs['n'], inputs['p'], inputs['k'],
                inputs['temperature'], inputs['humidity'],
                inputs['ph'], inputs['rainfall']
            )
            
            # Display results
            print(generate_crop_advisory(result['crop'], result['confidence']))
            print(generate_soil_advisory(inputs['n'], inputs['p'], inputs['k'], result['soil_category']))
            print(generate_irrigation_advisory(inputs['rainfall'], inputs['humidity'], inputs['temperature']))
            print(generate_disease_alert(result['crop']))
            
            # Print decision rules
            print("\n" + "="*60)
            print(result['rules'])
            print("="*60)
            
            # Save to database
            soil_id = save_soil_data(
                inputs['district'], inputs['n'], inputs['p'], inputs['k'],
                inputs['temperature'], inputs['humidity'], inputs['ph'], inputs['rainfall']
            )
            
            advisory_text = f"Crop: {result['crop']}, Soil: {result['soil_category']}"
            save_recommendation(
                soil_id, inputs['district'], result['crop'],
                result['confidence'], result['soil_category'], advisory_text
            )
            
            print("\n[✓] Recommendation saved to database!")
            
        elif choice == '2':
            # Analyze soil health
            print("\n" + "="*50)
            print("           SOIL HEALTH ANALYSIS")
            print("="*50)
            
            n = float(input("Enter Nitrogen (N) value: ") or 50)
            p = float(input("Enter Phosphorus (P) value: ") or 40)
            k = float(input("Enter Potassium (K) value: ") or 45)
            
            soil_category, cluster = models.classify_soil(n, p, k)
            print(generate_soil_advisory(n, p, k, soil_category))
            
        elif choice == '3':
            # Weather forecast
            district = input("\nEnter District Name for Weather Forecast: ").strip() or "Default"
            forecasts = time_series_forecast(days=7)
            
            # Save to database
            save_weather_forecast(district, forecasts)
            print("\n[✓] Weather forecast saved to database!")
            
        elif choice == '4':
            # CNN explanation
            cnn_conceptual_explanation()
            
        elif choice == '5':
            # View history
            display_recommendation_history()
            
        elif choice == '6':
            # View model performance
            display_model_performance(rf_acc, dt_acc)
            
        elif choice == '7':
            # Exit
            print("\n" + "="*60)
            print("   Thank you for using AI Crop Advisory System!")
            print("   🌾 Happy Farming! 🌾")
            print("="*60 + "\n")
            break
            
        else:
            print("\n❌ Invalid choice. Please enter a number between 1-7.")
        
        input("\n[Press Enter to continue...]")

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
