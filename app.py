from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re
import pickle
import os
import base64
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from scipy.sparse import hstack
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# Global variables
df = None
tfidf = None
models = {}
results = {}

# =========================================
# HELPER FUNCTIONS
# =========================================

def clean_salary(salary):
    if pd.isnull(salary):
        return np.nan
    salary_str = str(salary)
    cleaned_salary = re.sub(r'[^\d\-]', '', salary_str)
    
    if not cleaned_salary:
        return np.nan
    
    if '-' in cleaned_salary:
        parts = [p for p in cleaned_salary.split('-') if p.strip().isdigit()]
        if len(parts) == 2:
            return (int(parts[0]) + int(parts[1])) / 2
        elif len(parts) == 1:
            return int(parts[0])
        else:
            return np.nan
    else:
        if cleaned_salary.isdigit():
            return int(cleaned_salary)
        else:
            return np.nan

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def validate_url(url):
    """Validate if the provided URL is in correct format"""
    if not url or url.strip() == '':
        return False, "Website URL is required"
    
    url = url.strip()
    # Basic URL pattern validation
    url_pattern = re.compile(
        r'^(https?://)?(www\.)?'  # http:// or https:// (optional), www. (optional)
        r'([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}'  # domain name
        r'(/.*)?$'  # path (optional)
    )
    
    if not url_pattern.match(url):
        return False, "Invalid website URL format. Please provide a valid URL (e.g., www.company.com)"
    
    return True, url

def validate_email(email):
    """Validate if the provided email is in correct format"""
    if not email or email.strip() == '':
        return False, "HR email is required"
    
    email = email.strip().lower()
    # Email pattern validation
    email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
    
    if not email_pattern.match(email):
        return False, "Invalid email format. Please provide a valid email address"
    
    # Check for suspicious generic emails
    suspicious_domains = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'temp-mail.com']
    domain = email.split('@')[1]
    
    return True, email

def validate_phone(phone):
    """Validate if the provided phone number is in correct format"""
    if not phone or phone.strip() == '':
        return False, "HR contact phone is required"
    
    phone = phone.strip()
    # Remove common separators for validation
    phone_digits = re.sub(r'[\s\-\(\)\+]', '', phone)
    
    # Check if it contains only digits (and possibly a + at the start)
    if not re.match(r'^\+?\d{10,15}$', phone_digits):
        return False, "Invalid phone number format. Please provide a valid phone number (10-15 digits)"
    
    return True, phone

def validate_required_fields(data):
    """Check if all required fields are provided and non-empty"""
    required_fields = {
        'job_title': 'Job Title',
        'job_description': 'Job Description',
        'company_website': 'Company Website',
        'company_address': 'Company Address',
        'hr_name': 'HR Contact Name',
        'hr_email': 'HR Contact Email',
        'hr_phone': 'HR Contact Phone'
    }
    
    missing_fields = []
    for field, label in required_fields.items():
        if field not in data or not data[field] or data[field].strip() == '':
            missing_fields.append(label)
    
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"
    
    return True, "All required fields provided"

def check_email_domain_match(email, website):
    """Check if email domain matches company website domain"""
    try:
        # Extract domain from email
        email_domain = email.split('@')[1].lower()
        
        # Extract domain from website
        website = website.lower()
        # Remove protocol
        website = re.sub(r'^https?://', '', website)
        # Remove www.
        website = re.sub(r'^www\.', '', website)
        # Get base domain (remove path)
        website_domain = website.split('/')[0]
        
        # Check if domains match
        if email_domain == website_domain:
            return True, "Email domain matches company website"
        else:
            return False, "Warning: Email domain does not match company website. This could indicate a fraudulent posting."
    except:
        return False, "Could not verify email-website domain match"

def load_and_preprocess_data():
    global df, tfidf
    
    # Load dataset
    df = pd.read_csv("fake_job_postings.csv", encoding="latin1")
    
    # Handle missing text values
    text_columns = [
        'job_title', 'location', 'department',
        'company_profile', 'job_description',
        'requirements', 'benefits'
    ]
    
    for col in text_columns:
        df[col] = df[col].fillna("")
    
    # Clean salary
    df['salary_cleaned'] = df['salary'].apply(clean_salary)
    df['salary_cleaned'] = df['salary_cleaned'].fillna(df['salary_cleaned'].median()).fillna(0)
    
    # Combine text features
    df['combined_text'] = (
        df['job_title'] + " " +
        df['location'] + " " +
        df['department'] + " " +
        df['company_profile'] + " " +
        df['job_description'] + " " +
        df['requirements'] + " " +
        df['benefits']
    )
    
    # Clean text
    df['combined_text'] = df['combined_text'].apply(clean_text)
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_text = tfidf.fit_transform(df['combined_text'])
    X_salary = df[['salary_cleaned']].values
    
    X = hstack([X_text, X_salary])
    y = df['label']
    
    return X, y

def generate_confusion_matrix_plot(y_test, y_pred, algorithm, split_ratio):
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.title(f'Confusion Matrix - {algorithm} ({split_ratio})')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Convert plot to base64 string
    buffer = BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    plt.close()
    
    return f"data:image/png;base64,{image_base64}"

def generate_roc_curve_plot(y_test, y_pred_proba, algorithm, split_ratio):
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {algorithm} ({split_ratio})')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    # Convert plot to base64 string
    buffer = BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    plt.close()
    
    return f"data:image/png;base64,{image_base64}"

# =========================================
# ROUTES
# =========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/dataset/stats', methods=['GET'])
def get_dataset_stats():
    global df
    
    if df is None:
        load_and_preprocess_data()
    
    total_jobs = len(df)
    real_jobs = len(df[df['label'] == 0])
    fake_jobs = len(df[df['label'] == 1])
    
    return jsonify({
        'total_jobs': total_jobs,
        'real_jobs': real_jobs,
        'fake_jobs': fake_jobs,
        'combined_dataset': total_jobs
    })

@app.route('/api/train/<algorithm>', methods=['POST'])
def train_model(algorithm):
    global df, tfidf, models, results
    
    if df is None:
        X, y = load_and_preprocess_data()
    else:
        X_text = tfidf.transform(df['combined_text'])
        X_salary = df[['salary_cleaned']].values
        X = hstack([X_text, X_salary])
        y = df['label']
    
    # Train with multiple split ratios
    split_ratios = [
        {'name': '80-20', 'test_size': 0.2},
        {'name': '70-30', 'test_size': 0.3},
        {'name': '60-40', 'test_size': 0.4}
    ]
    
    algorithm_results = {}
    
    for split in split_ratios:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=split['test_size'], random_state=42
        )
        
        # Train model based on algorithm
        if algorithm == 'logistic':
            model = LogisticRegression(max_iter=1000)
        elif algorithm == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif algorithm == 'cnn':
            # Placeholder for CNN
            model = LogisticRegression(max_iter=1000)
        elif algorithm == 'lstm':
            # Placeholder for LSTM
            model = LogisticRegression(max_iter=1000)
        else:
            return jsonify({'error': 'Invalid algorithm'}), 400
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        # Generate plots
        cm_plot = generate_confusion_matrix_plot(y_test, y_pred, algorithm.replace('_', ' ').title(), split['name'])
        roc_plot = generate_roc_curve_plot(y_test, y_pred_proba, algorithm.replace('_', ' ').title(), split['name'])
        
        algorithm_results[split['name']] = {
            'accuracy': float(accuracy),
            'confusion_matrix': cm.tolist(),
            'confusion_matrix_plot': cm_plot,
            'roc_curve_plot': roc_plot,
            'train_size': X_train.shape[0],
            'test_size': X_test.shape[0]
        }
    
    # Save model and results
    models[algorithm] = model
    results[algorithm] = algorithm_results
    
    return jsonify({
        'algorithm': algorithm,
        'results': algorithm_results,
        'message': f'{algorithm.replace("_", " ").title()} model trained successfully'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    global df, tfidf, models
    
    if df is None or tfidf is None:
        return jsonify({'error': 'Model not trained yet. Please train a model first.'}), 400
    
    data = request.json
    
    # Validate required fields
    is_valid, message = validate_required_fields(data)
    if not is_valid:
        return jsonify({'error': message, 'validation_error': True}), 400
    
    # Extract and validate authentication fields
    company_website = data.get('company_website', '').strip()
    company_address = data.get('company_address', '').strip()
    hr_name = data.get('hr_name', '').strip()
    hr_email = data.get('hr_email', '').strip()
    hr_phone = data.get('hr_phone', '').strip()
    
    # Validate URL
    url_valid, url_message = validate_url(company_website)
    if not url_valid:
        return jsonify({'error': url_message, 'validation_error': True, 'field': 'company_website'}), 400
    else:
        company_website = url_message  # Get cleaned URL
    
    # Validate Email
    email_valid, email_message = validate_email(hr_email)
    if not email_valid:
        return jsonify({'error': email_message, 'validation_error': True, 'field': 'hr_email'}), 400
    else:
        hr_email = email_message  # Get cleaned email
    
    # Validate Phone
    phone_valid, phone_message = validate_phone(hr_phone)
    if not phone_valid:
        return jsonify({'error': phone_message, 'validation_error': True, 'field': 'hr_phone'}), 400
    else:
        hr_phone = phone_message  # Get cleaned phone
    
    # Check email-domain match
    domain_match, domain_message = check_email_domain_match(hr_email, company_website)
    
    # Extract job details
    job_title = data.get('job_title', '').strip()
    location = data.get('location', '').strip()
    department = data.get('department', '').strip()
    salary = data.get('salary', '').strip()
    company_profile = data.get('company_profile', '').strip()
    job_description = data.get('job_description', '').strip()
    requirements = data.get('requirements', '').strip()
    benefits = data.get('benefits', '').strip()
    
    # Clean salary
    salary_value = clean_salary(salary)
    if pd.isnull(salary_value):
        salary_value = df['salary_cleaned'].median()
        if pd.isnull(salary_value):
            salary_value = 0
    
    # Combine text including authentication fields for better prediction
    text = (
        job_title + " " +
        location + " " +
        department + " " +
        company_profile + " " +
        job_description + " " +
        requirements + " " +
        benefits + " " +
        company_address + " " +
        hr_name
    )
    
    text = clean_text(text)
    
    # Vectorize
    text_vector = tfidf.transform([text])
    salary_vector = np.array([[salary_value]])
    final_input = hstack([text_vector, salary_vector])
    
    # Use logistic regression model by default
    model = models.get('logistic')
    if model is None:
        return jsonify({'error': 'Logistic regression model not trained yet. Please train the model first.'}), 400
    
    prediction = model.predict(final_input)[0]
    probability = model.predict_proba(final_input)[0]
    
    # Fraud detection heuristics
    warnings = []
    fraud_score = 0
    
    # Check email domain mismatch
    if not domain_match:
        warnings.append(domain_message)
        fraud_score += 0.2
    
    # Check for generic email domains
    suspicious_domains = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'temp-mail.com', 'mailinator.com']
    email_domain = hr_email.split('@')[1]
    if email_domain in suspicious_domains:
        warnings.append(f"Warning: Using generic email domain ({email_domain}). Legitimate companies typically use company domain emails.")
        fraud_score += 0.15
    
    # Check if address is too short (likely fake)
    if len(company_address) < 20:
        warnings.append("Warning: Company address seems incomplete or too brief.")
        fraud_score += 0.1
    
    # Check if job description is too short
    if len(job_description) < 50:
        warnings.append("Warning: Job description is very brief, which is unusual for legitimate postings.")
        fraud_score += 0.1
    
    # Adjust prediction based on fraud score
    adjusted_fake_prob = min(1.0, probability[1] + fraud_score)
    adjusted_real_prob = 1.0 - adjusted_fake_prob
    
    # Determine final result
    if adjusted_fake_prob > 0.5:
        result = "FAKE JOB ❌"
        final_prediction = 1
    else:
        result = "REAL JOB ✅"
        final_prediction = 0
    
    return jsonify({
        'prediction': result,
        'label': int(final_prediction),
        'probability_real': float(adjusted_real_prob),
        'probability_fake': float(adjusted_fake_prob),
        'warnings': warnings,
        'fraud_indicators': {
            'email_domain_mismatch': not domain_match,
            'generic_email': email_domain in suspicious_domains,
            'incomplete_address': len(company_address) < 20,
            'brief_description': len(job_description) < 50
        },
        'authentication_verified': {
            'website': company_website,
            'email': hr_email,
            'phone': hr_phone,
            'hr_name': hr_name
        }
    })


@app.route('/api/comparison', methods=['GET'])
def get_comparison():
    global results
    
    if not results:
        return jsonify({'error': 'No models trained yet'}), 400
    
    comparison_data = []
    
    for algorithm, algo_results in results.items():
        for split, split_results in algo_results.items():
            comparison_data.append({
                'algorithm': algorithm.replace('_', ' ').title(),
                'split_ratio': split,
                'accuracy': split_results['accuracy'],
                'train_size': split_results['train_size'],
                'test_size': split_results['test_size']
            })
    
    return jsonify({'comparison': comparison_data})

@app.route('/api/model/results/<algorithm>', methods=['GET'])
def get_model_results(algorithm):
    global results
    
    if algorithm not in results:
        return jsonify({'error': 'Model not trained yet'}), 400
    
    return jsonify({
        'algorithm': algorithm,
        'results': results[algorithm]
    })

if __name__ == '__main__':
    # Load data on startup
    print("Loading dataset...")
    load_and_preprocess_data()
    print("Dataset loaded successfully!")
    
    app.run(debug=True, port=5000)
