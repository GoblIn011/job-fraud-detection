# Job Fraud Detection System

A comprehensive web-based machine learning platform for detecting fraudulent job postings using multiple algorithms including Logistic Regression, Random Forest, CNN, and LSTM.

## Features

- 🎯 **Multiple ML Algorithms**: Compare performance across Logistic Regression, Random Forest, CNN, and LSTM models
- 📊 **Interactive Dashboard**: Modern, responsive UI with real-time visualizations
- 🔍 **Job Fraud Prediction**: Analyze job postings with comprehensive validation and fraud indicators
- 📈 **Performance Metrics**: Confusion matrices, ROC curves, and accuracy comparisons
- 🎨 **Modern UI**: Glassmorphism design with smooth animations and micro-interactions
- ✅ **Comprehensive Validation**: All fields required with real-time error feedback

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **ML Libraries**: scikit-learn, TensorFlow/Keras
- **Visualization**: Chart.js, Matplotlib
- **Styling**: Custom CSS with modern design patterns

## Installation

1. Clone the repository:
```bash
git clone https://github.com/GoblIn011/job-fraud-detection.git
cd job-fraud-detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python app.py
```

5. Open your browser and navigate to `http://127.0.0.1:5000`

## Usage

### Dataset Management
- Upload or create datasets for training
- View dataset statistics and distribution
- Combine multiple datasets

### Train Models
- Select from 4 different algorithms
- Choose train-test split ratios (80-20, 70-30, 60-40)
- View training progress and results

### Make Predictions
- Enter job posting details
- Get fraud probability predictions
- View fraud indicators and warnings
- All fields are required for accurate predictions

### Compare Algorithms
- Side-by-side performance comparison
- Accuracy metrics across different split ratios
- Visual performance indicators

## Project Structure

```
.
├── app.py                      # Flask application
├── job_fraud_detection.py      # ML model implementations
├── fix_regex.py               # Data preprocessing utilities
├── requirements.txt           # Python dependencies
├── templates/
│   └── index.html            # Main application template
├── static/
│   ├── css/
│   │   └── style.css        # Custom styles
│   └── js/
│       └── app.js           # Frontend logic
├── models/                   # Saved ML models
└── plots/                    # Generated visualizations
```

## Features in Detail

### Fraud Detection Validation
The prediction system validates:
- Email domain matching
- Company website authenticity
- Address completeness
- Contact information validity
- Job description quality

### Supported Algorithms
1. **Logistic Regression**: Fast, interpretable baseline model
2. **Random Forest**: Ensemble method for robust predictions
3. **CNN**: Deep learning for pattern recognition
4. **LSTM**: Sequential analysis of job posting text

## Requirements

- Python 3.8+
- Flask
- scikit-learn
- TensorFlow
- pandas
- numpy
- matplotlib

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Author

**GoblIn011**

## Acknowledgments

- Built as part of an internship project
- Uses modern web design principles and ML best practices
