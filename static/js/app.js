// =========================================
// GLOBAL STATE
// =========================================
let currentAlgorithm = 'logistic';
let currentSplit = '80-20';
let algorithmResults = {};

// =========================================
// NAVIGATION
// =========================================
function navigateTo(page) {
    // Hide all pages
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));

    // Show selected page
    const pageElement = document.getElementById(`${page}-page`);
    if (pageElement) {
        pageElement.classList.add('active');
    } else {
        // For algorithm pages, show algorithm-page
        document.getElementById('algorithm-page').classList.add('active');
        currentAlgorithm = page;
        loadAlgorithmResults(page);
    }

    // Update nav items
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.remove('active');
    });

    const navItem = document.querySelector(`[data-page="${page}"]`);
    if (navItem) {
        navItem.classList.add('active');
    }

    // Load page-specific data
    if (page === 'dataset') {
        loadDatasetStats();
    } else if (page === 'comparison') {
        loadComparison();
    }
}

// =========================================
// EVENT LISTENERS
// =========================================
document.addEventListener('DOMContentLoaded', function () {
    // Navigation
    document.querySelectorAll('.nav-item[data-page]').forEach(item => {
        item.addEventListener('click', function (e) {
            e.preventDefault();
            const page = this.getAttribute('data-page');
            navigateTo(page);
        });
    });

    // Algorithms dropdown
    const algorithmsToggle = document.getElementById('algorithms-toggle');
    const algorithmsDropdown = algorithmsToggle.parentElement;

    algorithmsToggle.addEventListener('click', function (e) {
        e.preventDefault();
        algorithmsDropdown.classList.toggle('open');
    });

    // Algorithm dropdown items
    document.querySelectorAll('.dropdown-content a').forEach(item => {
        item.addEventListener('click', function (e) {
            e.preventDefault();
            const algorithm = this.getAttribute('data-algorithm');
            navigateTo(algorithm);
        });
    });

    // Split ratio selector
    document.querySelectorAll('.split-btn').forEach(btn => {
        btn.addEventListener('click', function () {
            document.querySelectorAll('.split-btn').forEach(b => b.classList.remove('active'));
            this.classList.add('active');
            currentSplit = this.getAttribute('data-split');
            updateAlgorithmDisplay();
        });
    });

    // Prediction form
    const predictionForm = document.getElementById('prediction-form');
    if (predictionForm) {
        predictionForm.addEventListener('submit', handlePrediction);
    }

    // Load initial data
    loadDatasetStats();
});

// =========================================
// DATASET FUNCTIONS
// =========================================
async function loadDatasetStats() {
    try {
        const response = await fetch('/api/dataset/stats');
        const data = await response.json();

        // Update stat cards
        document.getElementById('total-jobs').textContent = data.total_jobs.toLocaleString();
        document.getElementById('real-jobs').textContent = data.real_jobs.toLocaleString();
        document.getElementById('fake-jobs').textContent = data.fake_jobs.toLocaleString();
        document.getElementById('combined-dataset').textContent = data.combined_dataset.toLocaleString();

        // Update detailed stats
        document.getElementById('real-jobs-detail').textContent = data.real_jobs.toLocaleString();
        document.getElementById('fake-jobs-detail').textContent = data.fake_jobs.toLocaleString();
        document.getElementById('combined-dataset-detail').textContent = data.combined_dataset.toLocaleString();
    } catch (error) {
        console.error('Error loading dataset stats:', error);
    }
}

// =========================================
// MODEL TRAINING FUNCTIONS
// =========================================
async function trainModel(algorithm) {
    showLoading();

    try {
        const response = await fetch(`/api/train/${algorithm}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });

        const data = await response.json();

        if (response.ok) {
            algorithmResults[algorithm] = data.results;
            alert(`${data.message}`);
            navigateTo(algorithm);
        } else {
            alert(`Error: ${data.error}`);
        }
    } catch (error) {
        console.error('Error training model:', error);
        alert('Error training model. Please try again.');
    } finally {
        hideLoading();
    }
}

// =========================================
// ALGORITHM RESULTS FUNCTIONS
// =========================================
async function loadAlgorithmResults(algorithm) {
    showLoading();

    try {
        const response = await fetch(`/api/model/results/${algorithm}`);

        if (response.ok) {
            const data = await response.json();
            algorithmResults[algorithm] = data.results;
            currentAlgorithm = algorithm;

            // Update page title
            const algorithmName = algorithm.replace('_', ' ').split(' ')
                .map(word => word.charAt(0).toUpperCase() + word.slice(1))
                .join(' ');

            document.getElementById('algorithm-title').textContent =
                `${algorithmName} - Complete Results Analysis`;
            document.getElementById('algorithm-subtitle').textContent =
                `${algorithmName} performance across all split ratios`;

            updateAlgorithmDisplay();
        } else {
            alert('Model not trained yet. Please train the model first.');
            navigateTo('dashboard');
        }
    } catch (error) {
        console.error('Error loading algorithm results:', error);
        alert('Model not trained yet. Please train the model first.');
        navigateTo('dashboard');
    } finally {
        hideLoading();
    }
}

function updateAlgorithmDisplay() {
    const results = algorithmResults[currentAlgorithm];

    if (!results || !results[currentSplit]) {
        return;
    }

    const splitData = results[currentSplit];

    // Update split labels
    document.getElementById('cm-split').textContent = currentSplit;
    document.getElementById('roc-split').textContent = currentSplit;

    // Update images with smooth loading
    const cmImg = document.getElementById('confusion-matrix-img');
    const rocImg = document.getElementById('roc-curve-img');

    // Add fade-out effect
    cmImg.style.opacity = '0';
    rocImg.style.opacity = '0';

    setTimeout(() => {
        cmImg.src = splitData.confusion_matrix_plot || '';
        rocImg.src = splitData.roc_curve_plot || '';

        // Fade in when loaded
        cmImg.onload = () => { cmImg.style.opacity = '1'; };
        rocImg.onload = () => { rocImg.style.opacity = '1'; };

        // Handle errors
        cmImg.onerror = () => {
            cmImg.style.opacity = '1';
            console.error('Failed to load confusion matrix image');
        };
        rocImg.onerror = () => {
            rocImg.style.opacity = '1';
            console.error('Failed to load ROC curve image');
        };
    }, 150);

    // Update performance stats with animation
    const accuracy = document.getElementById('model-accuracy');
    const trainSamples = document.getElementById('train-samples');
    const testSamples = document.getElementById('test-samples');

    accuracy.style.opacity = '0';
    trainSamples.style.opacity = '0';
    testSamples.style.opacity = '0';

    setTimeout(() => {
        accuracy.textContent = (splitData.accuracy * 100).toFixed(2) + '%';
        trainSamples.textContent = splitData.train_size.toLocaleString();
        testSamples.textContent = splitData.test_size.toLocaleString();

        accuracy.style.opacity = '1';
        trainSamples.style.opacity = '1';
        testSamples.style.opacity = '1';
    }, 150);
}

// =========================================
// COMPARISON FUNCTIONS
// =========================================
async function loadComparison() {
    showLoading();

    try {
        const response = await fetch('/api/comparison');

        if (response.ok) {
            const data = await response.json();
            displayComparison(data.comparison);
        } else {
            const tbody = document.getElementById('comparison-tbody');
            tbody.innerHTML = '<tr><td colspan="5" class="no-data">No models trained yet. Train models to see comparison.</td></tr>';
        }
    } catch (error) {
        console.error('Error loading comparison:', error);
        const tbody = document.getElementById('comparison-tbody');
        tbody.innerHTML = '<tr><td colspan="5" class="no-data">Error loading comparison data.</td></tr>';
    } finally {
        hideLoading();
    }
}

function displayComparison(comparisonData) {
    const tbody = document.getElementById('comparison-tbody');

    if (comparisonData.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" class="no-data">No models trained yet. Train models to see comparison.</td></tr>';
        return;
    }

    tbody.innerHTML = comparisonData.map(item => `
        <tr>
            <td><strong>${item.algorithm}</strong></td>
            <td>${item.split_ratio}</td>
            <td><strong>${(item.accuracy * 100).toFixed(2)}%</strong></td>
            <td>${item.train_size.toLocaleString()}</td>
            <td>${item.test_size.toLocaleString()}</td>
        </tr>
    `).join('');
}

// =========================================
// VALIDATION FUNCTIONS
// =========================================
function validateURL(url) {
    const urlPattern = /^(https?:\/\/)?(www\.)?([a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(\/.*)?$/;
    return urlPattern.test(url.trim());
}

function validateEmail(email) {
    const emailPattern = /^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$/;
    return emailPattern.test(email.trim());
}

function validatePhone(phone) {
    const phoneDigits = phone.replace(/[\s\-\(\)\+]/g, '');
    return /^\+?\d{10,15}$/.test(phoneDigits);
}

function showFieldError(fieldId, message) {
    const field = document.getElementById(fieldId);
    const errorSpan = document.getElementById(`${fieldId}-error`);

    if (field) {
        field.classList.add('error');
        field.classList.remove('valid');
    }

    if (errorSpan) {
        errorSpan.textContent = message;
    }
}

function clearFieldError(fieldId) {
    const field = document.getElementById(fieldId);
    const errorSpan = document.getElementById(`${fieldId}-error`);

    if (field) {
        field.classList.remove('error');
        field.classList.add('valid');
    }

    if (errorSpan) {
        errorSpan.textContent = '';
    }
}

function clearAllErrors() {
    document.querySelectorAll('.field-error').forEach(span => span.textContent = '');
    document.querySelectorAll('input, textarea').forEach(field => {
        field.classList.remove('error', 'valid');
    });
}

function validateForm() {
    clearAllErrors();
    let isValid = true;

    // Validate ALL fields - no empty fields allowed
    const requiredFields = [
        { id: 'job-title', name: 'Job Title' },
        { id: 'location', name: 'Location' },
        { id: 'department', name: 'Department' },
        { id: 'salary', name: 'Salary Range' },
        { id: 'company-website', name: 'Company Website' },
        { id: 'company-address', name: 'Company Address' },
        { id: 'hr-name', name: 'HR Contact Name' },
        { id: 'hr-email', name: 'HR Contact Email' },
        { id: 'hr-phone', name: 'HR Contact Phone' },
        { id: 'company-profile', name: 'Company Profile' },
        { id: 'job-description', name: 'Job Description' },
        { id: 'requirements', name: 'Requirements' },
        { id: 'benefits', name: 'Benefits' }
    ];

    requiredFields.forEach(field => {
        const value = document.getElementById(field.id).value.trim();
        if (!value) {
            showFieldError(field.id, `${field.name} is required`);
            isValid = false;
        } else {
            clearFieldError(field.id);
        }
    });

    // Validate URL
    const website = document.getElementById('company-website').value.trim();
    if (website && !validateURL(website)) {
        showFieldError('company-website', 'Please enter a valid website URL');
        isValid = false;
    }

    // Validate Email
    const email = document.getElementById('hr-email').value.trim();
    if (email && !validateEmail(email)) {
        showFieldError('hr-email', 'Please enter a valid email address');
        isValid = false;
    }

    // Validate Phone
    const phone = document.getElementById('hr-phone').value.trim();
    if (phone && !validatePhone(phone)) {
        showFieldError('hr-phone', 'Please enter a valid phone number (10-15 digits)');
        isValid = false;
    }

    return isValid;
}

// =========================================
// PREDICTION FUNCTIONS
// =========================================
async function handlePrediction(e) {
    e.preventDefault();

    // Validate form before submission
    if (!validateForm()) {
        return;
    }

    showLoading();

    const formData = {
        job_title: document.getElementById('job-title').value,
        location: document.getElementById('location').value,
        department: document.getElementById('department').value,
        salary: document.getElementById('salary').value,
        company_profile: document.getElementById('company-profile').value,
        job_description: document.getElementById('job-description').value,
        requirements: document.getElementById('requirements').value,
        benefits: document.getElementById('benefits').value,
        // New authentication fields
        company_website: document.getElementById('company-website').value,
        company_address: document.getElementById('company-address').value,
        hr_name: document.getElementById('hr-name').value,
        hr_email: document.getElementById('hr-email').value,
        hr_phone: document.getElementById('hr-phone').value
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });

        const data = await response.json();

        if (response.ok) {
            displayPredictionResult(data);
        } else {
            if (data.validation_error && data.field) {
                showFieldError(data.field, data.error);
            } else {
                alert(`Error: ${data.error}`);
            }
        }
    } catch (error) {
        console.error('Error making prediction:', error);
        alert('Error making prediction. Please try again.');
    } finally {
        hideLoading();
    }
}

function displayPredictionResult(data) {
    const resultCard = document.getElementById('prediction-result');
    const resultIcon = document.getElementById('result-icon');
    const resultText = document.getElementById('result-text');
    const probReal = document.getElementById('prob-real');
    const probFake = document.getElementById('prob-fake');
    const warningsContainer = document.getElementById('warnings-container');
    const fraudIndicatorsContainer = document.getElementById('fraud-indicators-container');

    // Show result card
    resultCard.style.display = 'block';

    // Update icon and text
    if (data.label === 0) {
        resultIcon.className = 'result-icon real';
        resultIcon.innerHTML = '<i class="fas fa-check-circle"></i>';
        resultText.className = 'result-text real';
    } else {
        resultIcon.className = 'result-icon fake';
        resultIcon.innerHTML = '<i class="fas fa-times-circle"></i>';
        resultText.className = 'result-text fake';
    }

    resultText.textContent = data.prediction;

    // Update probabilities
    probReal.textContent = (data.probability_real * 100).toFixed(2) + '%';
    probFake.textContent = (data.probability_fake * 100).toFixed(2) + '%';

    // Display warnings if any
    if (data.warnings && data.warnings.length > 0) {
        warningsContainer.innerHTML = data.warnings.map(warning =>
            `<div class="warning-item"><i class="fas fa-exclamation-triangle"></i> ${warning}</div>`
        ).join('');
    } else {
        warningsContainer.innerHTML = '';
    }

    // Display fraud indicators if available
    if (data.fraud_indicators) {
        const indicators = data.fraud_indicators;
        let indicatorsHTML = '<div class="fraud-indicator-title">Fraud Indicators:</div>';

        indicatorsHTML += `
            <div class="fraud-indicator-item ${indicators.email_domain_mismatch ? 'detected' : 'clear'}" >
                <i class="fas ${indicators.email_domain_mismatch ? 'fa-times-circle' : 'fa-check-circle'}"></i>
                Email Domain ${indicators.email_domain_mismatch ? 'Mismatch' : 'Match'}
            </div>
            <div class="fraud-indicator-item ${indicators.generic_email ? 'detected' : 'clear'}">
                <i class="fas ${indicators.generic_email ? 'fa-times-circle' : 'fa-check-circle'}"></i>
                ${indicators.generic_email ? 'Generic Email Domain' : 'Company Email Domain'}
            </div>
            <div class="fraud-indicator-item ${indicators.incomplete_address ? 'detected' : 'clear'}">
                <i class="fas ${indicators.incomplete_address ? 'fa-times-circle' : 'fa-check-circle'}"></i>
                ${indicators.incomplete_address ? 'Incomplete Address' : 'Complete Address'}
            </div>
            <div class="fraud-indicator-item ${indicators.brief_description ? 'detected' : 'clear'}">
                <i class="fas ${indicators.brief_description ? 'fa-times-circle' : 'fa-check-circle'}"></i>
                ${indicators.brief_description ? 'Brief Job Description' : 'Detailed Job Description'}
            </div>
        `;

        fraudIndicatorsContainer.innerHTML = indicatorsHTML;
    } else {
        fraudIndicatorsContainer.innerHTML = '';
    }

    // Scroll to result
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// =========================================
// UTILITY FUNCTIONS
// =========================================
function showLoading() {
    document.getElementById('loading-overlay').classList.add('active');
}

function hideLoading() {
    document.getElementById('loading-overlay').classList.remove('active');
}
