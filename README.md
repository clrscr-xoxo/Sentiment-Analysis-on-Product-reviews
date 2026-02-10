# 🛒 Flipkart Product Review Sentiment Analysis

An interactive web application that performs sentiment analysis on customer reviews for products sold on Flipkart. Using machine learning (LinearSVC), the app classifies reviews as **Positive**, **Negative**, or **Neutral**, and displays results on a dynamic dashboard built with Streamlit.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 📋 Table of Contents

- [Features](#-features)
- [Demo](#-demo)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [How It Works](#-how-it-works)
- [Model Training](#-model-training)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

- **🎯 Sentiment Prediction**: Classifies product reviews into Positive, Negative, and Neutral categories using a pre-trained LinearSVC model
- **💻 Interactive Dashboard**: User-friendly web interface built with Streamlit
- **🔍 Product Selection**: Dropdown menu to select any product from the Flipkart dataset
- **📊 Data Visualization**: Animated pie charts using Plotly showing sentiment distribution
- **📝 Review Explorer**: Separate tab to view and filter individual customer reviews by sentiment
- **🎨 Polished UI**: Custom dark mode theme with styled metric cards and clean tab-based layout
- **⚡ Performance**: Cached data and model loading for fast response times
- **📈 Real-time Analysis**: Instant sentiment predictions for selected products

---

## 🎥 Demo

The application provides two main views:

1. **Summary Dashboard**: Displays overall sentiment breakdown with interactive pie chart and count metrics
2. **Review Explorer**: Browse individual reviews filtered by sentiment type

---

## 🛠 Tech Stack

| Technology | Purpose |
|-----------|---------|
| **Python 3.8+** | Core programming language |
| **Streamlit** | Web application framework and UI |
| **Scikit-learn** | Machine learning model (LinearSVC) and TF-IDF vectorization |
| **Pandas** | Data loading, manipulation, and analysis |
| **Plotly** | Interactive data visualizations |
| **Joblib** | Model serialization and deserialization |
| **Regex (re)** | Text cleaning and preprocessing |
| **Streamlit-Lottie** | Animated graphics (optional) |

---

## 📁 Project Structure

```
sentimental_analysis/
│
├── app.py                          # Main Streamlit application
├── training.py                     # Model training script
├── flipkart_reviews_dataset.csv   # Dataset containing product reviews
├── sentiment_model.pkl             # Pre-trained LinearSVC model
├── tfidf_vectorizer.pkl            # Pre-trained TF-IDF vectorizer
├── Readme.txt                      # Original readme file
└── README.md                       # This file
```

### File Descriptions

- **`app.py`**: The main application script that runs the Streamlit dashboard
  - Loads the dataset and pre-trained models
  - Provides UI for product selection
  - Performs sentiment predictions
  - Displays visualizations and review explorer

- **`training.py`**: Script to train the sentiment analysis model
  - Loads and cleans the Flipkart reviews dataset
  - Labels sentiment based on star ratings (1-2: Negative, 3: Neutral, 4-5: Positive)
  - Uses TF-IDF vectorization with bigrams (1-2 word phrases)
  - Trains LinearSVC classifier
  - Saves trained model and vectorizer as `.pkl` files

- **`flipkart_reviews_dataset.csv`**: CSV file containing ~9,386 product reviews with columns:
  - `product_id`: Unique product identifier
  - `product_title`: Name of the product
  - `review`: Customer review text
  - `rating`: Star rating (1-5)
  - Additional metadata columns

- **`sentiment_model.pkl`**: Serialized LinearSVC model trained on Flipkart reviews

- **`tfidf_vectorizer.pkl`**: Serialized TF-IDF vectorizer (max 5000 features, bigrams)

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Step-by-Step Setup

1. **Clone or download this repository**
   ```bash
   git clone <your-repo-url>
   cd sentimental_analysis
   ```

2. **Install required dependencies**
   ```bash
   pip install streamlit pandas scikit-learn plotly streamlit-lottie requests joblib
   ```

   Or use the requirements file if available:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify files are present**
   
   Ensure you have all necessary files in the project directory:
   - `app.py`
   - `flipkart_reviews_dataset.csv`
   - `sentiment_model.pkl`
   - `tfidf_vectorizer.pkl`
   - `training.py` (optional, only needed for retraining)

---

## 💻 Usage

### Running the Application

1. **Navigate to the project directory**
   ```bash
   cd path/to/sentimental_analysis
   ```

2. **Start the Streamlit server**
   ```bash
   streamlit run app.py
   ```

3. **Access the application**
   
   The app will automatically open in your default web browser at `http://localhost:8501`

### Using the Dashboard

1. **Select a Product**: Use the dropdown menu in the left sidebar to choose a product
2. **View Summary**: The "Summary Dashboard" tab shows:
   - Interactive pie chart with sentiment distribution
   - Count of Positive, Negative, and Neutral reviews
3. **Explore Reviews**: Click the "Review Explorer" tab to:
   - View individual customer reviews
   - Filter reviews by sentiment type (All/Positive/Negative/Neutral)
   - See ratings and predicted sentiments

---

## 🧠 How It Works

### Architecture Overview

```mermaid
graph LR
    A[User Selects Product] --> B[Load Product Reviews]
    B --> C[Clean Text Data]
    C --> D[TF-IDF Vectorization]
    D --> E[LinearSVC Model Prediction]
    E --> F[Display Results]
    F --> G[Pie Chart Visualization]
    F --> H[Review Explorer]
```

### Processing Pipeline

1. **Data Loading**: 
   - Reviews are loaded from `flipkart_reviews_dataset.csv`
   - Missing values are dropped

2. **Text Preprocessing**:
   - Convert text to lowercase
   - Remove special characters and numbers
   - Keep only alphabetic characters and spaces

3. **Feature Extraction**:
   - TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
   - Uses bigrams (1-2 word phrases) for better context
   - Max 5000 features

4. **Sentiment Prediction**:
   - Trained LinearSVC (Support Vector Classification) model
   - Multi-class classification: Positive/Negative/Neutral
   - Labels based on ratings: ≤2 (Negative), 3 (Neutral), ≥4 (Positive)

5. **Visualization**:
   - Plotly pie charts for sentiment distribution
   - Color-coded metric cards
   - Filterable review list

### Caching Strategy

The app uses Streamlit's caching decorators for performance:
- `@st.cache_data` for dataset loading
- `@st.cache_resource` for model and vectorizer loading
- Prevents redundant computations on every interaction

---

## 🎓 Model Training

### Training Your Own Model

If you want to retrain the model with different parameters or a new dataset:

1. **Run the training script**
   ```bash
   python training.py
   ```

2. **Training process**:
   - Loads `flipkart_reviews_dataset.csv`
   - Cleans and preprocesses text
   - Labels sentiment based on ratings
   - Splits data (80% train, 20% test)
   - Trains LinearSVC model
   - Evaluates performance with classification report
   - Saves `sentiment_model.pkl` and `tfidf_vectorizer.pkl`

3. **Model parameters**:
   - **Algorithm**: LinearSVC (Support Vector Machine)
   - **Vectorization**: TF-IDF with bigrams
   - **Max Features**: 5000
   - **Train/Test Split**: 80/20
   - **Random State**: 42 (for reproducibility)

### Model Performance

The model achieves high accuracy on the test set. Run `training.py` to see detailed metrics:
- Overall accuracy
- Precision, Recall, F1-score per class
- Support (number of samples per class)

---

## 📸 Screenshots

### Summary Dashboard
- Interactive pie chart showing sentiment distribution
- Color-coded metric cards for quick insights
- Clean, modern dark theme

### Review Explorer
- Filterable list of customer reviews
- Star ratings and predicted sentiments
- Easy-to-read blockquote format

---

## 🤝 Contributing

Contributions are welcome! Here are some ways you can help:

1. **Add more features**:
   - Sentiment trend over time
   - Word clouds for each sentiment
   - Comparison between multiple products
   - Export functionality for reports

2. **Improve the model**:
   - Try different algorithms (Random Forest, Neural Networks)
   - Add more sophisticated text preprocessing
   - Implement deep learning models (BERT, etc.)

3. **Enhance the UI**:
   - Add more visualizations
   - Improve mobile responsiveness
   - Add animations and transitions

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - feel free to use, modify, and distribute as needed.

---

## 🙏 Acknowledgments

- **Flipkart** for the product review dataset
- **Streamlit** for the amazing web framework
- **Scikit-learn** for machine learning tools
- **Plotly** for beautiful interactive visualizations

---

## 📧 Contact

If you have any questions or suggestions, feel free to reach out or open an issue!

---

**Made with ❤️ and Python**
