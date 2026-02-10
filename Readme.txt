========================================
FLIPKART PRODUCT REVIEW SENTIMENT ANALYSIS
========================================


## DESCRIPTION ##

This project is an interactive web application that performs sentiment analysis on customer reviews for products sold on Flipkart. It uses a pre-trained machine learning model (LinearSVC) to classify reviews as Positive, Negative, or Neutral. The results are displayed on a dynamic dashboard built with Streamlit, providing an at-a-glance understanding of customer opinion for any chosen product from the dataset.


## FEATURES ##

* Sentiment Prediction: Classifies product reviews into Positive, Negative, and Neutral categories.
* Interactive Dashboard: A user-friendly web interface built with Streamlit.
* Product Selection: A dropdown menu in the sidebar to select any product from the dataset.
* Data Visualization: An animated pie chart from Plotly shows the percentage distribution of sentiments.
* Review Explorer: A separate tab allows users to view and filter individual customer reviews by their predicted sentiment.
* Polished UI: Features a custom dark mode theme, styled metric cards, and a clean, tab-based layout for better organization.


## TECH STACK ##

* Python
* Scikit-learn (for the ML model and vectorizer)
* Pandas (for data loading and manipulation)
* Streamlit (for creating and serving the web application)
* Plotly (for generating interactive data visualizations)
* Joblib (for saving and loading the trained model)


## SETUP AND RUNNING INSTRUCTIONS ##

Follow these steps to get the application running on your local machine.

### Prerequisites ###

Make sure you have Python 3.8 or newer installed on your system.

### Step 1: Get the Project Files ###

Create a new folder on your computer for this project. Download and place the following four files into that folder:

* app.py (The main application script)
* flipkart_reviews_dataset.csv (The dataset with all the reviews)
* sentiment_model.pkl (The pre-trained sentiment analysis model)
* tfidf_vectorizer.pkl (The pre-trained text vectorizer)

### Step 2: Install Required Libraries ###

Open your terminal or command prompt and install all the necessary Python libraries by running the following command:

------------------------------------------------------------------------
pip install streamlit pandas scikit-learn plotly streamlit-lottie requests
------------------------------------------------------------------------

### Step 3: Run the Application ###

1. In your terminal, navigate to the folder where you saved the project files. For example:

   cd path/to/your/project_folder

2. Run the following command to start the Streamlit server:

   --------------------------
   streamlit run app.py
   --------------------------

The application will automatically open in a new tab in your web browser.


## HOW TO USE THE APP ##

1. Select a Product: Use the dropdown menu in the left sidebar to choose a product you want to analyze.
2. View the Summary: The "Summary Dashboard" tab will automatically update to show the overall sentiment counts and a pie chart distribution.
3. Explore Reviews: Click on the "Review Explorer" tab to see individual customer reviews. You can use the filter at the top of this tab to view only Positive, Negative, or Neutral reviews.