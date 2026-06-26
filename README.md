# IPL Match Analysis & Score Predictor (2024 & 2025)

A comprehensive data analysis and machine learning project focused on the Indian Premier League (IPL) match data. This repository features Exploratory Data Analysis (EDA), data visualization, statistical summaries, and a Machine Learning model to predict second innings scores based on first innings scores.

---

## 📌 Project Overview

This project analyzes IPL match records to discover insights, patterns, and correlations between various match factors (such as toss decisions, team scores, individual highscores, and venues). In addition, it employs a **Linear Regression** model to predict the second innings score using the first innings score as the feature.

The analysis is provided in two formats:
1. **`IPL_Analysis.ipynb`**: An interactive Jupyter Notebook for step-by-step execution and interactive plots.
2. **`ipl.py`**: A standalone Python script for running the complete analysis pipeline in one go.

---

## 📊 Dataset Details

The project utilizes `matches.csv`, which contains match-by-match statistics for the IPL matches. 

### Key Features (Columns) in the Dataset:
- **`match_id`**: Unique identifier for each match.
- **`date`**: Date of the match.
- **`venue`**: Stadium/City where the match was played.
- **`team1` & `team2`**: The competing teams.
- **`stage`**: League stage or playoffs.
- **`toss_winner` & `toss_decision`**: Team winning the toss and their choice (Bat/Bowl).
- **`first_ings_score` & `first_ings_wkts`**: Runs scored and wickets lost in the 1st innings.
- **`second_ings_score` & `second_ings_wkts`**: Runs scored and wickets lost in the 2nd innings.
- **`match_result` & `match_winner`**: Outcome type (Runs/Wickets) and the winning team.
- **`wb_runs` & `wb_wickets`**: Win margin (by runs or wickets).
- **`balls_left`**: Balls remaining at the end of the chase.
- **`player_of_the_match`**: Player awarded Man of the Match.
- **`top_scorer` & `highscore`**: Top scoring batsman and their score.
- **`best_bowling` & `best_bowling_figure`**: Top bowler of the match and their stats.

---

## 🛠️ Tech Stack & Dependencies

The project is built using Python and standard data science libraries:
* **Python 3.x**
* **Pandas**: For data loading, manipulation, and cleaning.
* **NumPy**: For mathematical and array operations.
* **Matplotlib & Seaborn**: For high-quality statistical data visualizations.
* **Scikit-Learn**: For building, splitting, training, and evaluating the Linear Regression model.

To install all required packages, run:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## ⚙️ Data Preprocessing & Cleaning

Before analyzing, the raw dataset undergoes the following preparation steps:
1. **Datetime Conversion**: The `date` column is parsed into Python datetime format.
2. **Numeric Type Conversion**: Crucial columns (`highscore`, `wb_runs`, `first_ings_score`, `second_ings_score`, `balls_left`) are explicitly cast to numeric types, handling errors gracefully.
3. **Handling Missing Values**: 
   - Row-wise deletion is applied to entries missing critical score data (`first_ings_score`, `second_ings_score`, `highscore`, `wb_runs`).
   - Remaining nulls are filled with `0` using clean forward-compatible pandas operations.

---

## 📈 Visualizations & Analysis

The project implements three phases of Exploratory Data Analysis (EDA):

### 1. Univariate Analysis (Single Variable Study)
- **Highscore Distribution**: A histogram with a Kernel Density Estimate (KDE) curve showing player highscores.
- **Outlier Detection**: A box plot mapping highscores to identify any extreme values.
- **Score Distributions**: Distinct histograms depicting first and second innings score distributions.
- **Toss Winner Frequency**: A count plot representing how frequently teams win tosses.

### 2. Bivariate Analysis (Two Variables Study)
- **Toss Winner vs. Match Winner**: A scatter plot analyzing whether winning the toss correlates with winning the match.
- **Innings Score Correlation**: A scatter plot comparing 1st innings scores against 2nd innings scores.

### 3. Multivariate Analysis (Multiple Variables Study)
- **Correlation Heatmap**: A visualized matrix highlighting the correlation coefficients among `first_ings_score`, `second_ings_score`, `highscore`, `wb_runs`, and `balls_left`.
- **Pair Plot**: Pairwise scatter and distribution plots for scores and highscores to inspect joint relationships.

---

## 🤖 Machine Learning Model (Score Predictor)

We train a **Linear Regression** model to understand and predict the relationship between:
* **Feature (X)**: `first_ings_score`
* **Target (y)**: `second_ings_score`

### Train-Test Split:
- The cleaned dataset is split into **80% training** and **20% testing** sets to ensure robust evaluation.

### Custom Predictions:
The script automatically tests the trained model with arbitrary custom first innings scores:
* Inputs: `[150, 170, 190, 210, 220]` runs
* Output: Corresponding predicted second innings scores.

### Model Evaluation Metrics:
To evaluate model performance, the project calculates and prints:
- **Mean Absolute Error (MAE)**: Measures average magnitude of errors.
- **Mean Squared Error (MSE)**: Penalizes larger errors.
- **R-squared ($R^2$) Score**: Determines how well the regression line represents the data.

---

## 🚀 How to Run the Project

### Option A: Running the Jupyter Notebook
1. Open your terminal and navigate to the project directory.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `IPL_Analysis.ipynb` and execute the cells sequentially.

### Option B: Running the Python Script
1. Open your terminal in the project directory.
2. Execute the python script:
   ```bash
   python ipl.py
   ```
3. Interactive matplotlib window plots will open sequentially. Close each plot window to proceed to the next analysis and view the terminal console outputs.

---

## 📂 Project Structure
```
ipl/
│
├── matches.csv             # Raw IPL match dataset
├── IPL_Analysis.ipynb      # Interactive Jupyter notebook
├── ipl.py                  # Standalone Python script for analysis and modeling
└── README.md               # Project documentation (this file)
```
