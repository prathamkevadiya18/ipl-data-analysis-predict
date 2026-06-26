# ============================================================
# IPL MATCH 2024-2025 DATA ANALYSIS 
# ============================================================

# PYTHON TOOLS AND LIBRARIES USED

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set(style="whitegrid")

# ============================================================
# UNDERSTANDING DATA
# ============================================================

df = pd.read_csv("matches.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())


# ============================================================
# AUTOMATING EDA
# ============================================================

print("\nUnique Teams")
print(df['team1'].unique())

print("\nMissing Values")
print(df.isnull().sum())

# DATA CLEANING AND PREPARATION

df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Convert columns to numeric (important)

df['highscore'] = pd.to_numeric(df['highscore'], errors='coerce')
df['wb_runs'] = pd.to_numeric(df['wb_runs'], errors='coerce')
df['first_ings_score'] = pd.to_numeric(df['first_ings_score'], errors='coerce')
df['second_ings_score'] = pd.to_numeric(df['second_ings_score'], errors='coerce')
df['balls_left'] = pd.to_numeric(df['balls_left'], errors='coerce')

# Remove rows with NaN in important columns

df = df.dropna(subset=['first_ings_score','second_ings_score','highscore','wb_runs'])
pd.set_option('future.no_silent_downcasting', True)
df = df.fillna(0)

print("\nAfter Cleaning Missing Values")
print(df.isnull().sum())


# ============================================================
# UNDERSTANDING SPREAD OF DATA
# ============================================================
sns.set_style("white")
plt.figure(figsize=(8,5))
sns.histplot(df['highscore'], bins=20, kde=True)

plt.title("Distribution of Match Highscores (Understanding Spread of Data)")
plt.xlabel("Highscore player")
plt.ylabel("Frequency player")

plt.show()


plt.figure(figsize=(8,5))
sns.boxplot(x=df['highscore'])

plt.title("Outlier Detection in Match Highscores (Understanding Spread of Data)")
plt.xlabel("Highscore")

plt.show()


# ============================================================
# UNIVARIATE ANALYSIS
# ============================================================
sns.set_style("white")
plt.figure(figsize=(8,5))
sns.histplot(df['first_ings_score'], bins=20)
plt.title("Distribution of First Innings Score (Univariate Analysis)")
plt.xlabel("First Innings Score")
plt.ylabel("Number of Matches")
plt.show()

sns.set_style("white")
plt.figure(figsize=(8,5))
sns.histplot(df['second_ings_score'], bins=20)
plt.title("Distribution of Second Innings Score (Univariate Analysis)")
plt.xlabel("Second Innings Score")
plt.ylabel("Number of Matches")
plt.show()

sns.set_style("white")
plt.figure(figsize=(8, 5))
sns.histplot(df['toss_winner'], bins=20)
plt.title("Distribution of toss_winner (Univariate Analysis)")
plt.xlabel("toss_winner")
plt.ylabel("Number of Matches")
plt.show()
# ============================================================
# BIVARIATE ANALYSIS
# ============================================================

# Convert categorical values to numeric

df['toss_winner_code'] = df['toss_winner'].astype('category').cat.codes
df['match_winner_code'] = df['match_winner'].astype('category').cat.codes
plt.figure(figsize=(8,5))
plt.scatter(df['toss_winner_code'], df['match_winner_code'])
plt.title("Toss Winner vs Match Winner (Bivariate Analysis)")
plt.xlabel("Toss Winner")
plt.ylabel("Match Winner")
plt.show()

plt.figure(figsize=(8,6))

plt.scatter(df['first_ings_score'], df['second_ings_score'])

plt.title("First Innings Score vs Second Innings Score")
plt.xlabel("First Innings Score")
plt.ylabel("Second Innings Score")

plt.show()
# ============================================================
# MULTIVARIATE ANALYSIS
# ============================================================

plt.figure(figsize=(8,6))
sns.heatmap(df[['first_ings_score',
                'second_ings_score',
                'highscore',
                'wb_runs',
                'balls_left']].corr(),
            annot=True,
            cmap="viridis")
plt.title("Correlation Heatmap of Match Variables (Multivariate Analysis)")
plt.show()


sns.pairplot(df[['first_ings_score','second_ings_score','highscore']])
plt.suptitle("Pair Plot - Score Analysis", y=1.02)
plt.show()


# ================================================================
# LINEAR REGRESSION MODEL AND PREDICT VALUE FIRST IN SECOND ING
# ================================================================
sns.set_style("white")
X = df[['first_ings_score']]
y = df['second_ings_score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predicted Values second ings:")
print(y_pred)

custom_inputs = pd.DataFrame({
    'first_ings_score': [150, 170, 190, 210, 220]
})

custom_output = model.predict(custom_inputs)

print("\nfirst_ings_score:[150, 170, 190, 210, 220]Predicted Values second ings:")
print(custom_output)

# ============================================================
# MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


# ============================================================
# DATA VISUALIZATION REGRESSION
# ============================================================
sns.set_style("white")
plt.figure(figsize=(8,5))
plt.scatter(X_test['first_ings_score'], y_test, label="Actual Data")
plt.plot(X_test['first_ings_score'], y_pred, color="red", label="Regression Line")
plt.title("First Innings Score vs Second Innings Prediction (Linear Regression)")
plt.xlabel("First Innings Score")
plt.ylabel("Second Innings Score")
plt.legend()
plt.grid(True)
plt.show()



