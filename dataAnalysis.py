import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


try:
    iris = load_iris()
    # Construct a pandas DataFrame from the sklearn dataset
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = pd.Categorical([iris.target_names[i] for i in iris.target])
    # Create a pseudo-date column so we can demonstrate a proper time-series/line chart
    df['date'] = pd.date_range(start='2020-01-01', periods=len(df), freq='D')
    print('Iris dataset loaded into pandas DataFrame.\n')
except Exception as e:
    print(f'Failed to load Iris dataset: {e}')
    df = pd.DataFrame()

# 1.EXPLORATION & CLEANING
if not df.empty:
    # Display head()
    print('First 5 rows:')
    print(df.head())

    # Data types and summary info
    print('\nDataFrame info:')
    print(df.info())

    # Missing values
    print('\nMissing values (per column):')
    print(df.isnull().sum())

    # Cleaning: demonstrate both filling numeric NaNs with mean and dropping remaining NaNs
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    # (Iris has no missing values; this is defensive)
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mean(), inplace=True)
    df.dropna(subset=['species'], inplace=True)

   
    # 2.ANALYSIS
    print('\nBasic statistics (numerical columns):')
    print(df[numeric_cols].describe())

    # Grouping: mean of numerical columns per species (categorical)
    print('\nMean of numerical features per species:')
    print(df.groupby('species')[numeric_cols].mean())

    # Example specific grouping (mean sepal length per species)
    print('\nAverage sepal length per species:')
    print(df.groupby('species')['sepal length (cm)'].mean())

    # 3.VISUALIZATIONS
    try:
        plt.figure(figsize=(10,5))
        # Line chart (time-series style): Sepal length over date with a 7-day rolling mean
        plt.plot(df['date'], df['sepal length (cm)'], label='Sepal length (raw)')
        plt.plot(df['date'], df['sepal length (cm)'].rolling(window=7, min_periods=1).mean(),
                 label='7-day rolling mean', linestyle='--')
        plt.title('Line chart — Sepal length over (pseudo) time')
        plt.xlabel('Date')
        plt.ylabel('Sepal length (cm)')
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Bar chart: average petal length per species
        plt.figure(figsize=(7,5))
        df.groupby('species')['petal length (cm)'].mean().plot(kind='bar')
        plt.title('Average petal length per species')
        plt.xlabel('Species')
        plt.ylabel('Average petal length (cm)')
        plt.tight_layout()
        plt.show()

        # Histogram: distribution of sepal width
        plt.figure(figsize=(8,5))
        plt.hist(df['sepal width (cm)'], bins=15, edgecolor='black')
        plt.title('Histogram — Sepal width distribution')
        plt.xlabel('Sepal width (cm)')
        plt.ylabel('Frequency')
        # annotate mean
        mean_sw = df['sepal width (cm)'].mean()
        plt.axvline(mean_sw, linestyle='--', linewidth=1)
        plt.text(mean_sw + 0.02, plt.ylim()[1]*0.9, f'Mean = {mean_sw:.2f}')
        plt.tight_layout()
        plt.show()

        # Scatter plot: sepal length vs petal length colored by species
        plt.figure(figsize=(8,6))
        sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species')
        plt.title('Scatter plot — Sepal length vs Petal length (by species)')
        plt.xlabel('Sepal length (cm)')
        plt.ylabel('Petal length (cm)')
        plt.legend(title='Species')
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f'An error occurred during plotting: {e}')
else:
    print('DataFrame is empty — nothing to explore.')