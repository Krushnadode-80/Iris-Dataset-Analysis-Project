import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("## Iris Dataset Analysis")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nSummary statistics:")
print(df.describe())
print("\nMissing values:", df.isnull().sum().sum())

# Data cleaning and feature engineering
df['sepal_ratio'] = df['sepal length (cm)'] / df['sepal width (cm)']
df['petal_ratio'] = df['petal length (cm)'] / df['petal width (cm)']

print("\nSpecies distribution:")
print(df['species'].value_counts())

# Correlation analysis
print("\nCorrelation matrix (numeric features):")
corr = df.select_dtypes(include=np.number).corr()
print(corr.round(3))

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
sns.boxplot(data=df, x='species', y='sepal length (cm)', ax=axes[0,0])
axes[0,0].set_title('Sepal Length by Species')

sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)',
                hue='species', ax=axes[0,1])
axes[0,1].set_title('Sepal vs Petal Length')

sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=axes[1,0])
axes[1,0].set_title('Feature Correlation Heatmap')

sns.countplot(data=df, x='species', ax=axes[1,1])
axes[1,1].set_title('Species Distribution')

plt.tight_layout()
plt.savefig('iris_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Key insights
print("\n## Key Insights")
print("- Dataset: 150 samples across 3 balanced species (50 each)")
print("- Strong positive correlation (0.872) between sepal length and petal length [web:7]")
print("- Petal measurements best distinguish species; Setosa has smallest petals")
print("- New ratios (sepal_ratio, petal_ratio) enhance feature analysis")
print("\nGenerated plot saved as 'iris_analysis.png'")
