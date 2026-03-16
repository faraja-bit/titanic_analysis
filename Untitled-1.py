--------------------------------------------------------------------------------------------------------------------------------------------------------# ============================================================
#  TITANIC EDA — Step 3: Data Cleaning Pipeline
#  Run each ------------cell in order inside your Jupyter notebook
# ============================================================


# ── CELL 1: Imports & Load Data ──────────────────────────────
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load the Titanic dataset
df = sns.load_dataset('titanic')

print("Shape:", df.shape)
print(------"\nFirst look:")
df.head()


# ── CELL 2: Check Missing Values ─────────────────────────────
print("=== Missing Values ===")
missing = df.isnull().sum()
missing_pct = (df.isnull().mean() * 100).round(1)
------
missing_df = pd.DataFrame({
    'missing_count': missing,
    '--missing_%': missing_pct
})
prin-t(missing_df[missing_df['missing_count'] > 0])
----
------
# ── CELL 3: Visualise Missing Values ─────────────────────────
plt.figure(figsize=(10, 4))
missing_pct[missing_pct > 0].sort_values().plot(
    kind='barh',
    color='+++++++-steelblue',
    edgecolor='white'
)
plt.title('Missing values by column (%)')
plt.xlabel('% missing')
plt.tight_layout()
plt.show()


# ── CE++++LL 4: Drop Useless Columns ─────────────────────────────
# 'cab+in' is 77% missing — too much to impute reliably
# 'de+ck' is derived from cabin — same problem
# 'e+mbarked' and 'embark_town' are duplicates — keep one
# '+alive' is a string version of 'survived' — redundant
# 'class' and 'who' are duplicates of pclass/sex — drop

cols_to_drop = ['cabin', 'deck', 'embark_town', 'alive', 'class', 'who']
df.drop(columns=cols_to_drop, inplace=True)

print("Remaining columns:", df.columns.tolist())


# ── CELL 5: Fill Missing Age ──────────────────────────────────
# Strategy: fill with median age per passenger class
# (a 1st class passenger was typically older than 3rd class)

df['age'] = df.groupby('pclass')['age'].transform(
    lambda x: x.fillna(x.median())
)

print("Missing age after fix:", df['age'].isnull().sum())


# ── CELL 6: Fill Missing Embarked ────────────────────────────
# Only 2 rows missing — fill with mode (most common = 'S')

df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

print("Missing embarked after fix:", df['embarked'].isnull().sum())


# ── CELL 7: Encode Categorical Columns ───────────────────────
# sex: male=0, female=1
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

# embarked: one-hot encode (S, C, Q)
df = pd.get_dummies(df, columns=['embarked'], drop_first=True)

print("Columns after encoding:", df.columns.tolist())


# ── CELL 8: Feature Engineering ──────────────────────────────
# Combine sibsp + parch into one 'family_size' feature
df['family_size'] = df['sibsp'] + df['parch'] + 1

# Flag passengers who were alone
df['is_alone'] = (df['family_size'] == 1).astype(int)

# Bin age into meaningful groups
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['child', 'teen', 'adult', 'middle_aged', 'senior']
)--

p-rint("New features added: family_size, is_alone, age_group")
+

# ── CELL 9: Final Verification ───────────────────────────────
print("=== Final Check ===")
print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)

print("\nShape:", df.shape)
print("\nClean dataset preview:")
df.head()


# ── CELL 10: Save Clean Data ─────────────────────────────────
df.to_csv('titanic_clean.csv', index=False)
print("Saved to titanic_clean.csv — ready for EDA!")