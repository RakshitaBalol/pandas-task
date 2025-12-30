# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Display settings
pd.set_option("display.max_columns", None)
plt.style.use("default")

# ===============================
# 2. LOAD DATA
# ===============================
df = pd.read_csv("train.csv")

# ===============================
# 3. INITIAL DATA EXPLORATION
# ===============================
print(df.head())
print(df.info())
print(df.describe())
print("\nMissing Values:\n", df.isnull().sum())

# ===============================
# 4. SURVIVAL RATE BY PASSENGER CLASS
# ===============================
survival_by_class = df.groupby("Pclass")["Survived"].mean()
print("\nSurvival Rate by Passenger Class:\n", survival_by_class)

# ===============================
# 5. GENDER BIAS IN SURVIVAL
# ===============================
gender_survival = df.groupby("Sex")["Survived"].agg(["mean", "count"])
overall_survival = df["Survived"].mean()

print("\nSurvival Rate by Gender:\n", gender_survival)
print("\nOverall Survival Rate:", overall_survival)

# ===============================
# 6. MISSING CABIN ANALYSIS
# ===============================
df["Has_Cabin"] = df["Cabin"].notna()

cabin_survival = df.groupby("Has_Cabin")["Survived"].agg(["mean", "count"])
print("\nCabin Availability vs Survival:\n", cabin_survival)

# ===============================
# 7. FAMILY SIZE IMPACT
# ===============================
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

family_corr = df["FamilySize"].corr(df["Survived"])
print("\nCorrelation between Family Size and Survival:", family_corr)

plt.figure()
df["FamilySize"].hist(bins=10)
plt.xlabel("Family Size")
plt.ylabel("Count")
plt.title("Family Size Distribution")
plt.show()

# ===============================
# 8. AGE DISTRIBUTION: SURVIVED vs NOT SURVIVED
# ===============================
plt.figure()
df[df["Survived"] == 1]["Age"].plot(kind="hist", bins=30, alpha=0.6, label="Survived")
df[df["Survived"] == 0]["Age"].plot(kind="hist", bins=30, alpha=0.6, label="Not Survived")
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age Distribution by Survival")
plt.legend()
plt.show()

# ===============================
# 9. EMBARKATION PORT ANALYSIS
# ===============================
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

embarked_survival = df.groupby("Embarked")["Survived"].mean()
print("\nSurvival Rate by Embarkation Port:\n", embarked_survival)

# ===============================
# 10. TICKET CLASS VS SURVIVAL
# ===============================
df["TicketPrefix"] = df["Ticket"].str.split().str[0]

ticket_survival = pd.pivot_table(
    df,
    values="Survived",
    index="TicketPrefix",
    aggfunc="mean"
)

print("\nSurvival Rate by Ticket Prefix:\n", ticket_survival.head(10))

# ===============================
# 11. MISSING FARE HANDLING
# ===============================
print("\nMissing Fare Values:", df["Fare"].isnull().sum())

df["Fare"] = df.groupby("Pclass")["Fare"].transform(
    lambda x: x.fillna(x.median())
)

# ===============================
# 12. CORRELATION MATRIX ANALYSIS
# ===============================
corr_matrix = df[["Age", "Fare", "Survived"]].corr()
print("\nCorrelation Matrix:\n", corr_matrix)

plt.figure()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ===============================
# 13. ADVANCED FEATURE ENGINEERING – FAMILY SURVIVAL
# ===============================
df["FamilySize2"] = df["SibSp"] + df["Parch"]

df["FamilyType"] = df["FamilySize2"].apply(
    lambda x: "Solo" if x == 0 else "Small_Family" if x == 1 else "Large_Family"
)

family_type_survival = df.groupby("FamilyType")["Survived"].mean()
print("\nSurvival Rate by Family Type:\n", family_type_survival)

# ===============================
# 14. FINAL DATASET PREVIEW
# ===============================
print("\nFinal Dataset Preview:\n", df.head())