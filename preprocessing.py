import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load Dataset
df = pd.read_csv("data/titanic.csv")

# Select useful columns
df = df[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']]

# Handle missing values
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Convert categorical data
encoder = LabelEncoder()
df['Sex'] = encoder.fit_transform(df['Sex'])

# Features and Target
X = df.drop('Survived', axis=1)
y = df['Survived']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Data Preprocessing Completed")