import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('Titanic-Dataset.csv', sep=',', quotechar='"')    # Read dataset

df = df.fillna({
    'Age': df['Age'].median(),
    'Embarked': df['Embarked'].mode()[0],
})    # Fill Nan values

df_encoded = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)    # Encoding Sex and Embarked columns

x = df_encoded[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare',
                'Sex_male', 'Embarked_Q', 'Embarked_S']]    # X argument
y = df_encoded['Survived']    # Y argument

# Split data on the test and train
X_train, X_test, y_train, y_test = train_test_split(x, y,
                                                    train_size=0.8, test_size=0.2, random_state=42)

# Setting the grid params
params_grid = {
    'max_depth': [3, 5, 10, None],
    'n_estimators': [50, 100, 200]
}

# Creating classifier
classifier = RandomForestClassifier(max_depth=5, n_estimators=100, random_state=42)

grid_search = GridSearchCV(classifier, params_grid, cv=5, scoring='accuracy')    # Creating the Grid

grid_search.fit(X_train, y_train)    # Fitting the grid

score = grid_search.score(X_test, y_test)    # Getting the best score on the test data

y_predict = grid_search.predict(X_test)

print(f'Best params: {grid_search.best_params_}')
print(f'Accuracy: {score}')

print(f'Confusion matrix: {confusion_matrix(y_test, y_predict)}')
print(f'Classification report: {classification_report(y_test, y_predict)}')