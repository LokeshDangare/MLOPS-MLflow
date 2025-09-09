import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='LokeshDangare', repo_name='MLOPS-MLflow', mlflow=True)

#mlflow.set_tracking_uri("https://dagshub.com/LokeshDangare/MLOPS-MLflow.mlflow")

#Load the dataset
wine = load_wine()
X = wine.data
y = wine.target

#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for the RandomForestClassifier
max_depth = 10
n_estimators = 5

#Mention your experiment name here
mlflow.set_experiment('MLOPS-Exp1') # This is the experiment name which already exists in mlflow
# mlflow.set_experiment('MLOPS-Exp2') # it will cretae a new experiment if not exists and save the file in mlflow


with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)

    #Creating Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')

    #Save the confusion matrix plot
    plt.savefig("confusion_matrix.png")

    mlflow.set_tracking_uri("https://dagshub.com/LokeshDangare/MLOPS-MLflow.mlflow")

    #log artifacts using mlflow
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact(__file__)

    # tags
    mlflow.set_tags({"Author": "Lokesh", "Project": "Wine Classification"})

    #Log the model
    
    #mlflow.sklearn.log_model(sk_model=rf, artifact_path="sklearn_model", registered_model_name="Random-Forest-Model")

    print(accuracy)