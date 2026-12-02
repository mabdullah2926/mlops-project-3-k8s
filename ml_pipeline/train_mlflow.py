import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris_k8s_project")

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_name = "IrisClassifier"

with mlflow.start_run():
    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))

    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path="model",
        registered_model_name=model_name,
    )

client = MlflowClient()
latest = client.get_latest_versions(model_name, stages=["None"])[0]
client.transition_model_version_stage(
    name=model_name,
    version=latest.version,
    stage="Staging",
)
client.transition_model_version_stage(
    name=model_name,
    version=latest.version,
    stage="Production",
)
print(f"Registered v{latest.version} -> Production (acc={acc:.4f})")
