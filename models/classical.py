from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build(kind, seed, samples):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=seed))
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(5, samples), weights="distance"))
    if kind == "forest":
        return RandomForestClassifier(n_estimators=160, class_weight="balanced", random_state=seed, n_jobs=2)
    raise ValueError(f"Modèle classique inconnu : {kind}")
