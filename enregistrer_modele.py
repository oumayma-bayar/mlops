
# ============================================================
# 1. IMPORTER LES BIBLIOTHÈQUES
# ============================================================

import mlflow
import mlflow.sklearn

import pandas as pd

from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 2. SE CONNECTER AU SERVEUR MLFLOW (DOCKER)
# ============================================================

# Le serveur MLflow est accessible sur localhost:5000
mlflow.set_tracking_uri("http://localhost:5000")

# Créer ou sélectionner l'expérience
mlflow.set_experiment("churn-docker")


# ============================================================
# 3. CHARGER ET PRÉPARER LES DONNÉES
# ============================================================

# Lire le dataset
df = pd.read_csv("churn_data.csv")

# Séparer les variables explicatives (X) et la variable cible (y)
# get_dummies transforme la colonne catégorielle abonnement en colonnes binaires
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

y = df["churn"]


# ============================================================
# 4. ENTRAÎNER LE MODÈLE
# ============================================================

# Créer le modèle Random Forest
modele = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Entraîner le modèle
modele.fit(X, y)


# ============================================================
# 5. ENREGISTRER LE MODÈLE DANS MLFLOW
# ============================================================

# Démarrer une exécution MLflow (Run)
with mlflow.start_run():

    mlflow.sklearn.log_model(
        sk_model=modele,
        name="model",
        registered_model_name="churn-model",
        serialization_format="cloudpickle"
    )


# ============================================================
# 6. RÉCUPÉRER LA VERSION DU MODÈLE
# ============================================================

# Créer un client pour communiquer avec le Model Registry
client = MlflowClient()

# Récupérer les versions enregistrées de churn-model
versions = client.search_model_versions(
    "name='churn-model'"
)

# Sélectionner la version la plus récente
version = max(
    versions,
    key=lambda v: int(v.version)
).version


# ============================================================
# 7. DÉFINIR L'ALIAS CHAMPION
# ============================================================

# Associer l'alias champion à la version créée
client.set_registered_model_alias(
    name="churn-model",
    alias="champion",
    version=version
)


# ============================================================
# 8. AFFICHER LE RÉSULTAT
# ============================================================

print(
    f"Version {version} de churn-model "
    "enregistrée avec l'alias champion."
)
