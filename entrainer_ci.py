
# ============================================================
# 1. IMPORTER LES BIBLIOTHÈQUES
# ============================================================

import shutil
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 2. CHARGER ET PRÉPARER LES DONNÉES
# ============================================================

# Lire le dataset
df = pd.read_csv("churn_data.csv")

# Séparer les variables explicatives X et la cible y
# Transformer la colonne abonnement en colonnes binaires (0/1)
X = pd.get_dummies(
    df.drop(columns=["churn"]),
    columns=["abonnement"]
)

y = df["churn"]


# ============================================================
# 3. ENTRAÎNER LE MODÈLE
# ============================================================

# random_state=42 garantit la reproductibilité
modele = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Entraîner le modèle
modele.fit(X, y)


# ============================================================
# 4. SUPPRIMER L'ANCIEN DOSSIER MODEL
# ============================================================

# save_model() refuse d'écrire dans un dossier non vide.
# On supprime donc l'ancien dossier pour permettre
# la réexécution du script (notamment dans Jenkins).

shutil.rmtree("model", ignore_errors=True)


# ============================================================
# 5. SAUVEGARDER LE MODÈLE LOCALEMENT AVEC MLFLOW
# ============================================================

# Enregistrer le modèle dans le dossier model/
# Aucun serveur MLflow n'est nécessaire.

mlflow.sklearn.save_model(
    sk_model=modele,
    path="model",
    serialization_format="cloudpickle"
)


# ============================================================
# 6. AFFICHER LE RÉSULTAT
# ============================================================

print("Modèle entraîné et écrit dans le dossier model/")
