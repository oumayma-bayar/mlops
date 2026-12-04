
# ============================================================
# 1. IMPORTER LES BIBLIOTHÈQUES
# ============================================================

import os
import pandas as pd
import mlflow.sklearn

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal


# ============================================================
# 2. INITIALISER FASTAPI
# ============================================================

app = FastAPI(
    title="API Churn Prediction",
    description="API pour prédire le départ des clients",
    version="1.0.0"
)


# ============================================================
# 3. CHARGER LE MODÈLE MLFLOW
# ============================================================

MODEL_URI = os.getenv("MODEL_URI", "model")

try:
    model = mlflow.sklearn.load_model(MODEL_URI)

    # Récupérer les colonnes utilisées pendant l'entraînement
    feature_columns = list(model.feature_names_in_)

    print("Modèle chargé avec succès !")
    print("Colonnes attendues :", feature_columns)

except Exception as e:
    raise RuntimeError(
        f"Erreur lors du chargement du modèle : {e}"
    )


# ============================================================
# 4. DÉFINIR LE SCHÉMA DES DONNÉES
# ============================================================

class ClientData(BaseModel):

    age: int = Field(..., ge=18, le=100)

    salaire: float = Field(..., gt=0)

    abonnement: Literal[
        "Basique",
        "Standard",
        "Premium"
    ]

    anciennete: float = Field(..., ge=0)

    consommation: float = Field(..., ge=0)


# ============================================================
# 5. ROUTE D'ACCUEIL
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Bienvenue dans l'API Churn Prediction",
        "documentation": "/docs"
    }


# ============================================================
# 6. ROUTE HEALTH
# ============================================================

@app.get("/health")
def health():

    return {"status": "ok"}


# ============================================================
# 7. PRÉPARER LES DONNÉES
# ============================================================

def prepare_data(client: ClientData):

    # Transformer les données du client en DataFrame
    data = pd.DataFrame([{
        "age": client.age,
        "salaire": client.salaire,
        "abonnement": client.abonnement,
        "anciennete": client.anciennete,
        "consommation": client.consommation
    }])

    # Appliquer le même encodage que pendant l'entraînement
    data = pd.get_dummies(
        data,
        columns=["abonnement"]
    )

    # Aligner les colonnes avec celles du modèle
    data = data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return data


# ============================================================
# 8. ROUTE DE PRÉDICTION
# ============================================================

@app.post("/predict")
def predict(client: ClientData):

    try:

        # Préparer les données
        data = prepare_data(client)

        # Effectuer la prédiction
        prediction = model.predict(data)[0]

        # Calculer la probabilité de churn
        probability = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(data)[0]

            # Identifier la classe correspondant à churn = 1
            classes = list(model.classes_)

            if 1 in classes:
                index = classes.index(1)
                probability = float(probabilities[index])

        # Retourner le résultat
        return {
            "churn": int(prediction),
            "resultat": (
                "Client susceptible de quitter"
                if int(prediction) == 1
                else "Client fidèle"
            ),
            "probabilite_churn": probability
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {str(e)}"
        )
