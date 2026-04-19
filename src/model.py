"""
model.py
--------
Entraîne un modèle de Machine Learning pour prédire
si un prélèvement d'eau sera conforme aux normes sanitaires.

Modèle principal : Random Forest Classifier (scikit-learn)
Métriques : accuracy, précision, rappel, F1, matrice de confusion, courbe ROC

Usage :
    python src/model.py
"""

import pandas as pd
import numpy as np
import os
import json

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
)

# ─── Configuration ────────────────────────────────────────────────────────────

INPUT_FILE   = "data/clean/analyses_clean.csv"
OUTPUT_DIR   = "data/clean"
RESULTS_FILE = os.path.join(OUTPUT_DIR, "resultats_modele.json")

RANDOM_STATE = 42
TEST_SIZE    = 0.2

# ─── Fonctions ────────────────────────────────────────────────────────────────

def charger_donnees(chemin: str) -> pd.DataFrame:
    """Charge les données nettoyées."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"❌ Fichier introuvable : {chemin}\n"
            f"   Lancez d'abord : python src/clean_data.py"
        )
    df = pd.read_csv(chemin, low_memory=False)
    print(f"✅ Données chargées : {len(df)} lignes")
    return df


def preparer_features(df: pd.DataFrame):
    """
    Prépare les features (X) et la cible (y) pour le modèle.

    Features utilisées :
      - mois          : saisonnalité
      - annee         : tendance temporelle
      - resultat_numerique : valeur mesurée
      - libelle_parametre  : type de polluant (encodé)
      - commune_collectee  : localisation (encodée)

    Cible :
      - conforme : 1 si conforme, 0 si non conforme
    """
    print("\n🔧 Préparation des features...")

    # On garde uniquement les lignes avec une conformité connue
    df_ml = df.dropna(subset=["conforme", "resultat_numerique", "mois", "annee"])
    df_ml = df_ml[df_ml["conforme"].isin([0, 1])].copy()

    print(f"  Lignes utilisables pour ML : {len(df_ml)}")
    print(f"  Distribution cible : {df_ml['conforme'].value_counts().to_dict()}")

    if len(df_ml) < 100:
        raise ValueError(
            "❌ Pas assez de données avec conformité connue pour entraîner un modèle.\n"
            "   Vérifiez le nettoyage des données."
        )

    # Encodage des variables catégorielles
    encoders = {}

    for col in ["libelle_parametre", "commune_collectee"]:
        if col in df_ml.columns:
            le = LabelEncoder()
            df_ml[f"{col}_enc"] = le.fit_transform(df_ml[col].fillna("inconnu"))
            encoders[col] = le

    # Sélection des features finales
    features = ["mois", "annee", "resultat_numerique"]
    if "libelle_parametre_enc" in df_ml.columns:
        features.append("libelle_parametre_enc")
    if "commune_collectee_enc" in df_ml.columns:
        features.append("commune_collectee_enc")

    X = df_ml[features]
    y = df_ml["conforme"].astype(int)

    print(f"  Features utilisées : {features}")
    return X, y, features, encoders


def entrainer_modele(X, y):
    """
    Entraîne un Random Forest et évalue ses performances.

    Returns:
        modele    : modèle entraîné
        X_test    : données de test
        y_test    : vraies étiquettes de test
        y_pred    : prédictions du modèle
        y_proba   : probabilités prédites (pour ROC)
    """
    print("\n🌲 Entraînement du Random Forest...")

    # Séparation train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train : {len(X_train)} | Test : {len(X_test)}")

    # Entraînement
    modele = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    modele.fit(X_train, y_train)

    # Prédictions
    y_pred  = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]

    return modele, X_train, X_test, y_train, y_test, y_pred, y_proba


def evaluer_modele(modele, X_train, X_test, y_train, y_test, y_pred, y_proba, features):
    """Calcule et affiche toutes les métriques d'évaluation."""
    print("\n" + "=" * 60)
    print("📊 ÉVALUATION DU MODÈLE")
    print("=" * 60)

    # Métriques principales
    accuracy  = accuracy_score(y_test, y_pred)
    roc_auc   = roc_auc_score(y_test, y_proba)
    rapport   = classification_report(y_test, y_pred,
                                       target_names=["Non conforme", "Conforme"])
    matrice   = confusion_matrix(y_test, y_pred)

    print(f"\n✅ Accuracy  : {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"✅ ROC-AUC   : {roc_auc:.4f}")
    print(f"\n📋 Rapport de classification :\n{rapport}")
    print(f"🔲 Matrice de confusion :")
    print(f"   Vrais négatifs  : {matrice[0,0]}  |  Faux positifs : {matrice[0,1]}")
    print(f"   Faux négatifs   : {matrice[1,0]}  |  Vrais positifs: {matrice[1,1]}")

    # Validation croisée
    print("\n🔄 Validation croisée (5 folds)...")
    scores_cv = cross_val_score(modele, X_train, y_train, cv=5, scoring="accuracy")
    print(f"   Scores : {[f'{s:.3f}' for s in scores_cv]}")
    print(f"   Moyenne : {scores_cv.mean():.3f} ± {scores_cv.std():.3f}")

    # Importance des features
    print("\n🎯 Importance des features :")
    importances = pd.Series(modele.feature_importances_, index=features)
    importances = importances.sort_values(ascending=False)
    for feat, imp in importances.items():
        barre = "█" * int(imp * 50)
        print(f"   {feat:<35} {imp:.4f} {barre}")

    return {
        "accuracy":  round(accuracy, 4),
        "roc_auc":   round(roc_auc, 4),
        "cv_mean":   round(scores_cv.mean(), 4),
        "cv_std":    round(scores_cv.std(), 4),
        "n_train":   len(X_train),
        "n_test":    len(X_test),
        "features":  features,
        "importances": importances.to_dict(),
    }


def sauvegarder_resultats(resultats: dict, chemin: str):
    """Sauvegarde les métriques en JSON."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Résultats sauvegardés : {chemin}")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🤖 MACHINE LEARNING — PRÉDICTION DE CONFORMITÉ")
    print("=" * 60)

    # 1. Chargement
    df = charger_donnees(INPUT_FILE)

    # 2. Préparation
    X, y, features, encoders = preparer_features(df)

    # 3. Entraînement
    modele, X_train, X_test, y_train, y_test, y_pred, y_proba = entrainer_modele(X, y)

    # 4. Évaluation
    resultats = evaluer_modele(modele, X_train, X_test, y_train, y_test, y_pred, y_proba, features)

    # 5. Sauvegarde
    sauvegarder_resultats(resultats, RESULTS_FILE)

    print("\n" + "=" * 60)
    print("✅ Modèle entraîné avec succès !")
    print(f"   Accuracy finale : {resultats['accuracy']*100:.1f}%")
    print(f"   ROC-AUC         : {resultats['roc_auc']:.3f}")
    print("\n🚀 Lancez le dashboard : streamlit run app.py")
