"""
clean_data.py
-------------
Nettoie et prépare les données brutes collectées par collect_data.py.

Opérations réalisées :
  - Conversion des types (dates, numériques)
  - Suppression des colonnes inutiles
  - Gestion des valeurs manquantes
  - Création de nouvelles variables utiles (année, mois, conformité binaire)
  - Sauvegarde du fichier propre

Usage :
    python src/clean_data.py
"""

import pandas as pd
import numpy as np
import os

# ─── Configuration ────────────────────────────────────────────────────────────

INPUT_FILE  = "data/raw/analyses_brutes.csv"
OUTPUT_FILE = "data/clean/analyses_clean.csv"

# Colonnes qu'on garde (les autres sont supprimées)
COLONNES_UTILES = [
    "code_commune",
    "nom_commune",
    "commune_collectee",
    "date_prelevement",
    "libelle_parametre",
    "code_parametre",
    "resultat_numerique",
    "libelle_unite",
    "reference_qualite_sup",
    "reference_qualite",
    "libelle_conformite_limites_sup",
    "code_remarque",
]

# Paramètres qu'on garde pour l'analyse (les plus importants)
PARAMETRES_CLES = [
    "Nitrates",
    "Nitrites",
    "pH",
    "Turbidité",
    "Conductivité à 25°C",
    "Escherichia coli",
    "Entérocoques",
    "Aluminium",
    "Fer",
    "Manganèse",
    "Pesticides totaux",
    "Atrazine",
    "Chlore libre",
]

# ─── Fonctions ────────────────────────────────────────────────────────────────

def charger_donnees(chemin: str) -> pd.DataFrame:
    """Charge le CSV brut."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"❌ Fichier introuvable : {chemin}\n"
            f"   Lancez d'abord : python src/collect_data.py"
        )
    df = pd.read_csv(chemin, low_memory=False)
    print(f"✅ Fichier chargé : {len(df)} lignes × {len(df.columns)} colonnes")
    return df


def selectionner_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Garde uniquement les colonnes utiles (celles qui existent dans le CSV)."""
    colonnes_presentes = [c for c in COLONNES_UTILES if c in df.columns]
    colonnes_manquantes = [c for c in COLONNES_UTILES if c not in df.columns]

    if colonnes_manquantes:
        print(f"  ⚠️  Colonnes absentes du CSV (ignorées) : {colonnes_manquantes}")

    df = df[colonnes_presentes].copy()
    print(f"  ✅ {len(colonnes_presentes)} colonnes sélectionnées")
    return df


def convertir_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit la colonne date en datetime et extrait année/mois."""
    if "date_prelevement" in df.columns:
        df["date_prelevement"] = pd.to_datetime(df["date_prelevement"], errors="coerce")
        df["annee"]  = df["date_prelevement"].dt.year
        df["mois"]   = df["date_prelevement"].dt.month
        df["saison"] = df["mois"].map({
            12: "Hiver", 1: "Hiver", 2: "Hiver",
            3: "Printemps", 4: "Printemps", 5: "Printemps",
            6: "Été", 7: "Été", 8: "Été",
            9: "Automne", 10: "Automne", 11: "Automne",
        })
        dates_invalides = df["date_prelevement"].isna().sum()
        if dates_invalides:
            print(f"  ⚠️  {dates_invalides} dates invalides → NaT")
    return df


def convertir_numeriques(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les résultats en float et supprime les négatifs."""
    if "resultat_numerique" in df.columns:
        df["resultat_numerique"] = pd.to_numeric(df["resultat_numerique"], errors="coerce")
        avant = len(df)
        df = df[df["resultat_numerique"].isna() | (df["resultat_numerique"] >= 0)]
        apres = len(df)
        if avant != apres:
            print(f"  🧹 {avant - apres} valeurs négatives supprimées")
    return df


def creer_variable_conformite(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée une variable binaire 'conforme' (1 = conforme, 0 = non conforme)
    à partir de la colonne libelle_conformite_limites_sup.
    """
    col = "libelle_conformite_limites_sup"
    if col in df.columns:
        df["conforme"] = df[col].apply(
            lambda x: 1 if str(x).strip().lower() in ["conforme", "c", "1"] else
                      0 if str(x).strip().lower() in ["non conforme", "nc", "0"] else
                      np.nan
        )
        n_conforme     = (df["conforme"] == 1).sum()
        n_non_conforme = (df["conforme"] == 0).sum()
        n_inconnu      = df["conforme"].isna().sum()
        print(f"  📊 Conformité : {n_conforme} conformes | {n_non_conforme} non conformes | {n_inconnu} inconnus")
    else:
        # Si la colonne n'existe pas, on crée une variable basée sur la valeur et la référence
        df["conforme"] = np.nan
        print("  ⚠️  Colonne conformité absente — variable 'conforme' laissée vide")
    return df


def gerer_valeurs_manquantes(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les lignes sans résultat numérique ni paramètre."""
    avant = len(df)
    df = df.dropna(subset=["resultat_numerique", "libelle_parametre"])
    apres = len(df)
    print(f"  🧹 {avant - apres} lignes sans résultat ou paramètre supprimées")
    return df


def filtrer_parametres(df: pd.DataFrame) -> pd.DataFrame:
    """
    Garde tous les paramètres mais ajoute une colonne 'parametre_cle'
    pour identifier les paramètres les plus importants.
    """
    if "libelle_parametre" in df.columns:
        df["parametre_cle"] = df["libelle_parametre"].apply(
            lambda x: True if any(p.lower() in str(x).lower() for p in PARAMETRES_CLES) else False
        )
        n_cles = df["parametre_cle"].sum()
        print(f"  🎯 {n_cles} analyses sur des paramètres clés identifiées")
    return df


def afficher_bilan(df: pd.DataFrame):
    """Affiche un bilan du nettoyage."""
    print("\n" + "=" * 60)
    print("📋 BILAN DU NETTOYAGE")
    print("=" * 60)
    print(f"Dimensions finales : {df.shape[0]} lignes × {df.shape[1]} colonnes")

    if "annee" in df.columns:
        print(f"Période : {df['annee'].min():.0f} — {df['annee'].max():.0f}")

    if "commune_collectee" in df.columns:
        print(f"\nRépartition par commune :")
        print(df["commune_collectee"].value_counts().to_string())

    if "libelle_parametre" in df.columns:
        print(f"\nTop 10 paramètres :")
        print(df["libelle_parametre"].value_counts().head(10).to_string())

    if "conforme" in df.columns:
        taux = df["conforme"].mean() * 100
        print(f"\nTaux de conformité global : {taux:.1f}%")

    print(f"\nValeurs manquantes par colonne :")
    nuls = df.isnull().sum()
    nuls = nuls[nuls > 0]
    if len(nuls) > 0:
        print(nuls.to_string())
    else:
        print("  Aucune valeur manquante !")


def sauvegarder(df: pd.DataFrame, chemin: str):
    """Sauvegarde le DataFrame nettoyé."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    df.to_csv(chemin, index=False, encoding="utf-8")
    taille_mb = os.path.getsize(chemin) / 1024 / 1024
    print(f"\n💾 Données propres sauvegardées : {chemin}")
    print(f"   Taille : {taille_mb:.2f} Mo")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("🧹 NETTOYAGE DES DONNÉES EAU POTABLE")
    print("=" * 60)

    # 1. Chargement
    df = charger_donnees(INPUT_FILE)
    print(f"Avant nettoyage : {len(df)} lignes\n")

    # 2. Sélection des colonnes
    print("📌 Sélection des colonnes...")
    df = selectionner_colonnes(df)

    # 3. Conversion des dates
    print("\n📅 Conversion des dates...")
    df = convertir_dates(df)

    # 4. Conversion des numériques
    print("\n🔢 Conversion des valeurs numériques...")
    df = convertir_numeriques(df)

    # 5. Variable conformité
    print("\n⚖️  Création de la variable conformité...")
    df = creer_variable_conformite(df)

    # 6. Suppression des lignes inutiles
    print("\n🗑️  Suppression des lignes incomplètes...")
    df = gerer_valeurs_manquantes(df)

    # 7. Marquage des paramètres clés
    print("\n🎯 Identification des paramètres clés...")
    df = filtrer_parametres(df)

    # 8. Bilan et sauvegarde
    afficher_bilan(df)
    sauvegarder(df, OUTPUT_FILE)

    print("\n✅ Nettoyage terminé ! Lancez maintenant :")
    print("   - python src/model.py        (pour le Machine Learning)")
    print("   - streamlit run app.py       (pour le dashboard)")
    print("   - jupyter notebook           (pour l'exploration)")
