"""
collect_data.py
---------------
Collecte les données de qualité de l'eau potable pour la Côte-d'Or (département 21)
via l'API officielle Hub'eau du Ministère de la Santé.

Usage :
    python src/collect_data.py
"""

import requests
import pandas as pd
import os
import time

# ─── Configuration ────────────────────────────────────────────────────────────

API_URL = "https://hubeau.eaufrance.fr/api/v1/qualite_eau_potable/resultats_dis"

# Code INSEE de Dijon = 21231, mais on peut aussi filtrer par département entier
# On va collecter plusieurs communes importantes de Côte-d'Or
COMMUNES = {
    "Dijon":        "21231",
    "Beaune":       "21054",
    "Chenôve":      "21154",
    "Longvic":      "21366",
    "Quetigny":     "21510",
    "Talant":       "21617",
    "Auxonne":      "21035",
    "Is-sur-Tille": "21311",
    "Nuits-Saint-Georges": "21461",
    "Montbard":     "21425",
}

OUTPUT_DIR = "data/raw"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "analyses_brutes.csv")

# ─── Fonctions ────────────────────────────────────────────────────────────────

def collecter_commune(code_commune: str, nom_commune: str, taille_page: int = 1000) -> pd.DataFrame:
    """
    Récupère toutes les analyses sanitaires d'une commune via l'API Hub'eau.
    Gère la pagination automatiquement.

    Args:
        code_commune : code INSEE de la commune (ex: "21231" pour Dijon)
        nom_commune  : nom lisible pour les logs
        taille_page  : nombre de résultats par page (max 5000)

    Returns:
        DataFrame avec toutes les analyses de la commune
    """
    print(f"\n📡 Collecte des données pour {nom_commune} ({code_commune})...")

    tous_les_resultats = []
    page = 1

    while True:
        params = {
            "code_commune": code_commune,
            "size": taille_page,
            "page": page,
            "sort": "asc",
        }

        try:
            reponse = requests.get(API_URL, params=params, timeout=30)
            reponse.raise_for_status()
            donnees = reponse.json()

        except requests.exceptions.Timeout:
            print(f"  ⚠️  Timeout sur la page {page}, on réessaie dans 5s...")
            time.sleep(5)
            continue

        except requests.exceptions.HTTPError as e:
            print(f"  ❌ Erreur HTTP : {e}")
            break

        except Exception as e:
            print(f"  ❌ Erreur inattendue : {e}")
            break

        resultats_page = donnees.get("data", [])
        if not resultats_page:
            break

        tous_les_resultats.extend(resultats_page)
        total = donnees.get("count", "?")
        print(f"  ✅ Page {page} — {len(tous_les_resultats)}/{total} résultats récupérés")

        # Si on a tout récupéré, on arrête
        if len(tous_les_resultats) >= donnees.get("count", 0):
            break

        page += 1
        time.sleep(0.3)  # Pause polie entre les requêtes

    if tous_les_resultats:
        df = pd.DataFrame(tous_les_resultats)
        df["commune_collectee"] = nom_commune
        print(f"  📊 {len(df)} analyses collectées pour {nom_commune}")
        return df
    else:
        print(f"  ⚠️  Aucune donnée pour {nom_commune}")
        return pd.DataFrame()


def collecter_toutes_communes() -> pd.DataFrame:
    """
    Collecte les données pour toutes les communes définies dans COMMUNES.

    Returns:
        DataFrame consolidé avec toutes les communes
    """
    print("=" * 60)
    print("🚰 COLLECTE DES DONNÉES EAU POTABLE — CÔTE-D'OR")
    print("=" * 60)

    tous_les_df = []

    for nom, code in COMMUNES.items():
        df_commune = collecter_commune(code, nom)
        if not df_commune.empty:
            tous_les_df.append(df_commune)

    if not tous_les_df:
        print("\n❌ Aucune donnée collectée.")
        return pd.DataFrame()

    df_final = pd.concat(tous_les_df, ignore_index=True)

    # Supprimer les doublons éventuels
    avant = len(df_final)
    df_final = df_final.drop_duplicates()
    apres = len(df_final)
    if avant != apres:
        print(f"\n🧹 {avant - apres} doublons supprimés")

    print(f"\n✅ TOTAL : {len(df_final)} analyses collectées pour {len(COMMUNES)} communes")
    return df_final


def sauvegarder(df: pd.DataFrame, chemin: str):
    """Sauvegarde le DataFrame en CSV."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    df.to_csv(chemin, index=False, encoding="utf-8")
    taille_mb = os.path.getsize(chemin) / 1024 / 1024
    print(f"\n💾 Données sauvegardées dans : {chemin}")
    print(f"   Taille : {taille_mb:.2f} Mo | Lignes : {len(df)} | Colonnes : {len(df.columns)}")


def afficher_apercu(df: pd.DataFrame):
    """Affiche un résumé rapide du DataFrame collecté."""
    print("\n" + "=" * 60)
    print("📋 APERÇU DES DONNÉES COLLECTÉES")
    print("=" * 60)
    print(f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print(f"\nColonnes disponibles :")
    for col in df.columns:
        non_nuls = df[col].notna().sum()
        pct = non_nuls / len(df) * 100
        print(f"  - {col:<40} {pct:.0f}% non-nuls")

    if "libelle_parametre" in df.columns:
        print(f"\nTop 10 paramètres analysés :")
        print(df["libelle_parametre"].value_counts().head(10).to_string())

    if "date_prelevement" in df.columns:
        print(f"\nPériode couverte :")
        print(f"  Du  : {df['date_prelevement'].min()}")
        print(f"  Au  : {df['date_prelevement'].max()}")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = collecter_toutes_communes()

    if not df.empty:
        sauvegarder(df, OUTPUT_FILE)
        afficher_apercu(df)
        print("\n✅ Collecte terminée ! Lancez maintenant : python src/clean_data.py")
    else:
        print("\n❌ Collecte échouée. Vérifiez votre connexion internet.")
