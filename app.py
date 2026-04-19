"""
app.py
------
Dashboard interactif Streamlit pour visualiser la qualité
de l'eau potable en Côte-d'Or.

Usage :
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json

# ─── Configuration de la page ─────────────────────────────────────────────────

st.set_page_config(
    page_title="Qualité de l'eau — Côte-d'Or",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Chargement des données ───────────────────────────────────────────────────

@st.cache_data
def charger_donnees():
    chemin = "data/clean/analyses_clean.csv"
    if not os.path.exists(chemin):
        return None
    return pd.read_csv(chemin, low_memory=False, parse_dates=["date_prelevement"])


@st.cache_data
def charger_resultats_ml():
    chemin = "data/clean/resultats_modele.json"
    if not os.path.exists(chemin):
        return None
    with open(chemin) as f:
        return json.load(f)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Flag_of_France.svg/320px-Flag_of_France.svg.png", width=80)
st.sidebar.title("💧 Filtres")
st.sidebar.markdown("---")

df = charger_donnees()

if df is None:
    st.error("""
    ### ❌ Données introuvables

    Lancez d'abord les scripts de collecte et nettoyage :
    ```bash
    python src/collect_data.py
    python src/clean_data.py
    ```
    """)
    st.stop()

# Filtres sidebar
communes_dispo = sorted(df["commune_collectee"].dropna().unique()) if "commune_collectee" in df.columns else []
communes_choisies = st.sidebar.multiselect(
    "🏘️ Communes",
    options=communes_dispo,
    default=communes_dispo[:3] if len(communes_dispo) >= 3 else communes_dispo,
)

parametres_dispo = sorted(df["libelle_parametre"].dropna().unique()) if "libelle_parametre" in df.columns else []
parametres_phares = ["Nitrates", "pH", "Turbidité", "Escherichia coli", "Nitrites"]
parametres_defaut = [p for p in parametres_phares if p in parametres_dispo]
parametres_choisis = st.sidebar.multiselect(
    "🧪 Paramètres",
    options=parametres_dispo,
    default=parametres_defaut if parametres_defaut else parametres_dispo[:3],
)

if "annee" in df.columns:
    annees = sorted(df["annee"].dropna().unique())
    annee_min, annee_max = st.sidebar.select_slider(
        "📅 Période",
        options=[int(a) for a in annees],
        value=(int(annees[0]), int(annees[-1])),
    )
else:
    annee_min, annee_max = 2000, 2024

st.sidebar.markdown("---")
st.sidebar.markdown("**Projet Data Science** — Côte-d'Or")
st.sidebar.markdown("*Données : Hub'eau / Ministère Santé*")

# ─── Filtrage des données ─────────────────────────────────────────────────────

df_filtre = df.copy()

if communes_choisies and "commune_collectee" in df.columns:
    df_filtre = df_filtre[df_filtre["commune_collectee"].isin(communes_choisies)]

if parametres_choisis and "libelle_parametre" in df.columns:
    df_filtre = df_filtre[df_filtre["libelle_parametre"].isin(parametres_choisis)]

if "annee" in df.columns:
    df_filtre = df_filtre[
        (df_filtre["annee"] >= annee_min) & (df_filtre["annee"] <= annee_max)
    ]

# ─── En-tête ──────────────────────────────────────────────────────────────────

st.title("💧 Qualité de l'Eau Potable — Côte-d'Or")
st.markdown("Analyse des résultats du contrôle sanitaire réglementaire (API Hub'eau)")
st.markdown("---")

# ─── Métriques résumé ─────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🔬 Analyses totales", f"{len(df_filtre):,}".replace(",", " "))

with col2:
    if "commune_collectee" in df_filtre.columns:
        st.metric("🏘️ Communes", df_filtre["commune_collectee"].nunique())

with col3:
    if "libelle_parametre" in df_filtre.columns:
        st.metric("🧪 Paramètres", df_filtre["libelle_parametre"].nunique())

with col4:
    if "conforme" in df_filtre.columns:
        taux = df_filtre["conforme"].mean() * 100
        if not np.isnan(taux):
            couleur = "normal" if taux >= 95 else "inverse"
            st.metric("✅ Taux de conformité", f"{taux:.1f}%")
        else:
            st.metric("✅ Taux de conformité", "N/A")

st.markdown("---")

# ─── Onglets ──────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Évolution temporelle",
    "🏘️ Comparaison communes",
    "⚖️ Conformité",
    "🤖 Machine Learning",
])

# ── Tab 1 : Évolution temporelle ──────────────────────────────────────────────
with tab1:
    st.subheader("Évolution des polluants dans le temps")

    if "annee" in df_filtre.columns and "resultat_numerique" in df_filtre.columns:
        df_trend = (
            df_filtre.groupby(["annee", "libelle_parametre"])["resultat_numerique"]
            .mean()
            .reset_index()
        )
        df_trend.columns = ["Année", "Paramètre", "Valeur moyenne"]

        fig = px.line(
            df_trend,
            x="Année",
            y="Valeur moyenne",
            color="Paramètre",
            markers=True,
            title="Évolution des valeurs moyennes par paramètre",
            labels={"Valeur moyenne": "Concentration moyenne", "Année": "Année"},
        )
        fig.update_layout(hovermode="x unified", height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Saisonnalité
        if "saison" in df_filtre.columns and "mois" in df_filtre.columns:
            st.subheader("Saisonnalité")
            df_saison = (
                df_filtre.groupby(["mois", "libelle_parametre"])["resultat_numerique"]
                .mean()
                .reset_index()
            )
            df_saison.columns = ["Mois", "Paramètre", "Valeur moyenne"]
            noms_mois = {1:"Jan",2:"Fév",3:"Mar",4:"Avr",5:"Mai",6:"Jun",
                         7:"Jul",8:"Aoû",9:"Sep",10:"Oct",11:"Nov",12:"Déc"}
            df_saison["Mois_nom"] = df_saison["Mois"].map(noms_mois)
            df_saison = df_saison.sort_values("Mois")

            fig2 = px.bar(
                df_saison,
                x="Mois_nom",
                y="Valeur moyenne",
                color="Paramètre",
                barmode="group",
                title="Variation saisonnière par paramètre",
            )
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Colonnes 'annee' ou 'resultat_numerique' absentes des données filtrées.")

# ── Tab 2 : Comparaison communes ──────────────────────────────────────────────
with tab2:
    st.subheader("Comparaison entre communes")

    if "commune_collectee" in df_filtre.columns and "resultat_numerique" in df_filtre.columns:
        df_comm = (
            df_filtre.groupby(["commune_collectee", "libelle_parametre"])["resultat_numerique"]
            .mean()
            .reset_index()
        )
        df_comm.columns = ["Commune", "Paramètre", "Valeur moyenne"]

        fig3 = px.bar(
            df_comm,
            x="Commune",
            y="Valeur moyenne",
            color="Paramètre",
            barmode="group",
            title="Valeur moyenne par commune et par paramètre",
        )
        fig3.update_layout(height=450, xaxis_tickangle=-30)
        st.plotly_chart(fig3, use_container_width=True)

        # Boxplot
        st.subheader("Distribution des valeurs par commune")
        parametre_box = st.selectbox(
            "Choisir un paramètre pour le boxplot",
            options=parametres_choisis if parametres_choisis else parametres_dispo[:5],
        )
        df_box = df_filtre[df_filtre["libelle_parametre"] == parametre_box]
        if not df_box.empty:
            fig4 = px.box(
                df_box,
                x="commune_collectee",
                y="resultat_numerique",
                color="commune_collectee",
                title=f"Distribution de : {parametre_box}",
                labels={"resultat_numerique": "Concentration", "commune_collectee": "Commune"},
            )
            fig4.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)
    else:
        st.warning("Données insuffisantes pour la comparaison des communes.")

# ── Tab 3 : Conformité ────────────────────────────────────────────────────────
with tab3:
    st.subheader("Analyse de la conformité sanitaire")

    if "conforme" in df_filtre.columns:
        df_conf = df_filtre.dropna(subset=["conforme"])

        if not df_conf.empty:
            col_a, col_b = st.columns(2)

            with col_a:
                # Taux de conformité par commune
                if "commune_collectee" in df_conf.columns:
                    taux_comm = (
                        df_conf.groupby("commune_collectee")["conforme"]
                        .mean()
                        .reset_index()
                    )
                    taux_comm.columns = ["Commune", "Taux de conformité"]
                    taux_comm["Taux (%)"] = (taux_comm["Taux de conformité"] * 100).round(1)
                    taux_comm = taux_comm.sort_values("Taux (%)")

                    fig5 = px.bar(
                        taux_comm,
                        x="Taux (%)",
                        y="Commune",
                        orientation="h",
                        color="Taux (%)",
                        color_continuous_scale=["red", "orange", "green"],
                        range_color=[85, 100],
                        title="Taux de conformité par commune (%)",
                    )
                    fig5.add_vline(x=95, line_dash="dash", line_color="red",
                                   annotation_text="Seuil 95%")
                    fig5.update_layout(height=400)
                    st.plotly_chart(fig5, use_container_width=True)

            with col_b:
                # Non-conformités par paramètre
                if "libelle_parametre" in df_conf.columns:
                    non_conf = df_conf[df_conf["conforme"] == 0]
                    if not non_conf.empty:
                        nc_param = non_conf["libelle_parametre"].value_counts().head(10).reset_index()
                        nc_param.columns = ["Paramètre", "Non-conformités"]
                        fig6 = px.bar(
                            nc_param,
                            x="Non-conformités",
                            y="Paramètre",
                            orientation="h",
                            color="Non-conformités",
                            color_continuous_scale="Reds",
                            title="Top 10 — Paramètres non conformes",
                        )
                        fig6.update_layout(height=400)
                        st.plotly_chart(fig6, use_container_width=True)
                    else:
                        st.success("🎉 Aucune non-conformité détectée sur la sélection !")

            # Évolution de la conformité dans le temps
            if "annee" in df_conf.columns:
                taux_annee = (
                    df_conf.groupby("annee")["conforme"].mean().reset_index()
                )
                taux_annee.columns = ["Année", "Taux"]
                taux_annee["Taux (%)"] = (taux_annee["Taux"] * 100).round(1)
                fig7 = px.line(
                    taux_annee,
                    x="Année",
                    y="Taux (%)",
                    markers=True,
                    title="Évolution du taux de conformité dans le temps",
                )
                fig7.add_hline(y=95, line_dash="dash", line_color="red",
                               annotation_text="Objectif 95%")
                fig7.update_yaxes(range=[80, 101])
                fig7.update_layout(height=350)
                st.plotly_chart(fig7, use_container_width=True)
        else:
            st.warning("Aucune donnée de conformité disponible pour la sélection.")
    else:
        st.warning("Colonne 'conforme' absente — relancez clean_data.py.")

# ── Tab 4 : Machine Learning ──────────────────────────────────────────────────
with tab4:
    st.subheader("🤖 Résultats du modèle de prédiction")
    st.markdown("*Modèle : Random Forest Classifier — Prédiction de la conformité d'un prélèvement*")

    resultats_ml = charger_resultats_ml()

    if resultats_ml:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🎯 Accuracy", f"{resultats_ml['accuracy']*100:.1f}%")
        with col2:
            st.metric("📈 ROC-AUC", f"{resultats_ml['roc_auc']:.3f}")
        with col3:
            st.metric("🔄 CV Moyenne", f"{resultats_ml['cv_mean']*100:.1f}%")
        with col4:
            st.metric("📊 Données test", f"{resultats_ml['n_test']:,}".replace(",", " "))

        st.markdown("---")

        # Importance des features
        if "importances" in resultats_ml:
            st.subheader("Importance des variables")
            imp = pd.DataFrame(
                list(resultats_ml["importances"].items()),
                columns=["Feature", "Importance"]
            ).sort_values("Importance", ascending=True)

            fig_imp = px.bar(
                imp,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Blues",
                title="Importance de chaque variable dans la prédiction",
            )
            fig_imp.update_layout(height=300)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.info("""
        **Comment interpréter ces résultats ?**
        - **Accuracy** : % de prélèvements correctement classés (conforme / non conforme)
        - **ROC-AUC** : capacité du modèle à distinguer les deux classes (1.0 = parfait)
        - **CV Moyenne** : performance moyenne sur 5 sous-ensembles de validation croisée
        """)
    else:
        st.warning("""
        Aucun résultat ML disponible.

        Lancez d'abord :
        ```bash
        python src/model.py
        ```
        """)

# ─── Pied de page ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "💧 *Données issues du contrôle sanitaire réglementaire — "
    "[Hub'eau / Ministère de la Santé](https://hubeau.eaufrance.fr)*"
)
