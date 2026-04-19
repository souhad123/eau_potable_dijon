# 💧 Analyse de la Qualité de l'Eau Potable en Côte-d'Or (21)

Projet d'analyse de données sur la qualité de l'eau potable dans le département de la Côte-d'Or, basé sur les données officielles du Ministère de la Santé (via l'API Hub'eau).

## 🎯 Objectifs

- Collecter automatiquement les données d'analyses sanitaires via l'API Hub'eau
- Nettoyer et préparer les données pour l'analyse
- Explorer les tendances (nitrates, pH, pesticides, turbidité) sur plusieurs années
- Identifier les communes avec le plus de non-conformités
- Entraîner un modèle de Machine Learning pour prédire la conformité d'un prélèvement
- Visualiser les résultats dans un dashboard interactif Streamlit

## 🗂️ Structure du projet

```
eau_potable_dijon/
│
├── data/
│   ├── raw/          ← données brutes téléchargées (ignorées par git)
│   └── clean/        ← données nettoyées (ignorées par git)
│
├── notebooks/
│   └── exploration.ipynb   ← analyse exploratoire interactive
│
├── src/
│   ├── collect_data.py     ← collecte via API Hub'eau
│   ├── clean_data.py       ← nettoyage et préparation
│   └── model.py            ← modèle Machine Learning
│
├── app.py                  ← dashboard Streamlit
├── requirements.txt        ← dépendances Python
└── README.md
```

## 📦 Installation

```bash
# 1. Cloner le projet
git clone https://github.com/TON_USERNAME/eau_potable_dijon.git
cd eau_potable_dijon

# 2. Créer et activer l'environnement virtuel
python3 -m venv env
source env/bin/activate  # Linux/Mac
# env\Scripts\activate   # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

## 🚀 Utilisation

### Étape 1 — Collecter les données
```bash
python src/collect_data.py
```

### Étape 2 — Nettoyer les données
```bash
python src/clean_data.py
```

### Étape 3 — Entraîner le modèle ML
```bash
python src/model.py
```

### Étape 4 — Lancer le dashboard
```bash
streamlit run app.py
```

### Analyse exploratoire (Jupyter)
```bash
jupyter notebook notebooks/exploration.ipynb
```

## 📊 Sources de données

| Source | Description | Lien |
|--------|-------------|------|
| **Hub'eau** | API officielle du Ministère de la Santé | [hubeau.eaufrance.fr](https://hubeau.eaufrance.fr/page/api-qualite-eau-potable) |
| **data.gouv.fr** | Portail open data national | [data.gouv.fr](https://www.data.gouv.fr) |
| **SISE-Eaux** | Système d'information sanitaire eau | [sante.gouv.fr](https://www.sante.gouv.fr) |

## 🧰 Technologies utilisées

- **Python 3.10+**
- **pandas / numpy** — manipulation des données
- **requests** — appels API REST
- **matplotlib / seaborn** — visualisations statiques
- **scikit-learn** — Machine Learning
- **plotly** — graphiques interactifs
- **folium** — cartographie
- **streamlit** — dashboard web

## 📈 Résultats principaux

- Analyse de **+150 000 prélèvements** sur la Côte-d'Or
- Suivi des polluants : nitrates, pH, turbidité, pesticides
- Taux de conformité par commune et par année
- Modèle Random Forest avec **accuracy > 90%** pour prédire la conformité
- Dashboard interactif avec carte et graphiques filtrables

## 👤 Auteur

**Chenouf** — Projet réalisé dans le cadre d'une formation Data Science

---
*Données publiques issues du contrôle sanitaire réglementaire — Ministère des Solidarités et de la Santé*
