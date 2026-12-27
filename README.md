# Projet 3 — Scoring de crédit enrichi par les descriptions textuelles des prêts

Projet de Machine Learning • École Mohammadia d’Ingénieurs (EMI)

## Équipe

- Yahya Bakhri
- Mohamed Amine Labib
- Ibrahim Ben Hassane

**Encadrant** — Professeur Youssef Lamrani Alaoui

**Cours** — Introduction aux techniques de Machine Learning

## Présentation du projet

Ce projet étudie la prédiction du défaut de crédit à partir des données German Credit et de descriptions synthétiques des prêts. Nous comparons une régression logistique WoE, XGBoost et LightGBM avec et sans texte.

Les textes sont générés avec Qwen via Ollama. MiniLM et MPNet produisent les représentations numériques, puis la PCA réduit leur dimension. L’évaluation comprend la calibration, les métriques de discrimination, le bootstrap et l’interprétation SHAP.

## Accès au projet

- [Dépôt GitHub](https://github.com/yahyabakhri-rgb/credit-scoring-text-tabular)
- [Application Streamlit en ligne](https://credit-scoring-text-tabular-d8qtadgka9waugmykncukd.streamlit.app)

## Contenu du dossier

| Élément | Contenu |
|---|---|
| `app.py` | Entrée conservée à la racine pour le déploiement Streamlit |
| `Projet/app.py` | Code de l’application de démonstration |
| `Projet/notebooks/` | Six notebooks, de la préparation des données à SHAP |
| `Projet/data/` | Données, textes synthétiques, partitions et vecteurs NumPy |
| `Projet/outputs/` | Modèle enregistré, métriques, prédictions et graphiques |
| `docs(rapport:presentation)/` | Présentation et rapport du projet |
| `Projet/generate_texts.py` | Génération locale des descriptions avec Ollama |
| `requirements.txt` | Dépendances installées par Streamlit Community Cloud |
| `Projet/requirements.txt` | Dépendances de l’application pour un lancement local |
| `Projet/requirements-notebooks.txt` | Dépendances des analyses |

## Lancer l’application en local

Depuis la racine du dépôt, avec Python 3.12 recommandé

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Projet/requirements.txt
python -m streamlit run app.py
```

Pour reprendre les analyses, installer `Projet/requirements-notebooks.txt` dans un environnement dédié et ouvrir les notebooks de `Projet/notebooks/` de `01` à `06`. Les données, embeddings et résultats sont déjà enregistrés.

## Résultat principal

La logistique WoE tabulaire obtient une AUC de 0,815 et un score de Brier de 0,155 après calibration sur le test. L’ajout de MiniLM donne un gain d’AUC de 0,001, avec un intervalle bootstrap à 95 % de −0,022 à +0,024. Aucun gain fiable du texte n’a été établi dans cette expérience.

L’application utilise le modèle tabulaire retenu sur la validation. Elle sert à la démonstration académique.
