# Scoring de crédit enrichi par le texte

Projet de machine learning sur German Credit. Le projet compare une régression logistique WoE, XGBoost et LightGBM avec et sans descriptions synthétiques.

## Lancer l’application Streamlit

Depuis la racine du dépôt, avec Python 3.12 recommandé

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Le modèle enregistré est une logistique WoE tabulaire. L’application affiche la probabilité de défaut et la décision au seuil retenu. Elle constitue une démonstration académique.

Si `.venv` existe déjà, lancer directement `.venv/bin/python -m streamlit run app.py` sur macOS ou Linux. Cette commande utilise l’environnement du projet même si Conda est actif.

## Structure

- `app.py` et `.streamlit/config.toml` — application et configuration du thème.
- `data/` — données German Credit, textes synthétiques, partition, facteurs de style et embeddings NumPy (`.npy`).
- `notebooks/` — six étapes, de la préparation à l’interprétation SHAP.
- `generate_texts.py` — génération locale des textes avec Ollama et Qwen.
- `outputs/` — modèle `joblib`, métriques, prédictions et graphiques.
- [Présentation complète](docs/Soutenance.pdf) — les trois parties avec code, mathématiques et graphiques.

## Reproduire les analyses

Les données, embeddings et résultats sont déjà fournis. Pour réexécuter les notebooks, installer les dépendances supplémentaires dans un environnement dédié

```bash
python -m pip install -r requirements-notebooks.txt
python -m pip install jupyter
jupyter notebook
```

Ouvrir les notebooks dans l’ordre de `01` à `06`. La génération de nouveaux textes exige Ollama et le modèle `qwen2.5:3b`. Les textes fournis sont synthétiques. Le facteur de style est construit à partir de variables observées et de bruit, sans utiliser la cible pour générer les textes.

## Résultats

Sur 200 dossiers de test, la logistique tabulaire atteint une AUC de 0,815 et un Brier calibré de 0,155. Le gain d’AUC de la variante MiniLM est de 0,001, avec un intervalle bootstrap à 95 % de −0,022 à +0,024. Aucun gain fiable du texte n’a été établi.

## Déploiement

Sur Streamlit Community Cloud, sélectionner ce dépôt, la branche `yahya` et `app.py` comme point d’entrée. Choisir Python 3.12 dans les paramètres avancés avant le déploiement. Le fichier `requirements.txt` contient les dépendances de l’application tabulaire.
