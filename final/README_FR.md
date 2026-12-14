# Dossier final — Projet 3 : scoring de crédit enrichi par texte

## Organisation

- `notebooks/00_notebook_original_archive.ipynb` : archive intacte du notebook fourni.
- `notebooks/01_donnees_preparation_exploration.ipynb` : import brut, cible, décodage, qualité et partition.
- `notebooks/02_audit_textes_embeddings.ipynb` : audit des textes déjà générés et comparaison des embeddings/PCA.
- `notebooks/03_modeles_evaluation_calibration.ipynb` : WoE, XGBoost, LightGBM, calibration, seuil, test et export.
- `notebooks/04_interpretation_equite_synthese.ipynb` : écarts chiffrés d’équité, discussion de `personal_status` et trame orale.
- `notebooks/05_comparaison_bootstrap_fiabilite.ipynb` : comparaison tabulaire/texte sur test, IC bootstrap appariés et courbe de fiabilité.
- `notebooks/06_shap_texte_xgboost.ipynb` : TreeExplainer XGBoost, attribution agrégée du bloc texte, beeswarm et trois explications locales.
- `app.py` : interface Streamlit structurée avec formulaire par thèmes, exemple synthétique, score calibré et indicateurs du modèle; elle encode le texte saisi sans le générer.
- `data/` : données UCI, données décodées, textes déjà générés, partition et embeddings sauvegardés.
- `outputs/` : modèle exporté, résultats de test et rapports.

## Ordre de travail

1. Ouvrir les notebooks dans l’ordre 01 → 02 → 03 → 04 → 05 → 06. L’archive 00 est conservée pour référence et n’est pas nécessaire à l’exécution.
2. Le notebook 03 choisit le modèle sur validation, calcule calibration et seuil par prédictions hors-échantillon sur train + validation, réentraîne sur tout le développement et évalue une fois sur test.
3. Pour lancer Streamlit depuis ce dossier : `streamlit run app.py`. Le premier lancement peut charger le modèle MiniLM indiqué dans `requirements.txt`.

Aucun notebook ne lance Ollama et aucun texte n’est régénéré. Les dépendances se trouvent dans `requirements.txt`; SHAP est nécessaire au notebook 06.

## Résumé des données et limites

Le jeu Statlog German Credit de l’UCI contient 1 000 clients; 700 non-défauts et 300 défauts. Le projet utilise 60 % train, 20 % validation, 20 % test. Les textes sont synthétiques et leur facteur latent inclut la cible défaut : tout gain lié au texte doit être présenté comme un résultat de simulation, non comme une preuve sur des récits réels. L’audit relève aussi que certains textes dépassent la consigne de 2 à 4 phrases; ils sont conservés sans régénération.

Référence : Hofmann (1994), UCI Statlog (German Credit Data), DOI 10.24432/C5NC77, CC BY 4.0.
