# Projet 3 — Scoring de crédit avec texte synthétique

Cette version garde le vrai résultat `default` du jeu German Credit. Les textes sont synthétiques. Le script qui les produit ne lit jamais cette cible. Le dossier `../final/` conserve la version originale.

## Parcours simple

1. `notebooks/01_donnees_preparation_exploration.ipynb` lit les 1 000 dossiers, transforme la cible en 0/1, vérifie les données et charge la partition stratifiée train/validation/test (60/20/20).
2. `generate_texts.py` génère les descriptions en local avec Ollama et Qwen. Les textes déjà générés sont dans `data/texts.csv`. Le style est construit à partir de quelques variables observées et de bruit; il n'est pas un facteur caché causal.
3. `notebooks/02_audit_textes_embeddings.ipynb` contrôle les textes, charge les vecteurs MiniLM et MPNet, puis ajuste la standardisation et PCA sur le train seulement.
4. `notebooks/03_modeles_evaluation_calibration.ipynb` compare la logistique WoE, XGBoost et LightGBM, avec et sans texte. La validation choisit le modèle. Le notebook calibre les probabilités et règle le seuil avec le coût 5:1. Le test est réservé aux résultats finaux et ne sert ni à ajuster le modèle ni à choisir le seuil.
5. `notebooks/04_interpretation_equite_synthese.ipynb` rassemble les résultats et discute les écarts descriptifs par sexe et âge ainsi que l'usage de `personal_status`.
6. `notebooks/05_comparaison_bootstrap_fiabilite.ipynb` compare la logistique WoE tabulaire à la même logistique avec MiniLM/PCA16 sur les mêmes observations test, avec bootstrap apparié et courbe de fiabilité.
7. `notebooks/06_shap_texte_xgboost.ipynb` explique un candidat XGBoost avec texte par SHAP global et local. SHAP décrit ce modèle; il ne mesure pas le gain dû au texte.

Les colonnes descriptives comme `checking_status_txt` ne sont pas des entrées du modèle. Les codes originaux sont utilisés pour les variables catégorielles. Le texte généré, lui, est encodé en vecteurs puis en composantes `txt_00`, `txt_01`, etc.

## Résultat principal

La sélection sur validation retient la logistique WoE tabulaire (AUC 0,735). Sur le test, l'AUC est 0,815 et le Brier calibré par Platt est 0,155. Dans la comparaison appariée, la logistique avec MiniLM donne une AUC de 0,816. Le gain d'AUC est de 0,001, avec un intervalle bootstrap à 95 % de −0,022 à 0,024. Ces résultats ne démontrent pas de gain fiable du texte. Il faut présenter cela comme le résultat obtenu, sans prétendre que le texte améliore le score.

## Lien avec la consigne sur le facteur latent

La consigne décrit un facteur latent qui influence le texte et aussi le défaut. La version de génération retenue ici évite la fuite de cible, mais son proxy de style dépend de variables observées et de bruit; il ne cause pas la vraie cible German Credit. Il faut expliquer cette limite au professeur. Les résultats portent sur la vraie cible, mais ils ne valident pas une influence causale d'un facteur latent. Une cible simulée pourrait illustrer cette idée séparément, mais ne remplacerait pas les résultats German Credit.

## Consignes couvertes

- Exploration et séparation stratifiée avant l'ajustement des prétraitements.
- Baseline logistique WoE, plus XGBoost et LightGBM.
- Deux encodeurs de phrases, PCA 16/64 et comparaison avec/sans texte.
- Pondération des classes, seuil selon le coût 5:1, calibration Platt et isotonic.
- AUC, Gini, KS, Brier, bootstrap, courbe de fiabilité et analyse d'équité descriptive.
- Interprétabilité par permutation et SHAP.
- Déploiement de démonstration avec Streamlit.

## Lancer l'application

Depuis ce dossier, dans l'environnement où les dépendances sont installées:

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application charge le modèle final sélectionné. Comme la validation a retenu le modèle tabulaire, le score affiché n'utilise pas de texte.
