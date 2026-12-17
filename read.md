Bonjour,
Veuillez trouver la description de votre projet ML:
Projet 3 - Scoring de crédit enrichi par les descriptions textuelles des prêts
Objectif : prédire le défaut d'un emprunteur en combinant variables tabulaires et texte libre (motif du prêt rédigé par l'emprunteur).
Données : partie tabulaire en open data — UCI « Default of Credit Card Clients » (30 000 clients, CC BY 4.0) ou UCI « Statlog (German Credit Data) » (1 000 clients, CC BY 4.0). Aucun jeu ouvert ne fournit de texte libre fiable : les élèves génèrent pour chaque client une description synthétique du motif du prêt avec un LIM local (modèle open weights), conditionnée par ses variables et par un facteur de risque latent caché qui influence aussi le défaut.
Démarche :
1. Modèle tabulaire de référence (régression logistique avec WoE, XGBoost).
2. Encoder le texte avec un modèle de type sentence-transformers ; réduire par PCA à 16 64 dimensions.
3. Réentraîner avec texte + tabulaire ; traiter le déséquilibre de classes (pondération, seuil optimisé par coût).
4. Calibrer les probabilités (isotonique, Platt) et analyser l'équité par sous-groupes.
Évaluation : AUC, coefficient de Gini, statistique KS, Brier score ; gain attribuable au texte via SHAF N.B: respecter également les consignes déjà partagées avec vous en ligne(qui sont :Consignes
• Préparation et exploration des données
• Toujours comparer au moins une baseline simple à deux modèles plus avancés, avec validation adaptée (stratifiée, groupée par patient, ou temporelle walk-forward pour la finance).
• Pas de fuite de données : séparation train/validation/test avant tout prétraitement, et pour les séries financières aucun usage d'information future.
• Pour les projets à embeddings : geler le modèle d'encodage, sauvegarder les vecteurs, puis comparer au moins deux encodeurs et une réduction de dimension (PCA ou UMAP).
• Interprétabilité obligatoire : SHAP, importance par permutation ou analyse des erreurs.
• Données : utiliser des jeux en open data, ou des données synthétiques générées par l'équipe
• Déployement de la solution
• Un dépôt Git par équipe, code Python (scikit-learn, LightGBM/GBoost, PyTorch, Hugging Face, Gymnasium,....etc selon le projet).)

