from pathlib import Path
# Charger XGBoost avant PyTorch (importé par sentence-transformers) pour éviter
# un conflit natif lors du chargement du modèle sauvegardé sous macOS/Conda.
import xgboost
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Configuration générale
st.set_page_config(
    page_title="Scoring de crédit | Projet ML",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "outputs" / "credit_scoring_bundle.joblib"
DATA_PATH = ROOT / "data" / "german_decoded.csv"
TEXT_PATH = ROOT / "data" / "texts.csv"
METRICS_PATH = ROOT / "outputs" / "test_metrics.csv"

LABELS = {
    "checking_status": {
        "A11": "Solde inférieur à 0 DM", "A12": "Solde de 0 à 200 DM",
        "A13": "Solde supérieur à 200 DM", "A14": "Pas de compte courant",
    },
    "credit_history": {
        "A30": "Aucun crédit ou crédits remboursés", "A31": "Crédits de cette banque remboursés",
        "A32": "Crédits existants remboursés jusqu’ici", "A33": "Retards de paiement antérieurs",
        "A34": "Compte critique ou crédits ailleurs",
    },
    "purpose": {
        "A40": "Voiture neuve", "A41": "Voiture d’occasion", "A42": "Mobilier ou équipement",
        "A43": "Radio ou télévision", "A44": "Électroménager", "A45": "Réparations",
        "A46": "Études", "A47": "Vacances", "A48": "Reconversion",
        "A49": "Activité d’entreprise", "A410": "Autre motif",
    },
    "savings": {
        "A61": "Moins de 100 DM", "A62": "100 à 500 DM", "A63": "500 à 1 000 DM",
        "A64": "Plus de 1 000 DM", "A65": "Inconnu ou aucun compte d’épargne",
    },
    "employment": {
        "A71": "Sans emploi", "A72": "Moins d’un an", "A73": "1 à 4 ans",
        "A74": "4 à 7 ans", "A75": "7 ans ou plus",
    },
    "personal_status": {
        "A91": "Homme divorcé ou séparé", "A92": "Femme mariée, divorcée ou séparée",
        "A93": "Homme célibataire", "A94": "Homme marié ou veuf", "A95": "Femme célibataire",
    },
    "other_debtors": {"A101": "Aucun", "A102": "Co-emprunteur", "A103": "Garant"},
    "property": {
        "A121": "Immobilier", "A122": "Épargne logement ou assurance-vie",
        "A123": "Voiture ou autre bien", "A124": "Aucun bien connu",
    },
    "other_installments": {"A141": "Banque", "A142": "Magasins", "A143": "Aucun"},
    "housing": {"A151": "Location", "A152": "Propriétaire", "A153": "Logé gratuitement"},
    "job": {
        "A171": "Sans emploi ou non qualifié non-résident", "A172": "Non qualifié résident",
        "A173": "Employé qualifié", "A174": "Cadre, indépendant ou hautement qualifié",
    },
    "telephone": {"A191": "Non", "A192": "Oui"},
    "foreign_worker": {"A201": "Oui", "A202": "Non"},
}

NUMERIC_LABELS = {
    "duration": ("Durée du crédit", "Mois"),
    "credit_amount": ("Montant demandé", "DM"),
    "installment_rate": ("Taux de mensualité", "% du revenu disponible"),
    "residence_since": ("Ancienneté du logement", "Années"),
    "age": ("Âge", "Années"),
    "existing_credits": ("Crédits existants dans cette banque", "Nombre"),
    "num_dependents": ("Personnes à charge", "Nombre"),
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px;}
.hero {padding: 1.2rem 1.4rem; border-radius: 14px; background: linear-gradient(110deg,#eff6ff,#f7fbff); border: 1px solid #dbeafe; margin-bottom: 1rem;}
.hero-kicker {color:#315b87; font-size:.82rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}
.small-muted {color:#64748b; font-size:.9rem;}
div[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:.75rem 1rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle(path_string):
    return joblib.load(path_string)


@st.cache_data
def load_data(path_string):
    return pd.read_csv(path_string)


@st.cache_data
def load_metrics(path_string):
    path = Path(path_string)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_resource
def load_encoder(model_name):
    # Charger PyTorch seulement si le modèle choisi utilise réellement le texte.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def calibrate_probability(bundle, probabilities):
    """Appliquer la calibration enregistrée avec le modèle."""
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    if bundle["calibration_method"] == "sigmoid":
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        return bundle["calibrator"].predict_proba(logits)[:, 1]
    return bundle["calibrator"].predict(p)


def format_category(column, code):
    code = str(code)
    return LABELS.get(column, {}).get(code, code)


def predict_default(bundle, values, narrative):
    """Apply the selected model and encode text only when the model uses it."""
    row = pd.DataFrame([{column: values[column] for column in bundle["tabular_columns"]}],
                       columns=bundle["tabular_columns"])
    if bundle["encoder"] is not None:
        encoder = load_encoder(bundle["encoder_name"])
        embedding = encoder.encode([narrative], normalize_embeddings=True)
        embedding = bundle["embedding_scaler"].transform(embedding)
        components = bundle["pca"].transform(embedding)
        for index in range(bundle["n_components"]):
            row[f"txt_{index:02d}"] = components[:, index]

    if bundle["kind"] == "woe":
        numeric = pd.DataFrame(
            bundle["scaler"].transform(row[bundle["numeric_columns"]]),
            columns=bundle["numeric_columns"],
        )
        categorical = pd.DataFrame()
        for column in bundle["categorical_columns"]:
            categorical[f"{column}_woe"] = (
                row[column].fillna("__MISSING__").astype(str)
                .map(bundle["woe_maps"][column]).fillna(bundle["global_woe"]).astype(float)
            )
        raw_probability = bundle["model"].predict_proba(pd.concat([numeric, categorical], axis=1))[:, 1]
    else:
        raw_probability = bundle["model"].predict_proba(row)[:, 1]

    probability = float(calibrate_probability(bundle, raw_probability)[0])
    predicted_class = int(probability >= bundle["threshold"])
    return probability, predicted_class


def populate_example(bundle, data, text_path):
    """Préremplir un exemple pédagogique à partir d'une ligne déjà disponible."""
    st.session_state.pop("prediction_result", None)
    sample = data.iloc[0]
    for column in bundle["tabular_columns"]:
        st.session_state[f"input_{column}"] = int(sample[column]) if column in NUMERIC_LABELS else str(sample[column])
    if bundle["encoder"] is not None:
        sample_texts = pd.read_csv(text_path)
        st.session_state["input_narrative"] = str(sample_texts.iloc[0]["text"])
    st.session_state["is_example"] = True


# Vérifier que les fichiers du modèle sont présents avant d’afficher le formulaire.
missing = [path for path in (BUNDLE_PATH, DATA_PATH, TEXT_PATH) if not path.exists()]
if missing:
    st.error("Il manque des fichiers nécessaires au modèle. Exécutez d’abord les notebooks 01 à 03.")
    st.code("\n".join(str(path) for path in missing))
    st.stop()

try:
    bundle = load_bundle(str(BUNDLE_PATH))
    data = load_data(str(DATA_PATH))
    metrics = load_metrics(str(METRICS_PATH))
except Exception as error:
    st.error("Le modèle ou les données n’ont pas pu être chargés.")
    with st.expander("Détail technique"):
        st.code(str(error))
    st.stop()

st.markdown("""
<div class="hero">
  <div class="hero-kicker">Projet de Machine Learning · démonstration académique</div>
  <h1 style="margin:.35rem 0 .45rem 0;">Scoring de crédit — modèle tabulaire</h1>
  <div class="small-muted">Saisissez les caractéristiques du crédit. Le modèle final utilise les variables tabulaires; l’expérience avec texte est comparée dans les notebooks.</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("À propos du modèle")
    st.write(f"**Modèle :** {bundle['selected_model']}")
    uses_text = bundle["encoder"] is not None
    st.write(f"**Variables :** {'tabulaires + texte' if uses_text else 'tabulaires uniquement'}")
    encoder_label = bundle['encoder_name'].split('/')[-1] if bundle['encoder_name'] else 'Aucun (modèle tabulaire)'
    st.write(f"**Encodeur :** {encoder_label}")
    st.metric("Seuil de classification", f"{bundle['threshold']:.2f}")
    if not metrics.empty:
        calibrated = metrics.loc[metrics["probabilities"] == "Platt/sigmoid"]
        if not calibrated.empty:
            m1, m2 = st.columns(2)
            m1.metric("AUC test", f"{calibrated.iloc[0]['AUC']:.3f}")
            m2.metric("Brier test", f"{calibrated.iloc[0]['Brier']:.3f}")
    st.divider()
    st.caption("Données d’entraînement : German Credit, 1 000 observations. Les descriptions textuelles du projet sont synthétiques.")
    st.caption("Le modèle utilise aussi la variable de situation personnelle du jeu historique. Les résultats par sous-groupe sont présentés dans le notebook 04.")

# Exemple de démonstration, clairement identifié comme synthétique.
example_col, status_col = st.columns([1, 3])
with example_col:
    if st.button("Charger un exemple", width="stretch"):
        populate_example(bundle, data, TEXT_PATH)
        st.rerun()
with status_col:
    if st.session_state.get("is_example", False):
        st.info("Exemple chargé depuis les données du projet. Le texte de cet exemple est synthétique.")
    else:
        st.caption("Vous pouvez remplir le formulaire manuellement ou charger l’exemple pédagogique.")

st.subheader("Demande de crédit")
st.markdown("Les plages numériques sont limitées aux valeurs observées dans les données d’entraînement.")

categorical_groups = {
    "Compte et crédit": ["checking_status", "credit_history", "purpose", "other_debtors", "other_installments"],
    "Situation financière et logement": ["savings", "employment", "property", "housing", "job"],
    "Profil": ["personal_status", "telephone", "foreign_worker"],
}

# Valeurs par défaut placées dans session_state avant la création des widgets :
# on évite ainsi l'avertissement Streamlit « default value + Session State API ».
numeric_cols = [column for column in bundle["tabular_columns"] if column not in bundle["categorical_columns"]]
for column in bundle["categorical_columns"]:
    st.session_state.setdefault(f"input_{column}", str(data[column].mode().iloc[0]))
for column in numeric_cols:
    st.session_state.setdefault(f"input_{column}", int(round(data[column].median())))

values = {}
with st.form("credit_application", clear_on_submit=False):
    tab_credit, tab_situation, tab_profile = st.tabs(list(categorical_groups))
    for tab, (group_name, columns) in zip((tab_credit, tab_situation, tab_profile), categorical_groups.items()):
        with tab:
            left, right = st.columns(2)
            for index, column in enumerate(columns):
                options = sorted(data[column].dropna().astype(str).unique())
                labels = {code: format_category(column, code) for code in options}
                target = left if index % 2 == 0 else right
                with target:
                    selected = st.selectbox(
                        column.replace("_", " ").capitalize(), options,
                        format_func=lambda code, labels=labels: labels.get(code, code),
                        key=f"input_{column}",
                    )
                values[column] = selected

    st.markdown("#### Montant et durée")
    numeric_layout = st.columns(3)
    for index, column in enumerate(numeric_cols):
        label, unit = NUMERIC_LABELS.get(column, (column.replace("_", " ").capitalize(), ""))
        minimum = int(data[column].min())
        maximum = int(data[column].max())
        step = 50 if column == "credit_amount" else 1
        with numeric_layout[index % len(numeric_layout)]:
            values[column] = st.number_input(
                label, min_value=minimum, max_value=maximum, step=step,
                help=f"Valeur observée dans le jeu d’entraînement ({minimum}–{maximum} {unit}).",
                key=f"input_{column}",
            )

    narrative = ""
    if bundle["encoder"] is not None:
        st.markdown("#### Motif du prêt")
        narrative = st.text_area(
            "Décrivez le motif en quelques phrases", key="input_narrative",
            height=130, max_chars=1500,
            placeholder="Ex. : Je souhaite financer un équipement nécessaire à mon activité…",
            help="Le texte est encodé par le modèle du projet.",
        )
    else:
        st.info("La validation a retenu le modèle tabulaire. Le texte a été comparé, mais n’est pas utilisé pour ce score.")
    submitted = st.form_submit_button("Calculer le score", type="primary", width="stretch")

if submitted:
    # Éviter d'afficher un ancien score si la nouvelle demande est incomplète.
    st.session_state.pop("prediction_result", None)
    if bundle["encoder"] is not None and (not narrative or not narrative.strip()):
        st.error("Saisissez un motif de prêt avant de calculer le score.")
    else:
        try:
            with st.spinner("Encodage du texte et calcul du score…"):
                probability, predicted_class = predict_default(bundle, values, narrative.strip())
            st.session_state["prediction_result"] = {
                "probability": probability,
                "predicted_class": predicted_class,
                "threshold": float(bundle["threshold"]),
            }
            st.session_state["is_example"] = False
        except Exception as error:
            st.error("Le score n’a pas pu être calculé. Vérifiez le texte et les valeurs saisies.")
            with st.expander("Détail technique"):
                st.code(str(error))

result = st.session_state.get("prediction_result")
if result:
    st.divider()
    st.subheader("Résultat")
    score_col, class_col, threshold_col = st.columns(3)
    score_col.metric("Probabilité estimée de défaut", f"{result['probability']:.1%}")
    class_col.metric("Classe au seuil du projet", "Défaut" if result["predicted_class"] else "Pas de défaut")
    threshold_col.metric("Seuil appliqué", f"{result['threshold']:.2f}")
    st.progress(float(np.clip(result["probability"], 0, 1)))
    st.caption("Le seuil est choisi selon le coût pédagogique du projet : un faux négatif coûte cinq fois plus qu’un faux positif. Une classe prédite ne constitue pas une décision réelle de prêt.")

st.divider()
st.caption("Démonstration pédagogique — données historiques et textes synthétiques. Le score n’est ni une recommandation financière ni une décision de crédit réelle.")
