"""Phish or Legit — Streamlit application for Lab 04."""
import html
import streamlit as st
import pandas as pd
from src.pipeline import load_data, split, make_pipeline, contributions

st.set_page_config(page_title="Phish or Legit", page_icon="🛡️", layout="wide")
st.title("🛡️ Phish or Legit?")
st.caption("Détection pédagogique de messages de phishing — données synthétiques")

@st.cache_resource
def load_model_and_examples():
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)
    model = make_pipeline("lr").fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    test = pd.DataFrame({"text": list(X_test), "truth": list(y_test), "score": scores})
    test["pred"] = (test["score"] >= 0.35).astype(int)
    # Build two examples of each class, including an actual false negative and false positive.
    examples = []
    for truth, title in [(1, "Phishing"), (0, "Legitime")]:
        subset = test[test.truth == truth]
        wrong = subset[subset.pred != truth]
        right = subset[subset.pred == truth]
        if len(wrong):
            r = wrong.iloc[0]
            examples.append((f"{title} — exemple mal classé", r.text))
        if len(right):
            r = right.iloc[0]
            examples.append((f"{title} — exemple correctement classé", r.text))
    return model, examples

model, examples = load_model_and_examples()
example_labels = ["— Choisir un exemple —"] + [x[0] for x in examples]
selected = st.selectbox("Exemples de messages (2 phishing, 2 légitimes)", example_labels)
default_text = ""
if selected != example_labels[0]:
    default_text = next(msg for label, msg in examples if label == selected)
if "message_input" not in st.session_state:
    st.session_state.message_input = default_text
if st.session_state.get("last_selected_example") != selected:
    if selected != example_labels[0]:
        st.session_state.message_input = default_text
    st.session_state.last_selected_example = selected

left, right = st.columns([3, 1])
with left:
    message = st.text_area("Saisissez ou collez un message :", key="message_input", height=150,
                           placeholder="Collez ici le texte d'un SMS ou d'un e-mail…")
with right:
    st.markdown("### Seuil de décision")
    threshold = st.slider("Seuil phishing", min_value=0.05, max_value=0.95, value=0.35,
                          step=0.05, help="La prédiction change immédiatement lorsque le seuil change.")
    st.metric("Seuil actuel", f"{threshold:.2f}")

if message.strip():
    score = float(model.predict_proba([message])[0][1])
    predicted = "Phishing" if score >= threshold else "Legitime"
    st.divider()
    a, b, c = st.columns(3)
    with a:
        if predicted == "Phishing":
            st.error(f"⚠️ Classe prédite : {predicted}")
        else:
            st.success(f"✅ Classe prédite : {predicted}")
    with b:
        st.metric("Score du classificateur (phishing)", f"{score:.3f}")
    with c:
        st.metric("Seuil appliqué", f"{threshold:.2f}")
    st.caption("Le score est la sortie du modèle Logistic Regression. Il ne doit pas être interprété comme une probabilité parfaitement calibrée.")

    st.subheader("Explication par caractéristiques")
    contrib = contributions(model, message)
    positive = [(k, v) for k, v in contrib.items() if v > 0]
    negative = [(k, v) for k, v in contrib.items() if v < 0]
    colp, coln = st.columns(2)
    with colp:
        st.markdown("**Caractéristiques qui augmentent le score phishing**")
        if positive:
            st.dataframe(pd.DataFrame(positive[:8], columns=["Caractéristique", "Contribution log-odds"]).round(4),
                         use_container_width=True, hide_index=True)
        else:
            st.info("Aucune contribution positive détectée.")
    with coln:
        st.markdown("**Caractéristiques qui diminuent le score phishing**")
        if negative:
            st.dataframe(pd.DataFrame(negative[:8], columns=["Caractéristique", "Contribution log-odds"]).round(4),
                         use_container_width=True, hide_index=True)
        else:
            st.info("Aucune contribution négative détectée.")
    st.caption("Une contribution positive pousse la décision vers phishing ; une contribution négative la pousse vers légitime. Contribution = TF-IDF × coefficient.")
else:
    st.info("Saisissez un message ou choisissez un exemple pour lancer la classification.")

st.divider()
st.warning("This tool supports a human decision and does not block messages by itself. The data is synthetic.")
st.caption("Projet académique — les données sont synthétiques et les marques sont fictives. Ne pas utiliser comme système de sécurité réel.")
