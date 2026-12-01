# Phish or Legit — Lab 04

Application Streamlit de classification pédagogique de messages phishing/légitimes à partir du dataset synthétique fourni.

## Fonctionnalités
- Saisie de message et classification.
- Score du modèle Logistic Regression.
- Curseur de seuil (mise à jour immédiate de la classe prédite).
- Explication par contributions TF-IDF × coefficients : contributions positives et négatives.
- Quatre exemples sélectionnés automatiquement dans le jeu de test : deux phishing et deux légitimes, dont des cas réellement mal classés au seuil 0.5.
- Notice de limitation visible dans l'application.

## Installation et lancement (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Évaluation
Depuis la racine du projet :
```powershell
python -m src.evaluate
```
Les résultats sont enregistrés dans `results/`.

## Déploiement Streamlit Community Cloud
1. Pousser tout le dossier sur GitHub.
2. Ouvrir https://share.streamlit.io/
3. Connecter le dépôt et choisir `app.py`.
4. Vérifier l'application dans une fenêtre privée.

## Livrables
- `app.py` et `src/` : application et pipeline.
- `data/messages.csv` : dataset fourni.
- `report/rapport_lab04.pdf` : rapport d'une page.
- `screenshots/` : dossier destiné aux deux captures réelles de l'application après lancement/déploiement.

## Limites
Dataset synthétique, marques fictives, performances non garanties sur de vrais messages. L'application aide une décision humaine et ne bloque/supprime aucun message.
