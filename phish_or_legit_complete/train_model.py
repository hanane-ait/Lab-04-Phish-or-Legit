
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)

from data_utils import load_dataset


# ==================================================
# CONFIGURATION DES CHEMINS
# ==================================================

ROOT = Path(__file__).resolve().parent

ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


# ==================================================
# 1. CALCUL DES METRIQUES
# ==================================================

def calculate_metrics(y_true, probabilities, threshold=0.5):
    """Calcule les métriques pour un seuil donné."""

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "brier": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),

        "threshold": float(threshold),
    }


# ==================================================
# 2. SELECTION AUTOMATIQUE DU SEUIL
# ==================================================

def select_threshold(y_val, val_probabilities):
    """
    Teste plusieurs seuils sur les données de validation.

    Sélectionne le seuil ayant le meilleur F1-score.
    En cas d'égalité, choisit celui le plus proche de 0.50.
    """

    thresholds = np.round(
        np.arange(0.20, 0.801, 0.02),
        2
    )

    results = []

    for threshold in thresholds:

        result = calculate_metrics(
            y_val,
            val_probabilities,
            threshold
        )

        results.append(result)

    best = max(
        results,
        key=lambda result: (
            result["f1"],
            -abs(result["threshold"] - 0.50)
        )
    )

    return best, results


# ==================================================
# 3. GENERATION DE L'IMAGE D'EVALUATION
# ==================================================

def save_evaluation_image(report, output_path):
    """
    Génère une image PNG comparant les performances
    de Logistic Regression et Naive Bayes.

    Les métriques affichées sont celles de Validation
    au seuil sélectionné sur Validation.
    """

    models = {
        "Logistic Regression": "logistic",
        "Naive Bayes": "naive_bayes"
    }

    metrics = [
        "Precision",
        "Recall",
        "F1-score",
        "Brier Score"
    ]

    values = {}

    for model_name, model_key in models.items():

        result = report[model_key][
            "validation_metrics_at_selected_threshold"
        ]

        values[model_name] = [
            result["precision"],
            result["recall"],
            result["f1"],
            result["brier"]
        ]

    # Création de la figure
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6)
    )

    # --------------------------------------------------
    # GRAPHIQUE DE COMPARAISON
    # --------------------------------------------------

    x = np.arange(len(metrics))
    width = 0.35

    axes[0].bar(
        x - width / 2,
        values["Logistic Regression"],
        width,
        label="Logistic Regression"
    )

    axes[0].bar(
        x + width / 2,
        values["Naive Bayes"],
        width,
        label="Naive Bayes"
    )

    axes[0].set_title(
        "Model Performance Comparison"
    )

    axes[0].set_ylabel("Score")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        metrics,
        rotation=15
    )

    axes[0].set_ylim(0, 1.1)

    axes[0].legend()
    axes[0].grid(
        axis="y",
        alpha=0.3
    )

    # Afficher les valeurs sur les barres
    for container in axes[0].containers:
        axes[0].bar_label(
            container,
            fmt="%.3f",
            padding=3
        )

    # --------------------------------------------------
    # TABLEAU RECAPITULATIF
    # --------------------------------------------------

    axes[1].axis("off")

    table_data = []

    for model_name, model_key in models.items():

        result = report[model_key][
            "validation_metrics_at_selected_threshold"
        ]

        threshold = report[model_key][
            "threshold_selected_on_validation"
        ]

        table_data.append([
            model_name,
            f"{threshold:.2f}",
            f'{result["precision"]:.3f}',
            f'{result["recall"]:.3f}',
            f'{result["f1"]:.3f}',
            f'{result["brier"]:.3f}'
        ])

    table = axes[1].table(
        cellText=table_data,
        colLabels=[
            "Model",
            "Threshold",
            "Precision",
            "Recall",
            "F1-score",
            "Brier"
        ],
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)

    axes[1].set_title(
        "Optimal Validation Thresholds",
        pad=25
    )

    # --------------------------------------------------
    # TITRE ET SAUVEGARDE
    # --------------------------------------------------

    fig.suptitle(
        "Phish or Legit - Model Evaluation",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nEvaluation image saved: {output_path}"
    )


# ==================================================
# 4. PROGRAMME PRINCIPAL
# ==================================================

def main():

    # --------------------------------------------------
    # ETAPE 1 : CHARGEMENT DU DATASET
    # --------------------------------------------------

    df = load_dataset()

    print("\nNombre total de messages :", len(df))
    print("0 = légitime ; 1 = phishing")

    # --------------------------------------------------
    # ETAPE 2 : SEPARATION TRAIN / VALIDATION / TEST
    # --------------------------------------------------

    X_train_all, X_test, y_train_all, y_test = (
        train_test_split(
            df["text"],
            df["label"],
            test_size=0.15,
            random_state=42,
            stratify=df["label"],
        )
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all,
        y_train_all,
        test_size=0.15 / 0.85,
        random_state=42,
        stratify=y_train_all,
    )

    print("\n===== REPARTITION DES DONNEES =====")

    print(f"Entraînement : {len(X_train)} messages")
    print(f"Validation   : {len(X_val)} messages")
    print(f"Test         : {len(X_test)} messages")

    # --------------------------------------------------
    # ETAPE 3 : CONFIGURATION TF-IDF
    # --------------------------------------------------

    tfidf_options = {
        "ngram_range": (1, 2),
        "max_features": 20000,
        "min_df": 2,
        "lowercase": True,
        "strip_accents": "unicode",
        "sublinear_tf": True,
    }

    # --------------------------------------------------
    # ETAPE 4 : CREATION DES MODELES
    # --------------------------------------------------

    models = {

        "logistic": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(**tfidf_options)
            ),

            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=42,
                )
            ),
        ]),

        "naive_bayes": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(**tfidf_options)
            ),

            (
                "classifier",
                MultinomialNB(alpha=0.3)
            ),
        ]),
    }

    report = {}

    # --------------------------------------------------
    # ETAPE 5 : ENTRAINEMENT ET EVALUATION
    # --------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("ENTRAINEMENT :", name.upper())
        print("=" * 60)

        # Entraînement
        model.fit(X_train, y_train)

        # ==============================================
        # A. VALIDATION
        # ==============================================

        val_probabilities = model.predict_proba(X_val)[:, 1]

        best, validation_results = select_threshold(
            y_val,
            val_probabilities
        )

        selected_threshold = best["threshold"]

        print("\n===== RESULTATS VALIDATION =====")

        validation_df = pd.DataFrame(validation_results)

        print(
            validation_df[
                ["threshold", "precision", "recall", "f1", "brier"]
            ].round(3).to_string(index=False)
        )

        print("\n===== MEILLEUR SEUIL =====")

        print(f"Seuil sélectionné : {selected_threshold:.2f}")
        print(f"Precision : {best['precision']:.3f}")
        print(f"Recall    : {best['recall']:.3f}")
        print(f"F1-score  : {best['f1']:.3f}")
        print(f"Brier     : {best['brier']:.3f}")

        # ==============================================
        # B. TEST
        # ==============================================

        # Le test ne sert pas à choisir le seuil.
        test_probabilities = model.predict_proba(X_test)[:, 1]

        # Résultats avec seuil 0.50
        test_at_05 = calculate_metrics(
            y_test,
            test_probabilities,
            0.50
        )

        # Résultats avec seuil choisi sur Validation
        test_at_selected = calculate_metrics(
            y_test,
            test_probabilities,
            selected_threshold
        )

        # Matrice de confusion au seuil 0.50
        test_predictions_05 = (
            test_probabilities >= 0.50
        ).astype(int)

        cm_at_05 = confusion_matrix(
            y_test,
            test_predictions_05,
            labels=[0, 1]
        )

        # Matrice de confusion au seuil sélectionné
        test_predictions_selected = (
            test_probabilities >= selected_threshold
        ).astype(int)

        cm_at_selected = confusion_matrix(
            y_test,
            test_predictions_selected,
            labels=[0, 1]
        )

        # ==============================================
        # C. AFFICHAGE DES RESULTATS DU TEST
        # ==============================================

        print("\n===== RESULTATS TEST : SEUIL 0.50 =====")

        print(f"Precision : {test_at_05['precision']:.3f}")
        print(f"Recall    : {test_at_05['recall']:.3f}")
        print(f"F1-score  : {test_at_05['f1']:.3f}")
        print(f"Brier     : {test_at_05['brier']:.3f}")

        print("\nMatrice de confusion :")
        print(cm_at_05)

        print("\n===== RESULTATS TEST : SEUIL SELECTIONNE =====")

        print(f"Seuil     : {selected_threshold:.2f}")
        print(f"Precision : {test_at_selected['precision']:.3f}")
        print(f"Recall    : {test_at_selected['recall']:.3f}")
        print(f"F1-score  : {test_at_selected['f1']:.3f}")
        print(f"Brier     : {test_at_selected['brier']:.3f}")

        print("\nMatrice de confusion :")
        print(cm_at_selected)

        # ==============================================
        # D. ENREGISTREMENT DES RESULTATS
        # ==============================================

        report[name] = {

            # Métriques du Test au seuil 0.50
            "precision": test_at_05["precision"],
            "recall": test_at_05["recall"],
            "f1": test_at_05["f1"],
            "brier": test_at_05["brier"],

            # Seuil choisi sur Validation
            "threshold_selected_on_validation": (
                selected_threshold
            ),

            # Métriques de Validation
            "validation_metrics_all_thresholds": (
                validation_results
            ),

            "validation_metrics_at_selected_threshold": best,

            # Métriques du Test
            "test_metrics_at_0_5": test_at_05,

            "test_metrics_at_selected_threshold": (
                test_at_selected
            ),

            # Matrices de confusion
            "test_confusion_matrix_at_0_5": (
                cm_at_05.tolist()
            ),

            "test_confusion_matrix_at_selected_threshold": (
                cm_at_selected.tolist()
            ),
        }

    # --------------------------------------------------
    # ETAPE 6 : PREPARER LES EXEMPLES POUR STREAMLIT
    # --------------------------------------------------

    logistic_probabilities = models[
        "logistic"
    ].predict_proba(X_test)[:, 1]

    test_df = pd.DataFrame({
        "text": X_test.reset_index(drop=True),
        "label": y_test.reset_index(drop=True),
    })

    test_df["pred"] = (
        logistic_probabilities >= 0.50
    ).astype(int)

    examples = []

    choices = [
        ("Phishing — détecté", 1, 1),
        ("Phishing — manqué", 1, 0),
        ("Légitime — bien classé", 0, 0),
        ("Légitime — fausse alerte", 0, 1),
    ]

    for title, true_label, predicted_label in choices:

        rows = test_df[
            (test_df["label"] == true_label)
            & (test_df["pred"] == predicted_label)
        ]

        if not rows.empty:

            row = rows.iloc[0]

            examples.append({
                "example_name": title,
                "text": row["text"],
                "label": int(row["label"]),
                "logistic_prediction": int(row["pred"]),
            })

    # Compléter si certaines catégories sont absentes
    for true_label, title in [
        (1, "Phishing — exemple test"),
        (0, "Légitime — exemple test"),
    ]:

        rows = test_df[test_df["label"] == true_label]

        for _, row in rows.iterrows():

            if len(examples) >= 4:
                break

            if not any(
                item["text"] == row["text"]
                for item in examples
            ):

                examples.append({
                    "example_name": (
                        f"{title} {len(examples) + 1}"
                    ),
                    "text": row["text"],
                    "label": int(row["label"]),
                    "logistic_prediction": int(row["pred"]),
                })

        if len(examples) >= 4:
            break

    # Assurer des noms d'exemples uniques
    used_names = set()

    for example in examples:

        base_name = example["example_name"]
        suffix = 2

        while example["example_name"] in used_names:

            example["example_name"] = (
                f"{base_name} ({suffix})"
            )

            suffix += 1

        used_names.add(example["example_name"])

    # --------------------------------------------------
    # ETAPE 7 : SAUVEGARDER LES MODELES ET RESULTATS
    # --------------------------------------------------

    # Sauvegarder les modèles
    joblib.dump(
        models,
        ART / "models.joblib"
    )

    # Sauvegarder les métriques en JSON
    (ART / "metrics.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Générer l'image de comparaison
    save_evaluation_image(
        report,
        ART / "model_evaluation.png"
    )

    # Sauvegarder les exemples de test
    pd.DataFrame(examples).to_csv(
        ART / "test_examples.csv",
        index=False,
        encoding="utf-8"
    )

    # --------------------------------------------------
    # FIN
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("SAUVEGARDE TERMINEE")
    print("=" * 60)

    print("\nModèles enregistrés :", ART / "models.joblib")
    print("Métriques enregistrées :", ART / "metrics.json")
    print("Exemples enregistrés :", ART / "test_examples.csv")
    print("Image enregistrée :", ART / "model_evaluation.png")


if __name__ == "__main__":
    main()
