import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

target_col = "class"
drop_cols = ["id", target_col]

def main():
    os.makedirs("./results", exist_ok=True)

    data = pd.read_csv("./data/classification_dataset.csv")

    X = data.drop(columns=drop_cols, errors="ignore")
    y = data[target_col]

    sc = StandardScaler()
    Xs = sc.fit_transform(X)

    models = {
        "LogReg": LogisticRegression(max_iter=1000),
        "SVM": SVC(),
        "Tree": DecisionTreeClassifier(random_state=42),
        "NN": MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42)
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    names = []
    accs = []

    for n, m in models.items():
        scores = cross_val_score(m, Xs, y, cv=kf, scoring="accuracy")
        a_mean = float(np.mean(scores))
        a_std = float(np.std(scores))

        print(f"{n}: Accuracy {a_mean:.3f} ± {a_std:.3f}")

        rows.append({"model": n, "mean_accuracy": a_mean, "std_accuracy": a_std})
        names.append(n)
        accs.append(a_mean)

    out = pd.DataFrame(rows)
    out.to_csv("./results/classification_scores.csv", index=False)

    best_i = int(np.argmax(accs))
    best_name = names[best_i]
    best_model = models[best_name]

    yhat = cross_val_predict(best_model, Xs, y, cv=kf)
    cm = confusion_matrix(y, yhat)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title(f"Confusion Matrix: {best_name}")
    plt.tight_layout()
    plt.savefig("./results/classification_confusion_matrix.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
