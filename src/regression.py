import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_val_score

target_col = "Y house price of unit area"
drop_cols = ["No", target_col]

def main():
    os.makedirs("./results", exist_ok=True)

    data = pd.read_csv("./data/regression_dataset.csv")

    X = data.drop(columns=drop_cols)
    y = data[target_col]

    sc = StandardScaler()
    Xs = sc.fit_transform(X)

    models = {
        "LinReg": LinearRegression(),
        "SVR": SVR(),
        "Tree": DecisionTreeRegressor(random_state=42),
        "NN": MLPRegressor(hidden_layer_sizes=(64,), max_iter=1000, random_state=42)
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    names = []
    means = []

    for n, m in models.items():
        neg_mses = cross_val_score(m, Xs, y, cv=kf, scoring="neg_mean_squared_error")
        mses = -neg_mses
        m_mean = float(np.mean(mses))
        m_std = float(np.std(mses))

        print(f"{n}: MSE {m_mean:.3f} ± {m_std:.3f}")

        rows.append({"model": n, "mean_MSE": m_mean, "std_MSE": m_std})
        names.append(n)
        means.append(m_mean)

    out = pd.DataFrame(rows)
    out.to_csv("./results/regression_scores.csv", index=False)

    plt.bar(names, means)
    plt.xticks(rotation=20)
    plt.ylabel("Mean Squared Error")
    plt.title("Regression models (5-fold)")
    plt.tight_layout()
    plt.savefig("./results/regression_mse_bar.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
