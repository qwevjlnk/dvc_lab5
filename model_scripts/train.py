import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler


def train(config):
    df_train = pd.read_csv(config["data_split"]["trainset_path"])

    X_train = df_train.drop(columns=["selling_price"])
    y_train = df_train["selling_price"].values

    power_trans = PowerTransformer()
    y_train_transformed = power_trans.fit_transform(y_train.reshape(-1, 1)).ravel()

    cat_features = ["make", "fuel", "seller_type", "transmission", "owner"]
    num_features = ["year", "km_driven", "name_words", "name_len", "age", "km_per_year"]

    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ],
        remainder="drop",
    )

    if config["train"]["model_type"] == "tree":
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", ExtraTreesRegressor(random_state=42)),
            ]
        )
        params = {
            "model__n_estimators": config["train"]["n_estimators"],
        }
    else:
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", SGDRegressor(random_state=42, max_iter=10000, tol=1e-3)),
            ]
        )
        params = {
            "model__alpha": config["train"]["alpha"],
            "model__fit_intercept": [False, True],
        }

    clf = GridSearchCV(pipe, params, cv=config["train"]["cv"], n_jobs=4)
    clf.fit(X_train, y_train_transformed)

    best_model = clf.best_estimator_

    os.makedirs(os.path.dirname(config["train"]["model_path"]), exist_ok=True)
    os.makedirs(os.path.dirname(config["train"]["power_path"]), exist_ok=True)

    joblib.dump(best_model, config["train"]["model_path"])
    joblib.dump(power_trans, config["train"]["power_path"])

    print("Best params:", clf.best_params_)
    print(f"Model saved to {config['train']['model_path']}")
    print(f"Power transformer saved to {config['train']['power_path']}")