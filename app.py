import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


st.set_page_config(page_title="Car price regression", layout="wide")

TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
TEST_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv"


@st.cache_resource
def load_artifacts():
    path = Path("model_artifacts.pkl")
    if not path.exists():
        st.error("Файл model_artifacts.pkl не найден. Сначала выполните ноутбук/обучение.")
        st.stop()
    return joblib.load(path)


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    nums = re.findall(r"[0-9]+\.?[0-9]*", str(value))
    torque = float(nums[0]) if nums else np.nan
    rpm = float(nums[1]) if len(nums) > 1 else np.nan
    return torque, rpm


def prepare_frame(df):
    df = df.copy()
    if "torque" in df.columns:
        df[["torque_value", "max_torque_rpm"]] = df["torque"].apply(parse_torque).apply(pd.Series)
        df.drop(columns=["torque"], inplace=True)
    if "mileage" in df.columns:
        df["mileage"] = df["mileage"].astype(str).str.extract(r"([0-9.]+)").astype(float)
    if "engine" in df.columns:
        df["engine"] = df["engine"].astype(str).str.extract(r"([0-9.]+)").astype(float)
    if "max_power" in df.columns:
        df["max_power"] = df["max_power"].astype(str).str.extract(r"([0-9.]+)").astype(float)
    return df


@st.cache_data
def load_data():
    train = pd.read_csv(TRAIN_URL).drop_duplicates()
    test = pd.read_csv(TEST_URL).drop_duplicates()
    train = prepare_frame(train)
    test = prepare_frame(test)
    return train, test


def show_eda(train):
    st.subheader("EDA: основные графики")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(train["selling_price"], bins=40, kde=True, ax=ax)
        ax.set_title("Распределение цены (selling_price)")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=train, x="fuel", y="selling_price", ax=ax)
        ax.set_title("Цена по типу топлива")
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x="year", y="selling_price", hue="transmission", ax=ax, alpha=0.6)
        ax.set_title("Цена vs год выпуска")
        st.pyplot(fig)
    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x="km_driven", y="selling_price", hue="fuel", ax=ax, alpha=0.6)
        ax.set_title("Цена vs пробег")
        st.pyplot(fig)


def build_prediction_block(train, artifacts):
    pipeline = artifacts["pipeline"]
    numeric_features = artifacts["numeric_features"]
    cat_features = artifacts["categorical_features"]
    expected_cols = numeric_features + cat_features

    st.subheader("Инференс")
    mode = st.radio("Режим", ["Загрузить CSV", "Ручной ввод"], horizontal=True)

    def predict_df(df):
        prepared = prepare_frame(df)
        for col in expected_cols:
            if col not in prepared.columns:
                prepared[col] = np.nan
        prepared = prepared[expected_cols]
        preds = pipeline.predict(prepared)
        return preds

    if mode == "Загрузить CSV":
        uploaded = st.file_uploader("CSV с теми же колонками, что и train (torque можно оставить исходной строкой)")
        if uploaded:
            user_df = pd.read_csv(uploaded)
            preds = predict_df(user_df)
            out = user_df.copy()
            out["predicted_price"] = preds
            st.success(f"Предсказано строк: {len(out)}")
            st.dataframe(out.head(20))
    else:
        st.info("По умолчанию подставлены медианы/моды трейна; можно менять.")
        num_defaults = train[numeric_features].median()
        cat_defaults = {col: train[col].mode().iloc[0] for col in cat_features}

        with st.form("manual_form"):
            c1, c2, c3 = st.columns(3)
            year = c1.number_input("year", value=int(num_defaults["year"]), step=1)
            km = c2.number_input("km_driven", value=float(num_defaults["km_driven"]), step=100.0)
            mileage = c3.number_input("mileage", value=float(num_defaults["mileage"]), step=0.1)
            engine = c1.number_input("engine", value=float(num_defaults["engine"]), step=10.0)
            max_power = c2.number_input("max_power", value=float(num_defaults["max_power"]), step=1.0)
            seats = c3.number_input("seats", value=int(num_defaults["seats"]), step=1)
            torque_value = c1.number_input("torque_value", value=float(train["torque_value"].median()), step=1.0)
            max_torque_rpm = c2.number_input("max_torque_rpm", value=float(train["max_torque_rpm"].median()), step=50.0)

            fuel = c3.selectbox("fuel", sorted(train["fuel"].dropna().unique()), index=0)
            seller_type = c1.selectbox("seller_type", sorted(train["seller_type"].dropna().unique()), index=0)
            transmission = c2.selectbox("transmission", sorted(train["transmission"].dropna().unique()), index=0)
            owner = c3.selectbox("owner", sorted(train["owner"].dropna().unique()), index=0)
            name = c1.text_input("name (модель авто)", cat_defaults["name"])

            submitted = st.form_submit_button("Спрогнозировать")

        if submitted:
            row = pd.DataFrame([{
                "year": year,
                "km_driven": km,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
                "torque_value": torque_value,
                "max_torque_rpm": max_torque_rpm,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "name": name
            }])
            pred = predict_df(row)[0]
            st.metric("Предсказанная цена, INR", f"{pred:,.0f}")


def show_weights(artifacts):
    st.subheader("Веса линейной модели (по модулю)")
    coefs = artifacts["pipeline"].named_steps["model"].coef_
    features = artifacts["feature_names"]
    coef_df = pd.DataFrame({"feature": features, "coef": coefs})
    coef_df["abs"] = coef_df["coef"].abs()
    top = coef_df.sort_values("abs", ascending=False).head(25)
    st.dataframe(top[["feature", "coef"]])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=top, y="feature", x="coef", ax=ax)
    ax.set_title("Топ-25 признаков")
    st.pyplot(fig)


def main():
    st.title("Предсказание цены авто — Ridge + OHE")
    st.caption("ДЗ: регрессия с интерпретацией. Внутри пайплайн со скейлингом, мидианным импьютером и OneHot-кодировкой.")

    artifacts = load_artifacts()
    train, _ = load_data()

    tab_eda, tab_pred, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])
    with tab_eda:
        show_eda(train)
    with tab_pred:
        build_prediction_block(train, artifacts)
    with tab_weights:
        show_weights(artifacts)


if __name__ == "__main__":
    main()
