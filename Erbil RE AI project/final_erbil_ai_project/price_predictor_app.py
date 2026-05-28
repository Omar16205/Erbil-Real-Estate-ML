import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import numpy as np

st.set_page_config(page_title="Erbil Property Price Predictor", page_icon="🏠", layout="centered")

st.title("Erbil Property Price Predictor")
st.write("Enter the property details below to estimate a sale price in USD.")

@st.cache_data
def load_data():
    df = pd.read_csv("erbil_buy_final_cleaned.csv")
    df = df.drop_duplicates().copy()
    df = df[(df["price_usd"] > 0) & (df["area_m2"] > 0)]
    return df

@st.cache_resource
def train_model(df):
    top_locations = df["location_project"].value_counts().head(50).index
    top_types = df["property_type"].value_counts().head(15).index

    model_df = df.copy()
    model_df["location_grouped"] = model_df["location_project"].where(
        model_df["location_project"].isin(top_locations), "Other"
    )
    model_df["property_type_grouped"] = model_df["property_type"].where(
        model_df["property_type"].isin(top_types), "Other"
    )

    features = ["area_m2", "bedrooms", "bathrooms", "property_type_grouped", "location_grouped"]
    X = model_df[features]
    y = model_df["price_usd"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["area_m2", "bedrooms", "bathrooms"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["property_type_grouped", "location_grouped"]),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    score = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    return model, sorted(top_locations), sorted(top_types), score, mae


df = load_data()
model, locations, property_types, score, mae = train_model(df)

st.sidebar.header("Model information")
st.sidebar.write(f"Rows used: {len(df):,}")
st.sidebar.write(f"R² score: {score:.3f}")
st.sidebar.write(f"MAE: ${mae:,.0f}")

area_m2 = st.number_input("Property area (m²)", min_value=20, max_value=1000, value=150, step=10)
bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=3, step=1)
bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=2, step=1)
property_type = st.selectbox("Residence type", property_types)
location = st.selectbox("Area / project", locations)

if st.button("Predict price"):
    input_data = pd.DataFrame([{
        "area_m2": area_m2,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "property_type_grouped": property_type,
        "location_grouped": location,
    }])

    predicted_price = model.predict(input_data)[0]
    predicted_price = max(predicted_price, 0)

    st.subheader("Estimated sale price")
    st.success(f"${predicted_price:,.0f}")
    st.caption("This is an estimate based on scraped listing data. Real prices can change depending on exact location, building quality, finishing, street, floor, and negotiation.")

st.markdown("---")
st.write("Dataset sample")
st.dataframe(df[["location_project", "property_type", "price_usd", "area_m2", "bedrooms", "bathrooms"]].head(20))
