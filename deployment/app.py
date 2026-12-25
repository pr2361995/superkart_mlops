"""SuperKart Sales Forecast: Streamlit app served on Streamlit Community Cloud."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# The model committed to the repository by the GitHub Actions pipeline
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "superkart_sales_model.joblib"

# Each store has fixed attributes, so the user only picks a store
STORES = {
    "OUT001": {"Store_Establishment_Year": 1987, "Store_Size": "High",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type1"},
    "OUT002": {"Store_Establishment_Year": 1998, "Store_Size": "Small",
               "Store_Location_City_Type": "Tier 3", "Store_Type": "Food Mart"},
    "OUT003": {"Store_Establishment_Year": 1999, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 1", "Store_Type": "Departmental Store"},
    "OUT004": {"Store_Establishment_Year": 2009, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type2"},
}
PRODUCT_TYPES = ["Baking Goods", "Breads", "Breakfast", "Canned", "Dairy", "Frozen Foods",
                 "Fruits and Vegetables", "Hard Drinks", "Health and Hygiene", "Household",
                 "Meat", "Others", "Seafood", "Snack Foods", "Soft Drinks", "Starchy Foods"]
PREFIXES = {"FD (Food)": "FD", "NC (Non-consumable)": "NC", "DR (Drinks)": "DR"}
FEATURES = ["Product_Weight", "Product_Allocated_Area", "Product_MRP", "Store_Establishment_Year",
            "Product_Sugar_Content", "Product_Type", "Store_Size", "Store_Location_City_Type",
            "Store_Type", "Product_Id_Prefix"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def prepare_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning as the training pipeline to a raw SuperKart-format CSV."""
    df = df.copy()
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})
    if "Product_Id_Prefix" not in df.columns and "Product_Id" in df.columns:
        df["Product_Id_Prefix"] = df["Product_Id"].astype(str).str[:2]
    return df


st.set_page_config(page_title="SuperKart Sales Forecast", page_icon="🛒", layout="centered")
st.title("🛒 SuperKart Sales Forecast")
st.caption("Predicts the total revenue a product will generate in a SuperKart store.")

model = load_model()
single, batch = st.tabs(["Single prediction", "Batch prediction (CSV)"])

with single:
    st.subheader("Product details")
    c1, c2 = st.columns(2)
    with c1:
        product_type = st.selectbox("Product type", PRODUCT_TYPES, index=PRODUCT_TYPES.index("Snack Foods"))
        prefix = st.selectbox("Product category (ID prefix)", list(PREFIXES))
        sugar = st.selectbox("Sugar content", ["Low Sugar", "Regular", "No Sugar"])
    with c2:
        weight = st.number_input("Product weight", min_value=1.0, max_value=30.0, value=12.65, step=0.1)
        mrp = st.number_input("Product MRP", min_value=10.0, max_value=400.0, value=147.0, step=1.0)
        area = st.slider("Allocated display area (ratio)", 0.0, 0.30, 0.06, step=0.001, format="%.3f")

    st.subheader("Store")
    store_id = st.selectbox("Store", list(STORES))
    store = STORES[store_id]
    st.caption(f"{store['Store_Type']} · {store['Store_Size']} size · {store['Store_Location_City_Type']} "
               f"· established {store['Store_Establishment_Year']}")

    # Save the inputs into a DataFrame with the same columns the model was trained on
    input_df = pd.DataFrame([{
        "Product_Weight": weight, "Product_Allocated_Area": area, "Product_MRP": mrp,
        "Product_Sugar_Content": sugar, "Product_Type": product_type,
        "Product_Id_Prefix": PREFIXES[prefix], **store,
    }])[FEATURES]

    with st.expander("Model input"):
        st.dataframe(input_df, hide_index=True)

    if st.button("Predict sales", type="primary"):
        prediction = float(model.predict(input_df)[0])
        st.success(f"Forecast sales total: **{prediction:,.2f}**")

with batch:
    st.write("Upload a CSV in the SuperKart format (Product_Id and Store_Id are optional).")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        raw = pd.read_csv(file)
        data = prepare_batch(raw)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            raw["Predicted_Sales_Total"] = model.predict(data[FEATURES]).round(2)
            st.metric("Total forecast revenue", f"{raw['Predicted_Sales_Total'].sum():,.0f}")
            st.dataframe(raw, hide_index=True)
            st.download_button("Download predictions", raw.to_csv(index=False),
                               "superkart_predictions.csv", "text/csv")
