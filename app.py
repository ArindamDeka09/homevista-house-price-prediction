import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="HomeVista Properties — House Price Dashboard",
    page_icon="🏠",
    layout="wide"
)

# Load and Train Pipeline (Cached for instant performance)
@st.cache_data
def load_and_train():
    df = pd.read_csv("HousePricePrediction.csv")
    
    train_data = df[df["SalePrice"].notnull()].copy()
    unlabeled_data = df[df["SalePrice"].isnull()].copy()

    # Combine features for identical One-Hot Encoding
    full_features = pd.concat([
        train_data.drop(columns=["Id", "SalePrice"]),
        unlabeled_data.drop(columns=["Id", "SalePrice"])
    ], axis=0)

    full_features["MSSubClass"] = full_features["MSSubClass"].astype(str)

    num_cols = ["LotArea", "OverallCond", "YearBuilt", "YearRemodAdd", "BsmtFinSF2", "TotalBsmtSF"]
    cat_cols = ["MSSubClass", "MSZoning", "LotConfig", "BldgType", "Exterior1st"]

    # Impute missing values
    medians = {}
    modes = {}
    for col in num_cols:
        medians[col] = full_features[col].median()
        full_features[col] = full_features[col].fillna(medians[col])

    for col in cat_cols:
        modes[col] = full_features[col].mode()[0]
        full_features[col] = full_features[col].fillna(modes[col])

    # Capture unique categories before encoding for the UI dropdowns
    cat_options = {col: sorted(full_features[col].unique().tolist()) for col in cat_cols}

    # One-Hot Encode
    full_features_encoded = pd.get_dummies(full_features, columns=cat_cols, drop_first=True)

    X = full_features_encoded.iloc[:len(train_data), :].copy()
    y = train_data["SalePrice"]
    X_unlabeled = full_features_encoded.iloc[len(train_data):, :].copy()

    # 80/20 Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale numerical columns ONLY on X_train
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    X_unlabeled[num_cols] = scaler.transform(X_unlabeled[num_cols])

    # Train OLS Linear Regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": root_mean_squared_error(y_test, y_pred)
    }

    # Predict unlabeled properties
    unlabeled_data["Predicted_SalePrice"] = model.predict(X_unlabeled)
    predictions_df = unlabeled_data[["Id", "MSZoning", "BldgType", "YearBuilt", "LotArea", "TotalBsmtSF", "Predicted_SalePrice"]]

    return (
        df, train_data, predictions_df, model, scaler,
        num_cols, cat_cols, cat_options, X.columns.tolist(),
        y_test, y_pred, metrics
    )

(
    df, train_data, predictions_df, model, scaler,
    num_cols, cat_cols, cat_options, feature_columns,
    y_test, y_pred, metrics
) = load_and_train()

# --- HEADER ---
st.title("🏠 HomeVista Properties — House Price Prediction Dashboard")
st.markdown(
    "Interactive machine learning dashboard powered by **Ordinary Least Squares (OLS) Linear Regression** "
    "to analyze residential housing trends and estimate property sale prices."
)

# --- KPI METRICS ROW ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model R² Score", f"{metrics['r2']:.4f}")
col2.metric("Mean Absolute Error (MAE)", f"${metrics['mae']:,.2f}")
col3.metric("Root Mean Squared Error", f"${metrics['rmse']:,.2f}")
col4.metric("Dataset Split", "1,460 Train / 1,459 Unlabeled")

st.divider()

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Live Price Predictor",
    "📊 Exploratory Data Analysis",
    "📈 Model Performance",
    "📁 Unlabeled Predictions"
])

# TAB 1: LIVE INTERACTIVE PREDICTOR
with tab1:
    st.subheader("Estimate Sale Price for a Custom Property")
    st.write("Adjust the property attributes below to generate a real-time price estimate.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            lot_area = st.number_input("Lot Area (sq ft)", min_value=1000, max_value=250000, value=8500, step=250)
            total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=6500, value=950, step=50)
            bsmt_fin_sf2 = st.number_input("Type 2 Finished Basement (sq ft)", min_value=0, max_value=2000, value=0, step=25)
            overall_cond = st.slider("Overall Condition (1–10)", min_value=1, max_value=10, value=5)

        with c2:
            year_built = st.slider("Year Built", min_value=1870, max_value=2025, value=2000)
            year_remod = st.slider("Year Remodeled", min_value=1950, max_value=2025, value=2002)
            ms_subclass = st.selectbox("Building Class (MSSubClass)", options=cat_options["MSSubClass"], index=cat_options["MSSubClass"].index("60") if "60" in cat_options["MSSubClass"] else 0)
            ms_zoning = st.selectbox("Zoning Classification (MSZoning)", options=cat_options["MSZoning"], index=cat_options["MSZoning"].index("RL") if "RL" in cat_options["MSZoning"] else 0)

        with c3:
            lot_config = st.selectbox("Lot Configuration", options=cat_options["LotConfig"])
            bldg_type = st.selectbox("Building Type", options=cat_options["BldgType"])
            exterior_1st = st.selectbox("Exterior Covering", options=cat_options["Exterior1st"], index=cat_options["Exterior1st"].index("VinylSd") if "VinylSd" in cat_options["Exterior1st"] else 0)

        submitted = st.form_submit_button("Predict House Price", type="primary")

    if submitted:
        input_dict = {
            "LotArea": [lot_area],
            "OverallCond": [overall_cond],
            "YearBuilt": [year_built],
            "YearRemodAdd": [year_remod],
            "BsmtFinSF2": [bsmt_fin_sf2],
            "TotalBsmtSF": [total_bsmt_sf],
            "MSSubClass": [str(ms_subclass)],
            "MSZoning": [ms_zoning],
            "LotConfig": [lot_config],
            "BldgType": [bldg_type],
            "Exterior1st": [exterior_1st],
        }
        input_df = pd.DataFrame(input_dict)
        input_encoded = pd.get_dummies(input_df, columns=cat_cols)
        input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)
        input_encoded[num_cols] = scaler.transform(input_encoded[num_cols])

        predicted_price = model.predict(input_encoded)[0]
        st.success(f"### Estimated Property Sale Price: **${predicted_price:,.2f}**")

# TAB 2: EXPLORATORY DATA ANALYSIS
with tab2:
    st.subheader("Dataset Overview & Feature Relationships")
    
    col_a, col_b = st.columns(2)
    with col_a:
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        sns.histplot(train_data["SalePrice"], kde=True, bins=30, ax=ax1, color="steelblue")
        ax1.set_title("Distribution of House SalePrice")
        ax1.set_xlabel("SalePrice ($)")
        st.pyplot(fig1)

    with col_b:
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        corr_cols = num_cols + ["SalePrice"]
        sns.heatmap(train_data[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax2)
        ax2.set_title("Feature Correlation Heatmap")
        st.pyplot(fig2)

    st.markdown("#### Raw Dataset Preview (First 10 Rows)")
    st.dataframe(df.head(10), use_container_width=True)

# TAB 3: MODEL PERFORMANCE
with tab3:
    st.subheader("Holdout Test Set Evaluation (292 Properties)")
    col_p1, col_p2 = st.columns([1.2, 1])

    with col_p1:
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        ax3.scatter(y_test, y_pred, alpha=0.6, color="teal", label="Test Properties")
        ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Prediction")
        ax3.set_xlabel("Actual SalePrice ($)")
        ax3.set_ylabel("Predicted SalePrice ($)")
        ax3.set_title("Actual vs. Predicted SalePrice")
        ax3.legend()
        st.pyplot(fig3)

    with col_p2:
        st.markdown("#### Key Findings & Error Analysis")
        st.info(
            "**Top Price Drivers:**\n"
            "- `TotalBsmtSF` ($r = 0.61$)\n"
            "- `YearBuilt` ($r = 0.52$)\n"
            "- `YearRemodAdd` ($r = 0.51$)"
        )
        st.warning(
            "**Error Pattern:**\n"
            "Predictions align closely with actual prices in the core **$100k–$300k** market, "
            "while luxury properties (**>$400k**) are under-predicted due to right-skewness in `SalePrice` "
            "and missing upper-floor living area features."
        )

# TAB 4: UNLABELED PREDICTIONS
with tab4:
    st.subheader("Generated Predictions for 1,459 Unlabeled Properties")
    
    min_price, max_price = int(predictions_df["Predicted_SalePrice"].min()), int(predictions_df["Predicted_SalePrice"].max())
    price_range = st.slider(
        "Filter by Predicted Price Range ($)",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price)
    )
    filtered_preds = predictions_df[
        (predictions_df["Predicted_SalePrice"] >= price_range[0]) &
        (predictions_df["Predicted_SalePrice"] <= price_range[1])
    ]

    st.write(f"Showing **{len(filtered_preds)}** properties:")
    st.dataframe(filtered_preds, use_container_width=True)

    csv_data = filtered_preds.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Predictions as CSV",
        data=csv_data,
        file_name="HomeVista_Filtered_Predictions.csv",
        mime="text/csv"
    )
