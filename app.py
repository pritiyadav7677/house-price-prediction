import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏡",
    layout="wide"
)
@st.cache_resource
def load_model():

    with open("models/house_price_model_v2.pkl", "rb") as file:
        model = pickle.load(file)

    with open("models/selected_features.pkl", "rb") as file:
        selected_features = pickle.load(file)

    return model, selected_features


model, selected_features = load_model()

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.title {
    font-size: 42px;
    font-weight: 800;
    color: white;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #A0AEC0;
    font-size: 17px;
    margin-bottom: 30px;
}

.result-box {
    background-color: #123D2A;
    padding: 30px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #2ECC71;
}

.result-label {
    color: #A7F3D0;
    font-size: 20px;
}

.result-value {
    color: #4ADE80;
    font-size: 40px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<div class="title">🏡 House Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict House Prices Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

with st.sidebar:

    st.header("🏠 About the Model")

    st.write("**Algorithm:** Ridge Regression")
    st.write("**Dataset:** Ames Housing")
    st.write("**Model Features:**", len(selected_features))
    st.write("**Framework:** Streamlit")

    st.info(
        "This application estimates residential "
        "property prices using Machine Learning."
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("Python")
    st.write("Pandas")
    st.write("NumPy")
    st.write("Scikit-learn")
    st.write("Streamlit")

st.header("🏡 Enter Property Details")

st.write(
    "Provide the following information about your property."
)

st.subheader("1. General Information")

col1, col2, col3 = st.columns(3)

with col1:

    overall_qual = st.slider(
        "Overall Quality",
        1, 10, 5
    )

with col2:

    overall_cond = st.slider(
        "Overall Condition",
        1, 10, 5
    )

with col3:

    year_built = st.number_input(
        "Year Built",
        min_value=1800,
        max_value=2026,
        value=2000
    )

st.divider()

st.subheader("2. Area Information")

col1, col2, col3 = st.columns(3)

with col1:

    lot_area = st.number_input(
        "Lot Area (sq ft)",
        min_value=0,
        value=8000
    )

with col2:

    living_area = st.number_input(
        "Living Area (sq ft)",
        min_value=0,
        value=1500
    )

with col3:

    first_floor = st.number_input(
        "First Floor Area",
        min_value=0,
        value=1000
    )


col1, col2, col3 = st.columns(3)

with col1:

    second_floor = st.number_input(
        "Second Floor Area",
        min_value=0,
        value=500
    )

with col2:

    basement_area = st.number_input(
        "Total Basement Area",
        min_value=0,
        value=800
    )

with col3:

    basement_finish = st.number_input(
        "Finished Basement Area",
        min_value=0,
        value=500
    )

st.divider()

st.subheader("3. House Information")

col1, col2, col3 = st.columns(3)

with col1:

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=0,
        max_value=20,
        value=3
    )

with col2:

    full_bath = st.number_input(
        "Full Bathrooms",
        min_value=0,
        max_value=10,
        value=2
    )

with col3:

    half_bath = st.number_input(
        "Half Bathrooms",
        min_value=0,
        max_value=10,
        value=1
    )

st.divider()

st.subheader("4. Garage Information")

col1, col2 = st.columns(2)

with col1:

    garage_cars = st.number_input(
        "Garage Capacity",
        min_value=0,
        max_value=10,
        value=2
    )

with col2:

    garage_area = st.number_input(
        "Garage Area",
        min_value=0,
        value=400
    )
st.divider()

st.subheader("5. Location Information")

neighborhood_columns = [
    feature for feature in selected_features
    if feature.startswith("Neighborhood_")
]

neighborhood_options = [
    feature.replace("Neighborhood_", "")
    for feature in neighborhood_columns
]

if not neighborhood_options:
    st.error("Neighborhood features not found in model.")
    st.stop()

neighborhood = st.selectbox(
    "Select Neighborhood",
    neighborhood_options
)
st.divider()

predict_button = st.button(
    "🔮 Predict House Price",
    width="stretch"
)
if predict_button:

    try:

        numerical_inputs = {

            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "LotArea": lot_area,
            "GrLivArea": living_area,
            "1stFlrSF": first_floor,
            "2ndFlrSF": second_floor,
            "TotalBsmtSF": basement_area,
            "BsmtFinSF1": basement_finish,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "GarageCars": garage_cars,
            "GarageArea": garage_area

        }

        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=selected_features
        )



        for feature, value in numerical_inputs.items():

            if feature not in selected_features:
                raise ValueError(
                    f"{feature} is missing from model features."
                )

            input_data.loc[0, feature] = value


        selected_neighborhood = f"Neighborhood_{neighborhood}"

        if selected_neighborhood not in selected_features:
            raise ValueError("Invalid neighborhood selected.")

        input_data.loc[0, selected_neighborhood] = 1

  

        input_data = input_data[selected_features]


        if input_data.shape[1] != len(selected_features):
            raise ValueError("Feature mismatch detected.")


        prediction = model.predict(input_data)[0]



        st.divider()

        st.header("📊 Prediction Result")

        result_html = f"""
        <div class="result-box">
            <div class="result-label">
                Estimated House Price
            </div>
            <div class="result-value">
                ${prediction:,.2f}
            </div>
        </div>
        """

        st.markdown(
            result_html,
            unsafe_allow_html=True
        )

        st.subheader("📋 Prediction Summary")

        summary = pd.DataFrame({

            "Feature": list(numerical_inputs.keys()),
            "Value": list(numerical_inputs.values())

        })

        st.dataframe(
            summary,
            width="stretch"
        )

        st.write("**Selected Neighborhood:**", neighborhood)

        st.success(
            f"Prediction completed using {input_data.shape[1]} features."
        )

        st.session_state.prediction_history.append({

            "Overall Quality": overall_qual,
            "Living Area": living_area,
            "Year Built": year_built,
            "Neighborhood": neighborhood,
            "Predicted Price": round(float(prediction), 2)

        })

    except Exception as error:

        st.error(f"Prediction Error: {error}")


st.divider()

st.header("📜 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    if st.button("🗑️ Clear History"):

        st.session_state.prediction_history = []
        st.rerun()

else:

    st.info("No prediction history available yet.")


st.divider()

st.markdown(
    "<center>Built with Python, Scikit-learn and Streamlit 🏡</center>",
    unsafe_allow_html=True
)