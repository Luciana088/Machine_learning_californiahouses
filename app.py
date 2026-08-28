import streamlit as st
import joblib
import pandas as pd

def main():
    st.set_page_config(layout="centered")
    st.title('Predicción de Precios de Viviendas en California')

    try:
        linear_model = joblib.load('linear_regression_model.joblib')
        scaler = joblib.load('min_max_scaler.joblib')
    except FileNotFoundError:
        st.error("Error: Asegúrate de que 'linear_regression_model.joblib' y 'min_max_scaler.joblib' existen en el directorio actual.")
        st.stop()

    st.write("Introduce los valores de las características para predecir el precio medio de la vivienda.")

    medinc = st.number_input('Ingresos Medianos (MedInc)', min_value=0.0, value=3.879, format="%.4f")
    averooms = st.number_input('Media de Habitaciones (AveRooms)', min_value=0.0, value=5.429, format="%.4f")
    avebedrms = st.number_input('Media de Dormitorios (AveBedrms)', min_value=0.0, value=1.096, format="%.4f")
    aveoccup = st.number_input('Ocupación Media (AveOccup)', min_value=0.0, value=2.973, format="%.4f")
    latitude = st.number_input('Latitud (Latitude)', min_value=0.0, value=34.05, format="%.4f")

    input_data = pd.DataFrame([{
        'MedInc': medinc,
        'AveRooms': averooms,
        'AveBedrms': avebedrms,
        'AveOccup': aveoccup,
        'Latitude': latitude
    }])

    if st.button('Predecir Precio'):
        original_cols = ['MedInc', 'AveRooms', 'AveBedrms', 'AveOccup', 'Latitude']
        input_data_scaled = scaler.transform(input_data[original_cols])
        
        prediction = linear_model.predict(input_data_scaled)[0]
        predicted_price_usd = prediction * 100000 

        st.subheader(f"El precio medio de la vivienda predicho es: ${predicted_price_usd:,.2f}")

if __name__ == '__main__':
    main()
