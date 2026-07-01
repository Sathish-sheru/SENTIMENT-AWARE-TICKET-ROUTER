import pandas as pd
import nannyml as nml

from src.config import REFERENCE_PATH


# ---------------------------------------------------
# Save Reference Data
# ---------------------------------------------------

def save_reference(dataframe):
    """
    Save reference dataset used for drift detection.
    """

    dataframe.to_csv(REFERENCE_PATH, index=False)


# ---------------------------------------------------
# Detect Drift Using NannyML
# ---------------------------------------------------

def detect_drift(current_dataframe):

    # Load Reference Dataset
    reference_df = pd.read_csv(REFERENCE_PATH)

    # Initialize NannyML Drift Calculator
    drift_calculator = nml.UnivariateDriftCalculator(
        column_names=['prediction_probability'],
        timestamp_column_name=None
    )

    # Fit Reference Data
    drift_calculator.fit(reference_df)

    # Calculate Drift
    drift_results = drift_calculator.calculate(current_dataframe)

    # Convert to DataFrame
    results_df = drift_results.to_df()

    # Flatten MultiIndex Columns
    results_df.columns = [
        '_'.join([str(i) for i in col if i != ''])
        for col in results_df.columns
    ]
    
    # print(results_df)

    # Find Alert Columns
    alert_columns = [
        col for col in results_df.columns
        if 'alert' in col
    ]

    # Check Drift
    drift_detected = False

    for col in alert_columns:

        if results_df[col].any():

            print(f"DRIFT ALERT DETECTED IN: {col}")

            drift_detected = True

    if not drift_detected:
        print("NO DRIFT DETECTED")
