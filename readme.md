# Heart Disease Prediction API

This project provides a simple Flask API to predict the likelihood of heart disease based on input features using a pre-trained machine learning model.

## Project StructureNote: The `voting_model.pkl` and `scaler.pkl` files are not included in this repository and should be provided separately.*

## Setup

Follow these steps to set up and run the application locally:

1.  **Create a virtual environment:**

    ```bash
    python -m venv venv
    ```

2.  **Activate the virtual environment:**

    * On Windows:

        ```bash
        venv\Scripts\activate
        ```

    * On macOS and Linux:

        ```bash
        source venv/bin/activate
        ```

3.  **Install dependencies:**

    Create a `requirements.txt` file with the following content:

    ```
    pandas
    numpy
    scikit-learn
    xgboost
    joblib
    lime
    shap
    flask

    ```

    Then, install the dependencies:

    ```bash
    pip install -r requirements.txt
    ```

4.  **Obtain model and scaler files:**

    Place your `voting_model.pkl` and `scaler.pkl` files in the same directory as `app.py`.

## Running the Application

To start the Flask development server, run:

```bash
python app.py
The application will run on http://127.0.0.1:5000/ by default.

Prediction Endpoint
Endpoint: /predict
Method: POST
Description:
This endpoint is used to predict the likelihood of heart disease based on a set of 13 input features.

Request Body:
The request body should be in JSON format and include a single field:

features (array of numbers, required): A list containing exactly 13 numerical values representing the input features for the prediction model.
Example Request:
JSON

{
  "features": [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]
}
Responses:
Success:
Status Code: 200
Description: Prediction was successful.
Response Body:
JSON

{
  "prediction": "No Heart Disease"
}
Or:
JSON

{
    "factors": {
        "ca": 1.8631446361541748,
        "cp": 1.1469216346740723,
        "oldpeak": 0.5922021865844727,
        "restecg": 0.4137074649333954,
        "sex": 0.7209011316299438,
        "slope": 0.2565020024776459,
        "thal": 1.3797430992126465,
        "thalach": 0.2679142951965332,
        "trestbps": 0.5675240755081177
    },
    "prediction": "Heart Disease Detected"
}
Validation Error:
Status Code: 400
Description: The input features are missing or the number of features is incorrect.
Response Body:
JSON

{
  "error": "Invalid input. Expecting 13 features."
}
Internal Server Error (Less likely for this simple app, but good practice):
Status Code: 500
Description: An unexpected error occurred on the server.
Response Body:
JSON

{
  "message": "An internal server error occurred"
}
