# IoT Anomaly Detection – Isolation Forest & MLflow

## 📌 Overview

This project simulates real-time anomaly detection in a manufacturing environment using IoT sensor data.

A Flask application simulates continuous sensor readings, an Isolation Forest model identifies anomalies, and MLflow packages and serves the trained model through a REST API.

The system is designed to be dynamic and reusable. Instead of relying on hardcoded sensor features in the core machine learning pipeline, the application automatically adapts to new datasets and sensor configurations after retraining.

The project demonstrates two complete execution scenarios:

- **Dataset v1:** Building and running the initial anomaly detection pipeline.
- **Dataset v2:** Retraining the model with a different set of sensor features and improving anomaly detection performance through threshold tuning.

Both scenarios can be executed independently using the instructions provided below.

---

## 🚀 Features

- **Synthetic IoT Data Simulation** – Gaussian-distributed sensor measurements with intentionally injected anomalies.
- **Real-Time Data Streaming** – Flask REST API simulating live sensor readings updated every second.
- **Unsupervised Anomaly Detection** – Isolation Forest model that does not require labelled training data.
- **Dynamic Feature Handling** – Automatic adaptation to different sensor configurations after retraining.
- **Model Serving via MLflow** – Deployment of the trained model through a REST API.
- **Stream-to-Model Integration** – Communication between the sensor streaming API and the prediction endpoint.
- **Anomaly Logging** – Persistent CSV logging of detected anomalies, including timestamps, sensor values, and anomaly scores.
- **Model Evaluation** – Performance analysis using a confusion matrix, precision, recall, F1-score, and accuracy.
- **Model Retraining** – Reuse of the existing pipeline with alternative datasets.
- **Threshold Tuning** – Configurable anomaly detection sensitivity.

---

## 🏗️ System Architecture

The project consists of several independent components working together to simulate an end-to-end anomaly detection system.

```mermaid
flowchart TD
    A[Synthetic IoT Data Generation] --> B[Training Dataset]
    A --> C[Streaming Dataset]
    B --> D[Isolation Forest Training]
    D --> E[Trained Model]
    D --> F[Feature Configuration]
    E --> G[MLflow Model Packaging]
    G --> H[MLflow REST API]
    C --> I[Flask Streaming API]
    I --> J[Stream-to-Model Connector]
    J --> H
    H --> J
    I --> K[Anomaly Logger]
    K --> H
    H --> K
    K --> L[Anomaly Log CSV]
    E --> M[Model Evaluation]
    F --> J
    F --> K
```

### Main Components

| Component | Responsibility |
|---|---|
| Dataset Generator | Generates synthetic sensor readings and injects anomalies. |
| Model Training | Trains an Isolation Forest model and identifies sensor features. |
| Flask Streaming API | Simulates continuous real-time sensor measurements. |
| MLflow Model Server | Exposes the trained model through a REST API. |
| Stream-to-Model Connector | Retrieves sensor readings and requests anomaly predictions. |
| Anomaly Logger | Records detected anomalies in a CSV file. |
| Model Evaluation | Calculates classification metrics and evaluates detection performance. |

---

## 🛠 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Flask | IoT sensor streaming REST API |
| scikit-learn | Isolation Forest and model evaluation |
| MLflow | Model packaging and serving |
| pandas | Dataset processing and manipulation |
| NumPy | Synthetic sensor data generation |
| joblib | Model persistence |
| Requests | REST API communication |
| JSON | Dynamic sensor feature configuration |
| CSV | Dataset storage and anomaly logging |

---

## 📁 Project Structure

```text
.
├── dataset.py
├── dataset_v2.py
├── train_model.py
├── log_model.py
├── stream.py
├── stream_to_model.py
├── anomaly_log.py
├── accuracy.py
├── requirements.txt
└── README.md
```

### Python Scripts

| File | Description |
|---|---|
| `dataset.py` | Generates the original synthetic IoT dataset. |
| `dataset_v2.py` | Generates an alternative dataset with different sensor features. |
| `train_model.py` | Trains the Isolation Forest model using dynamically identified features. |
| `log_model.py` | Packages the trained model for MLflow serving. |
| `stream.py` | Starts the Flask application and simulates real-time sensor streaming. |
| `stream_to_model.py` | Connects the streaming API to the MLflow prediction endpoint. |
| `anomaly_log.py` | Retrieves predictions and saves detected anomalies to a CSV file. |
| `accuracy.py` | Evaluates model performance using labelled data. |
| `requirements.txt` | Contains the required Python dependencies. |

---

# Part I – Running the Project with Dataset v1

This section covers the complete execution of the initial anomaly detection pipeline using the original manufacturing dataset.

## 1) Project Setup

Clone this repository to your local machine using Git or download it directly from GitHub.

Open a terminal in the project directory. Alternatively, navigate to the downloaded repository using the `cd` command.

Create a Python virtual environment:

```bash
python -m venv venv
```

This command creates an isolated Python environment for the project dependencies.

Activate the virtual environment:

```bash
source venv/bin/activate
```

This command activates the virtual environment, making its Python interpreter and installed packages available in the current terminal.

For Windows PowerShell, use:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

This command installs the Python libraries required to run the entire pipeline.

If you encounter dependency installation issues, install the required packages manually:

```bash
pip install numpy pandas scikit-learn mlflow flask joblib requests
```

Keep in mind that every new terminal window requires the virtual environment to be activated again.

---

## 2) Generate the Dataset

```bash
python dataset.py
```

This command generates synthetic manufacturing sensor data with intentionally injected anomalies.

### Dataset Features

The original dataset contains three sensor features:

| Feature | Mean | Standard Deviation | Unit |
|---|---:|---:|---|
| `temperature` | 21 | 0.2 | °C |
| `humidity` | 50 | 1 | % |
| `sound_volume` | 100 | 5 | dBA |

Normal sensor readings are generated using Gaussian distributions to simulate relatively stable manufacturing conditions.

A fixed random seed is used to ensure reproducibility.

### Injected Anomalies

Approximately 1.5% of the records are selected for each type of sensor anomaly, with no overlap between the selected indices.

The injected anomalies simulate:

- Sudden increases in temperature.
- Unusually low or high humidity levels.
- Excessively high industrial noise levels.

Ground-truth anomaly labels are then assigned using predefined thresholds.

| Feature | Anomaly Condition |
|---|---|
| Temperature | Above 25°C |
| Humidity | Below 30% or above 70% |
| Sound volume | Above 120 dBA |

These labels are used for model evaluation and are excluded from model training.

### Dataset Split

The generated dataset contains a total of 1,200 records.

| Dataset | Records | Purpose |
|---|---:|---|
| Training dataset | 200 | Isolation Forest training |
| Streaming dataset | 1,000 | Real-time sensor simulation |
| Complete dataset | 1,200 | Original generated sensor data |

The script generates the following files:

- `factory_sensor_data_with_anomalies.csv`
- `model_training_dataset.csv`
- `streaming_dataset.csv`
- `features.json`

The `features.json` file stores the names of the sensor features used by the pipeline.

---

## 3) Train the Isolation Forest Model

```bash
python train_model.py
```

This command loads the training dataset, identifies the available sensor features, trains an Isolation Forest model, and saves the trained model.

Isolation Forest is an unsupervised machine learning algorithm designed to identify unusual observations by isolating data points through randomly constructed decision trees.

Unlike supervised classification algorithms, Isolation Forest does not require anomaly labels during training.

### Model Configuration

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `contamination` | `auto` |
| `random_state` | 42 |

Before training, the script removes the `anomaly` column and dynamically selects all remaining columns as model features.

The following files are generated or updated:

- `model.pkl` – Serialized Isolation Forest model.
- `features.json` – Ordered list of sensor features expected by the model.

For Dataset v1, the feature configuration contains:

```json
[
    "temperature",
    "humidity",
    "sound_volume"
]
```

---

## 4) Package the Model for MLflow

```bash
python log_model.py
```

This command packages the trained Isolation Forest model into an MLflow-compatible format so that it can be served through a REST API.

The resulting model package is stored in:

```text
mlflow_isolation_model/
```

MLflow allows the prediction service to run independently from the sensor streaming application.

---

## 5) Start the IoT Data Stream

In the current terminal, run:

```bash
python stream.py
```

This command starts a Flask web application that simulates real-time IoT sensor streaming using the previously generated `streaming_dataset.csv` file.

The Flask server runs on port `5000`.

### Start Streaming

First, open the following URL in your web browser:

http://127.0.0.1:5000/start

This endpoint starts the background streaming process, which updates the current sensor record every second.

### View Current Sensor Readings

Once streaming has started, open the following URL in the same browser tab or a new one:

http://127.0.0.1:5000/current

This endpoint returns the current sensor reading in JSON format.

An example response may look like:

```json
{
    "temperature": 21.12,
    "humidity": 49.85,
    "sound_volume": 101.43,
    "anomaly": 0
}
```

Refresh the page to view the latest available sensor reading.

After reaching the end of the streaming dataset, the application returns to the first record and continues streaming.

The ground-truth `anomaly` label is included in the simulated sensor record but is excluded from the model input.

Keep this terminal running throughout the next steps.

---

## 6) Start the MLflow Model Server

Open a second terminal window in the project directory.

Activate the virtual environment again:

```bash
source venv/bin/activate
```

Start the MLflow model server:

```bash
mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

This command serves the trained Isolation Forest model through a REST API on port `5001`, using the existing Python environment.

### MLflow Prediction Endpoint

```text
http://127.0.0.1:5001/invocations
```

The endpoint accepts prediction requests using the HTTP POST method.

The model receives sensor features and returns anomaly classification results and anomaly scores.

Keep both the Flask server and the MLflow server running.

---

## 7) Run the Stream-to-Model Connector

Open a third terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Start the connector:

```bash
python stream_to_model.py
```

This command connects the Flask sensor streaming API to the MLflow prediction endpoint.

The connector retrieves current sensor readings and submits them to the trained model for real-time anomaly detection.

You can monitor the incoming sensor readings and prediction results directly in the terminal.

---

## 8) Start the Anomaly Logger

Open a fourth terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Run the anomaly logger:

```bash
python anomaly_log.py
```

This command continuously retrieves sensor readings and model predictions, saving detected anomalies to a CSV file.

The logger operates approximately once per second and dynamically loads the sensor features from `features.json`.

Only records classified as anomalies are saved.

### Anomaly Log File

```text
anomalies_log.csv
```

For Dataset v1, the CSV file contains the following columns:

| Column | Description |
|---|---|
| `timestamp` | Date and time when the anomaly was detected |
| `temperature` | Temperature reading |
| `humidity` | Humidity reading |
| `sound_volume` | Sound volume reading |
| `anomaly_score` | Model anomaly score |
| `anomaly` | Predicted anomaly classification |

An illustrative anomaly log entry:

```csv
timestamp,temperature,humidity,sound_volume,anomaly_score,anomaly
2025-01-01T12:00:01,26.12,49.8,102.4,-0.08,1
```

Detected anomalies are also displayed as alerts in the terminal.

The anomaly logger independently communicates with both the Flask and MLflow APIs, so it can operate without the stream-to-model connector running.

---

## 9) Evaluate Model Performance

Open another terminal window in the project directory and activate the virtual environment:

```bash
source venv/bin/activate
```

Run the evaluation script:

```bash
python accuracy.py
```

This command loads the trained model and compares its predictions against the ground-truth anomaly labels in the training dataset.

The default anomaly detection threshold is `0.05`.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations |
| Precision | Proportion of predicted anomalies that are actual anomalies |
| Recall | Proportion of actual anomalies successfully detected |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Summary of correct and incorrect classifications |

### Confusion Matrix

| | Predicted Normal | Predicted Anomaly |
|---|---|---|
| **Actual Normal** | True Negative | False Positive |
| **Actual Anomaly** | False Negative | True Positive |

In manufacturing environments, anomaly recall is particularly important because missed anomalies may represent undetected equipment problems or abnormal operating conditions.

However, excessively high detection sensitivity may increase the number of false alarms.

The current evaluation script measures performance on the training dataset rather than an independent test dataset.

---

## 10) Stop the Application

Press `Ctrl+C` in each terminal running an active process.

Make sure the following components are stopped:

- Flask streaming application.
- MLflow model server.
- Stream-to-model connector.
- Anomaly logger.

To deactivate the virtual environment, run:

```bash
deactivate
```

---

# Part II – Retraining with Dataset v2 and Threshold Tuning

The second execution scenario demonstrates how the existing anomaly detection pipeline can be adapted to new manufacturing conditions and different sensor configurations.

Instead of modifying the model training, streaming, and prediction scripts, a new dataset is generated and the model is retrained using the updated features.

This section also demonstrates how changing the anomaly detection threshold can improve anomaly recall.

## 1) Clean Previous Runs

Before starting, stop all processes from the previous execution.

Remove previously generated datasets, model artifacts, feature configurations, and anomaly logs to avoid conflicts between Dataset v1 and Dataset v2.

```bash
rm -f factory_sensor_data_with_anomalies.csv
rm -f streaming_dataset.csv
rm -f model_training_dataset.csv
rm -f model.pkl
rm -f features.json
rm -f anomalies_log.csv
rm -rf mlflow_isolation_model
```

These commands remove generated files and the previous MLflow model package.

Removing the existing anomaly log is particularly important when changing sensor features, because the new dataset may require a different CSV header.

Optionally, remove the previous MLflow experiment history:

```bash
rm -rf mlruns
```

Only execute this command if you no longer need the previous MLflow experiment records.

Back up any results you want to retain before cleaning the project.

---

## 2) Activate the Virtual Environment

If you completed Part I, you can reuse the existing virtual environment:

```bash
source venv/bin/activate
```

If you are starting directly with Dataset v2 and have not yet configured the environment, run:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

These commands create the virtual environment, activate it, and install the required project dependencies.

If the dependency installation fails, use:

```bash
pip install numpy pandas scikit-learn mlflow flask joblib requests
```

---

## 3) Generate the Alternative Dataset

```bash
python dataset_v2.py
```

This command generates an alternative synthetic IoT dataset representing a different sensor configuration or manufacturing environment.

The alternative dataset introduces different sensor features, such as:

- Light exposure.
- Vibration.

The purpose of this dataset is to demonstrate that the anomaly detection pipeline is not limited to temperature, humidity, and sound volume measurements.

The generated data must follow the same file structure expected by the existing pipeline.

The training and streaming datasets are provided as:

```text
model_training_dataset.csv
streaming_dataset.csv
```

The remaining components reuse these filenames, while the sensor feature configuration is updated during model training.

---

## 4) Retrain the Isolation Forest Model

```bash
python train_model.py
```

This command trains a new Isolation Forest model using the alternative dataset.

The training script automatically identifies the new sensor features by selecting all dataset columns except the `anomaly` label.

The trained model and feature configuration are saved as:

```text
model.pkl
features.json
```

This replaces the previous model with a model trained specifically for the updated sensor configuration.

No changes to the core training script are required.

---

## 5) Evaluate Performance Before Threshold Tuning

Before changing the anomaly detection threshold, evaluate the retrained model using the default configuration.

```bash
python accuracy.py
```

This command evaluates the retrained model using the default anomaly threshold of `0.05`.

Review the following metrics:

- Confusion matrix.
- Anomaly precision.
- Anomaly recall.
- F1-score.
- Overall classification accuracy.

Pay particular attention to the number of false negatives and the anomaly recall score.

These results provide a baseline for comparison after threshold tuning.

---

## 6) Package the Retrained Model for MLflow

```bash
python log_model.py
```

This command packages the newly trained Isolation Forest model so that it can be served through the existing MLflow REST API.

The model package is saved in:

```text
mlflow_isolation_model/
```

The serving pipeline can now use the updated model and sensor feature configuration.

---

## 7) Start the New IoT Data Stream

```bash
python stream.py
```

This command starts the Flask server using the newly generated streaming dataset.

First, open:

http://127.0.0.1:5000/start

This starts the streaming process.

Then, in the same browser tab or a new one, navigate to:

http://127.0.0.1:5000/current

You can now inspect the current sensor readings from Dataset v2.

The Flask application automatically returns the columns available in the new streaming dataset without requiring changes to its implementation.

Keep this terminal running.

---

## 8) Understanding Anomaly Scores and Threshold Tuning

Isolation Forest assigns a decision score to each observation.

In this project:

- Higher scores indicate more normal observations.
- Lower scores indicate more anomalous observations.

The anomaly classification is determined by comparing the model score against a configurable threshold:

```python
anomaly = 1 if score < threshold else 0
```

The default threshold is:

```text
0.05
```

Increasing the threshold makes the model more sensitive to potentially anomalous observations.

For Dataset v2, the threshold is increased to:

```text
0.15
```

### Threshold Comparison

| Configuration | Threshold | Expected Behaviour |
|---|---:|---|
| Default | 0.05 | Lower anomaly detection sensitivity |
| Tuned | 0.15 | Higher anomaly detection sensitivity |

For an unchanged model and dataset, increasing the threshold can only maintain or increase the number of detected anomalies. This may improve anomaly recall but can also increase false positives.

The objective is to improve anomaly detection performance and investigate whether an anomaly recall of `1.0` can be achieved with the retrained model.

Threshold tuning changes the final classification decision without requiring the Isolation Forest model to be trained again.

---

## 9) Serve the Model with a Custom Threshold

Open a second terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Start the MLflow model server with the custom anomaly detection threshold:

```bash
ANOMALY_THRESHOLD=0.15 mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

This command starts the MLflow prediction server with the `ANOMALY_THRESHOLD` environment variable set to `0.15`.

The MLflow model wrapper must read this environment variable for the custom threshold to affect its predictions.

The prediction endpoint remains unchanged:

```text
http://127.0.0.1:5001/invocations
```

For Windows PowerShell, the equivalent commands are:

```powershell
$env:ANOMALY_THRESHOLD = "0.15"
mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

Keep the MLflow server running alongside the Flask streaming application.

---

## 10) Run the Stream-to-Model Connector

Open a third terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Run the connector:

```bash
python stream_to_model.py
```

This command connects the new IoT sensor stream to the retrained Isolation Forest model.

The model receives the updated sensor features and returns predictions using the configured anomaly detection threshold.

The prediction results can be monitored directly in the terminal.

---

## 11) Start the Anomaly Logger

Open a fourth terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Start the anomaly logger:

```bash
python anomaly_log.py
```

This command begins logging detected anomalies from Dataset v2.

The logger automatically loads the updated sensor features from `features.json` and generates a corresponding CSV header.

The output is saved to:

```text
anomalies_log.csv
```

The generated log contains:

- Timestamp.
- Sensor features from Dataset v2.
- Anomaly score.
- Anomaly classification.

The same logging script can therefore be reused with different sensor configurations without manually changing its CSV structure.

---

## 12) Evaluate Performance After Threshold Tuning

Open another terminal window in the project directory.

Activate the virtual environment:

```bash
source venv/bin/activate
```

Run the evaluation script using the same threshold as the MLflow model server:

```bash
ANOMALY_THRESHOLD=0.15 python accuracy.py
```

This command evaluates the retrained model using the adjusted anomaly detection threshold.

For Windows PowerShell:

```powershell
$env:ANOMALY_THRESHOLD = "0.15"
python accuracy.py
```

It is important to explicitly provide the custom threshold because the evaluation script otherwise defaults to `0.05`.

Compare the results against the baseline evaluation performed before threshold tuning.

| Metric | Before Tuning (0.05) | After Tuning (0.15) |
|---|---|---|
| Anomaly recall | Baseline result | Expected to remain equal or increase |
| False negatives | Baseline result | Expected to remain equal or decrease |
| False positives | Baseline result | May increase |
| Precision | Baseline result | Depends on additional predictions |
| F1-score | Baseline result | Depends on precision and recall |

An anomaly recall of `1.0` means that every labelled anomaly in the evaluated dataset was successfully detected.

However, recall alone does not describe the overall quality of the model. Precision and the confusion matrix should also be considered when selecting an appropriate threshold.

For a reliable assessment of generalisation, the selected threshold should subsequently be evaluated on independent data.

---

## 13) Stop the Application

After completing the experiment, press `Ctrl+C` in each running terminal to stop the application components.

Deactivate the virtual environment:

```bash
deactivate
```

---

# 📡 REST API Reference

## Flask Streaming API

Base URL:

```text
http://127.0.0.1:5000
```

| Method | Endpoint | Description |
|---|---|---|
| GET | `/start` | Starts the background sensor streaming process |
| GET | `/current` | Returns the current sensor reading in JSON format |

Retrieve the latest sensor reading using:

```bash
curl http://127.0.0.1:5000/current
```

---

## MLflow Prediction API

Base URL:

```text
http://127.0.0.1:5001
```

| Method | Endpoint | Description |
|---|---|---|
| POST | `/invocations` | Submits sensor measurements for anomaly prediction |

Example prediction request for Dataset v1:

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {
        "temperature": 21.12,
        "humidity": 49.85,
        "sound_volume": 101.43
      }
    ]
  }'
```

This command submits a single sensor observation to the deployed model.

The input feature names must match the features expected by the currently deployed model.

After switching to Dataset v2, the request must contain the corresponding new sensor features.

---

# 🔄 Dynamic Feature Handling

One of the main objectives of the project is to demonstrate a reusable machine learning pipeline that can support different datasets and sensor configurations.

During training, the `train_model.py` script automatically identifies the available sensor features:

```python
features = list(df.columns)
```

The ground-truth anomaly label is removed before feature selection.

The resulting feature list is saved in `features.json`:

```python
with open("features.json", "w") as f:
    json.dump(features, f)
```

The anomaly logger loads this configuration:

```python
with open("features.json", "r") as f:
    FEATURES = json.load(f)
```

Before sending sensor readings to MLflow, the logger extracts only the features expected by the model:

```python
cleaned = {k: sensor.get(k, None) for k in FEATURES}
```

This prevents additional fields, such as the ground-truth anomaly label, from being included in the prediction request.

The CSV header is also dynamically generated:

```python
header = ["timestamp", *FEATURES, "anomaly_score", "anomaly"]
```

As a result, the anomaly logger automatically adapts to the sensor features defined by the currently trained model.

This allows the same pipeline to be reused across different manufacturing scenarios, provided the new dataset contains compatible numeric sensor measurements and follows the expected file structure.

---

# 📊 Generated Files and Artifacts

The following files and directories are generated during project execution:

| File or Directory | Description |
|---|---|
| `venv/` | Python virtual environment |
| `factory_sensor_data_with_anomalies.csv` | Complete original synthetic dataset |
| `model_training_dataset.csv` | Dataset used for model training |
| `streaming_dataset.csv` | Dataset used for real-time sensor streaming |
| `features.json` | Dynamically generated sensor feature configuration |
| `model.pkl` | Serialized Isolation Forest model |
| `mlflow_isolation_model/` | MLflow-compatible model package |
| `mlruns/` | Local MLflow experiment and model tracking artifacts, if generated |
| `anomalies_log.csv` | Detected anomalies with timestamps and anomaly scores |

---

# 🖥️ Running Components

During real-time execution, the application components run in separate terminal windows.

| Terminal | Component | Command |
|---|---|---|
| Terminal 1 | Flask streaming server | `python stream.py` |
| Terminal 2 | MLflow model server | `mlflow models serve ...` |
| Terminal 3 | Stream-to-model connector | `python stream_to_model.py` |
| Terminal 4 | Anomaly logger | `python anomaly_log.py` |
| Terminal 5 | Model evaluation | `python accuracy.py` |

The Flask server and MLflow model server must remain running while the connector and anomaly logger are active.

Remember to activate the virtual environment in each new terminal:

```bash
source venv/bin/activate
```

---

# 🔧 Troubleshooting

## Missing Python Dependencies

If Python reports a missing module, ensure that the virtual environment is activated and install the required dependencies:

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install numpy pandas scikit-learn mlflow flask joblib requests
```

## MLflow Command Not Found

Make sure the virtual environment is activated in the terminal used to start the MLflow server:

```bash
source venv/bin/activate
```

If MLflow is still unavailable, install it:

```bash
pip install mlflow
```

## Sensor Data Is Not Updating

Make sure that the Flask server is running and that you have opened the following URL:

http://127.0.0.1:5000/start

After starting the stream, refresh:

http://127.0.0.1:5000/current

The `/current` endpoint returns the latest reading when requested rather than automatically refreshing the browser page.

## Connection Refused

Check whether both required servers are running:

- Flask: port `5000`.
- MLflow: port `5001`.

The connector and anomaly logger cannot operate correctly if either API is unavailable.

## Feature Mismatch

If the model receives unexpected sensor features, regenerate the dataset, retrain the model, and package it again:

```bash
python dataset_v2.py
python train_model.py
python log_model.py
```

Restart the running servers and application components after updating the model and feature configuration.

## Incorrect Anomaly Log Columns

When switching to a dataset with different sensor features, remove the previous anomaly log before starting the logger:

```bash
rm -f anomalies_log.csv
```

The logger will create a new CSV file with the updated feature names.

## Threshold Does Not Match Evaluation Results

Make sure the MLflow model server and evaluation script use the same anomaly detection threshold.

For the tuned configuration:

```bash
ANOMALY_THRESHOLD=0.15 mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

```bash
ANOMALY_THRESHOLD=0.15 python accuracy.py
```

The environment variable must also be supported by the MLflow model wrapper.

---

# ⚠️ Project Limitations

This project is a proof of concept designed to demonstrate the integration of machine learning and simulated IoT data streaming.

Current limitations include:

- Sensor readings are synthetically generated rather than collected from physical IoT devices.
- Streaming is simulated by cycling through a CSV dataset.
- The current evaluation script measures model performance on the training dataset.
- The optimal detection threshold may vary depending on sensor behaviour and operating conditions.
- Anomaly logs may contain repeated observations when the streaming dataset restarts.
- The application is intended for local execution rather than production deployment.

Independent validation, real-world sensor integration, fault tolerance, and production monitoring would be required before deploying the system in an actual manufacturing environment.

---

# 🎯 Project Objectives

The primary objectives of this project are to demonstrate:

- End-to-end machine learning pipeline development.
- Unsupervised anomaly detection using Isolation Forest.
- Real-time IoT sensor data simulation.
- REST API integration between independent application components.
- Machine learning model packaging and serving using MLflow.
- Dynamic sensor feature handling.
- Automated anomaly logging.
- Model retraining with alternative datasets.
- Anomaly detection threshold optimisation.
- Reusable machine learning architecture for manufacturing environments.

Together, Dataset v1 and Dataset v2 demonstrate how an anomaly detection system can be developed, deployed locally, evaluated, and adapted to changing sensor configurations without rebuilding the entire application.
