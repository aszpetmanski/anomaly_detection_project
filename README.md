# IoT Anomaly Detection – Isolation Forest & MLflow

## 📌 Overview

This project demonstrates real-time anomaly detection in a simulated manufacturing environment using IoT sensor data, Isolation Forest, Flask and MLflow.

The pipeline dynamically adapts to different sensor configurations after model retraining without modifying the core application scripts.

The project covers two scenarios:

- **Dataset v1:** Building and running the initial anomaly detection pipeline.
- **Dataset v2:** Retraining the model with different sensor features and improving anomaly recall through threshold tuning.

## 🚀 Features

- Synthetic IoT sensor data generation.
- Real-time sensor streaming via Flask.
- Unsupervised anomaly detection using Isolation Forest.
- Model serving via MLflow REST API.
- Dynamic sensor feature handling.
- Automatic anomaly logging to CSV.
- Model evaluation, retraining and threshold tuning.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Dataset Generator] --> B[Training Dataset]
    A --> C[Streaming Dataset]
    B --> D[Isolation Forest Training]
    D --> E[MLflow Model Server]
    D --> F[Feature Configuration]
    D --> G[Model Evaluation]
    C --> H[Flask Streaming API]
    H --> I[Stream-to-Model Connector]
    I <--> E
    H --> J[Anomaly Logger]
    J <--> E
    F --> I
    F --> J
    J --> K[Anomaly Log CSV]
```

## 🛠️ Tech Stack

Python, Flask, scikit-learn, MLflow, pandas, NumPy, joblib and Requests.

## 📁 Project Structure

```text
.
├── create_dataset.py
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

| File | Description |
|---|---|
| `create_dataset.py` | Generates the original IoT dataset. |
| `dataset_v2.py` | Generates an alternative dataset. |
| `train_model.py` | Trains the Isolation Forest model. |
| `log_model.py` | Packages the model for MLflow. |
| `stream.py` | Runs the Flask sensor streaming API. |
| `stream_to_model.py` | Connects the sensor stream to MLflow. |
| `anomaly_log.py` | Saves detected anomalies to CSV. |
| `accuracy.py` | Evaluates model performance. |

---

# Part I – Running the Project with Dataset v1

## 1. Project Setup

Clone or download the repository and open a terminal in the project directory.

**Python 3.12 is recommended** to avoid dependency compatibility issues.

On macOS, Python 3.12 can be installed using Homebrew:

```bash
brew install python@3.12
```

Create a virtual environment using the recommended Python version:

```bash
python3.12 -m venv venv
```

Alternatively, if your default Python version is already compatible:

```bash
python3 -m venv venv
```

Activate the virtual environment:

```bash
source venv/bin/activate
```

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Dependency installation issues may occur when using a newer Python version that is not yet supported by all required packages. If this happens, use Python 3.12 or try installing the dependencies manually:

```bash
pip install numpy pandas scikit-learn mlflow flask joblib requests
```

Remember to activate the virtual environment in every new terminal.

## 2. Generate the Dataset

```bash
python3 create_dataset.py
```

The script generates 1,200 synthetic sensor readings using Gaussian distributions.

| Sensor | Mean | Standard Deviation |
|---|---:|---:|
| Temperature | 21 °C | 0.2 |
| Humidity | 50% | 1 |
| Sound volume | 100 dBA | 5 |

Anomalies are intentionally injected and labelled according to predefined conditions.

| Sensor | Anomaly Condition |
|---|---|
| Temperature | Above 25°C |
| Humidity | Below 30% or above 70% |
| Sound volume | Above 120 dBA |

The dataset is divided into:

- **200 records** for model training.
- **1,000 records** for real-time streaming.

The ground-truth anomaly labels are used for evaluation and excluded from model training.

## 3. Train the Model

```bash
python3 train_model.py
```

The Isolation Forest model is trained using the following configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `contamination` | `auto` |
| `random_state` | 42 |

The training script automatically identifies sensor features by excluding the ground-truth `anomaly` column.

Generated files:

- `model.pkl` – Trained model.
- `features.json` – Sensor features expected by the model.

## 4. Package the Model for MLflow

```bash
python3 log_model.py
```

The MLflow-compatible model is saved in:

```text
mlflow_isolation_model/
```

## 5. Start the IoT Data Stream

**Terminal 1**

```bash
python3 stream.py
```

Open the following URL to start streaming:

http://127.0.0.1:5000/start

View the current sensor reading:

http://127.0.0.1:5000/current

Sensor readings are updated every second. Refresh the page to retrieve the latest reading.

The application automatically restarts the stream after reaching the end of the dataset.

## 6. Start the MLflow Model Server

**Terminal 2**

```bash
source venv/bin/activate
```

```bash
mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

The model is available through the prediction endpoint:

http://127.0.0.1:5001/invocations

Keep both servers running.

## 7. Run the Stream-to-Model Connector

**Terminal 3**

```bash
source venv/bin/activate
python3 stream_to_model.py
```

The connector continuously retrieves sensor readings from Flask and submits them to MLflow for anomaly detection.

Prediction results are displayed in the terminal.

## 8. Start the Anomaly Logger

**Terminal 4**

```bash
source venv/bin/activate
python3 anomaly_log.py
```

Detected anomalies are automatically saved to:

```text
anomalies_log.csv
```

The CSV file contains timestamps, sensor readings, anomaly scores and predicted anomaly classifications.

The logger dynamically adapts its CSV columns using `features.json` and can operate independently of the stream-to-model connector.

## 9. Evaluate Model Performance

**Terminal 5**

```bash
source venv/bin/activate
python3 accuracy.py
```

The evaluation script reports:

- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1-score.

The default anomaly detection threshold is `0.05`.

## 10. Stop the Application

Press `Ctrl+C` in each terminal running an active process.

To deactivate the virtual environment:

```bash
deactivate
```

---

# Part II – Retraining with Dataset v2

This scenario demonstrates how the existing pipeline can adapt to different sensor features and improve anomaly recall through threshold tuning.

## 1. Clean Previous Runs

Stop all running application components before removing previously generated files.

```bash
rm -f factory_sensor_data_with_anomalies.csv
rm -f streaming_dataset.csv
rm -f model_training_dataset.csv
rm -f model.pkl
rm -f features.json
rm -f anomalies_log.csv
rm -rf mlflow_isolation_model
```

Optionally, remove the previous MLflow experiment history:

```bash
rm -rf mlruns
```

Back up any results you want to retain before executing these commands.

## 2. Generate the Alternative Dataset

Activate the existing virtual environment:

```bash
source venv/bin/activate
```

If you have not configured the environment yet, follow the Project Setup instructions in Part I.

Generate the new dataset:

```bash
python3 dataset_v2.py
```

Dataset v2 introduces different sensor features, such as light exposure and vibration.

The remaining pipeline scripts automatically adapt to the new sensor configuration.

## 3. Retrain and Package the Model

```bash
python3 train_model.py
python3 log_model.py
```

The model and feature configuration are automatically updated based on the new dataset.

No modifications to the core training, streaming or logging scripts are required.

## 4. Evaluate the Baseline Model

```bash
python3 accuracy.py
```

Review the anomaly recall, precision, F1-score and confusion matrix using the default threshold of `0.05`.

## 5. Threshold Tuning

Increase the anomaly detection threshold to `0.15` and evaluate the model again:

```bash
ANOMALY_THRESHOLD=0.15 python3 accuracy.py
```

Compare the results before and after threshold tuning. The objective is to investigate whether an anomaly recall of `1.0` can be achieved while maintaining acceptable precision.

A higher threshold increases detection sensitivity but may also increase false positives.

## 6. Run the Updated Pipeline

Follow the same execution steps as in Part I:

| Terminal | Command |
|---|---|
| 1 | `python3 stream.py` |
| 2 | `mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001` |
| 3 | `python3 stream_to_model.py` |
| 4 | `python3 anomaly_log.py` |

To serve the model with the adjusted threshold instead, use the following command in Terminal 2:

```bash
ANOMALY_THRESHOLD=0.15 mlflow models serve -m mlflow_isolation_model --no-conda -h 127.0.0.1 -p 5001
```

Remember to activate the virtual environment in each terminal and start the sensor stream at:

http://127.0.0.1:5000/start

The pipeline now operates with the updated sensor features without requiring changes to the core implementation.

---

## ⚠️ Limitations

- Sensor readings are synthetically generated.
- Real-time streaming is simulated using a CSV dataset.
- Model evaluation is performed on the training dataset rather than an independent test dataset.
- Threshold tuning may increase false positives.
- The application is designed for local execution as a proof of concept.
