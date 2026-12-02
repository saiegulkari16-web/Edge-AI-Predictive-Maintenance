# Deterministic Safety-Constrained Edge-AI Framework for RUL Prediction and Decision Support in Industrial IoT

## A software prototype combining Remaining Useful Life (RUL) prediction,edge-oriented feature reduction, deterministic risk rules, maintenance knowledge retrieval, local LLM explanations, a dashboard, and email alerts.

## Overview

- Industrial equipment can degrade over time, and unexpected failures can
  cause downtime, maintenance costs, and safety risks. This project
  explores a predictive-maintenance workflow using simulated
  turbofan-engine sensor data from NASA C-MAPSS FD001.

- The system estimates Remaining Useful Life (RUL) from sensor and
  operating-condition data, converts the prediction into a risk category
  using a deterministic safety decision engine, and presents the
  result through a dashboard and notification workflow. A local language
  model can explain the status and provide maintenance-oriented
  information using retrieved knowledge---but it does not calculate RUL
  and cannot override the deterministic safety logic.

This is an academic software prototype. It has not been deployed on
physical edge hardware or connected to certified industrial safety
equipment.

Key Features
- RUL estimation from sensor and operating-condition data
- NASA C-MAPSS FD001 data preprocessing and target generation
- Feature engineering using sensor readings and rolling statistics
- Random Forest and Gradient Boosting regression experiments
- Full (48-feature) vs. reduced (20-feature) representation experiment
- Deterministic NORMAL / WARNING / CRITICAL risk classification
- Persistence logic for consecutive critical observations
- Software-level emergency-shutdown recommendation after consecutive
  critical observations
- Keyword-based maintenance knowledge retrieval
- Local LLM explanation with Ollama and Llama 3.2 3B
- FastAPI backend for integration
- Streamlit dashboard for monitoring and decision support
- Email alert workflow using Gmail SMTP
- Testing of data processing, model inference, safety logic,
  retrieval, API, dashboard actions, and notification workflow


## System Architecture


## System Architecture

### 1. Edge AI and Safety Decision Pipeline

```mermaid
flowchart LR
    A["NASA C-MAPSS FD001<br/>Sensor Data"]

    subgraph EDGE["Edge Processing and ML"]
        direction TB
        B["Data Ingestion"]
        C["Data Validation"]
        D["Preprocessing"]
        E["Feature Extraction"]
        F["Data Reduction"]
        G["Random Forest"]
        H["RUL Prediction"]

        B --> C --> D --> E --> F --> G --> H
    end

    subgraph SAFETY["Deterministic Safety Layer"]
        direction TB
        I["Safety Decision Engine"]
        J["Risk State"]
        K["Maintenance Recommendation"]

        I --> J --> K
    end

    subgraph APP["Application Layer"]
        direction TB
        L["FastAPI Backend"]
        M["Streamlit Dashboard"]
        N["Notification Engine"]
        O["Email Notification"]

        L --> M
        L --> N --> O
    end

    A --> B
    H --> I
    K --> L
```


### 2. RAG-Based Maintenance Explanation

```mermaid
flowchart LR
    subgraph KNOWLEDGE["Maintenance Knowledge"]
        direction TB
        A["Maintenance Documents"]
        B["Knowledge Ingestion"]
        C["Knowledge Base"]
        D["Keyword-Based Retrieval"]

        A --> B --> C --> D
    end

    E["Risk State and<br/>Maintenance Recommendation"]

    subgraph LLM["Local Explanation Layer"]
        direction TB
        F["Ollama Local LLM"]
        G["Maintenance Explanation"]

        F --> G
    end

    H["FastAPI Backend"]
    I["Streamlit Dashboard"]

    D --> F
    E --> F
    G --> H --> I
```



## Architecture Layers

| Layer | Responsibility |
|---|---|
| **Data & Preprocessing** | Validate observations, clean data, preserve engine/cycle information, create targets and features. |
| **Prediction** | Estimate Remaining Useful Life (RUL) using trained regression models. |
| **Safety Decision** | Apply fixed thresholds and critical-streak logic to model output. |
| **Knowledge & Explanation** | Retrieve maintenance knowledge and provide contextual explanations using a local LLM. |
| **Application** | Expose functionality through FastAPI, display results in Streamlit, and send email alerts. |

## Workflow

1. Input: Load engine sensor observations and operating settings.
2. Validation & preprocessing: Check the schema and data quality;
   prepare the input for feature engineering.
3. RUL target construction: For training engines, calculate the
   target from the last recorded cycle and current cycle.
4. Feature engineering: Use sensor/operating values and rolling
   statistical features.
5. Model training and evaluation: Train regression models and
   assess their predictions using MAE, RMSE, and R².
6. Feature-reduction experiment: Compare 48 features against a
   reduced 20-feature representation.
7. Inference: Predict RUL for an observation or machine profile.
8. Deterministic risk evaluation: Convert predicted RUL into a risk
   state and action recommendation.
9. Persistence logic: Track consecutive critical observations;
   after the configured streak, produce a software-level
   emergency-shutdown recommendation.
10. Maintenance retrieval and explanation: Retrieve relevant
    maintenance knowledge and use the local LLM to generate explanatory
    support.
11. Presentation & notification: Return results through the backend,
    dashboard, and email notification workflow.

## Dataset

The project uses **NASA C-MAPSS FD001**, a simulated turbofan-engine degradation dataset.

| Dataset Detail | Value |
|---|---|
| Training engine units | 100 |
| Training observations | 20,631 |
| Original columns | 26 |
| Operating settings | 3 |
| Sensor measurements | 21 |
| Target variable | Remaining Useful Life (RUL), measured in cycles |


- The training data includes an engine identifier, operating cycle,
  operating settings, and sensor measurements. RUL targets are generated
  based on the difference between the engine's last recorded cycle and the
  current cycle.

- Dataset scope: Results are specific to the simulated C-MAPSS
  turbofan data and the experiment setup. Applying the approach to
  another machine type requires suitable data, feature adaptation,
  retraining, and validation.

## Machine Learning
The project evaluates two regression models:

- Random Forest Regressor
- Gradient Boosting Regressor
  Sensor measurements and rolling statistical features are used to capture
  operating patterns and degradation-related changes.
  Evaluation metrics
- MAE (Mean Absolute Error): Average absolute prediction error.
- RMSE (Root Mean Squared Error): Penalizes larger prediction
  errors more strongly.
- R² (Coefficient of Determination): Indicates how much variation
  is explained by the model.
- Training time: Time required to fit the model.
- Inference time: Recorded time required to generate predictions.


## Recorded Model Results

| Evaluation Protocol | Model | Features | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Unseen Engines (81–100) | Random Forest | 48 | 36.1369 | 51.2730 | 0.5622 |
| Unseen Engines (81–100) | Gradient Boosting | 48 | 36.2383 | 50.3036 | 0.5786 |
| Official NASA FD001 Test | Random Forest | 48 | 21.1412 | 29.5303 | 0.4950 |
| Official NASA FD001 Test | Gradient Boosting | 48 | 22.9009 | 30.2159 | 0.4713 |

## Edge-Oriented Feature Reduction

The experiment compares the full feature representation with a reduced one to evaluate the trade-off between computational efficiency and predictive performance.

| Metric | Full Features | Reduced Features |
|---|---:|---:|
| Feature Count | 48 | 20 |
| Training Time (s) | 20.1483 | 8.6309 |
| Inference Time (s) | 0.0823 | 0.0802 |
| MAE | 36.1369 | 39.0636 |
| RMSE | 51.2730 | 54.8773 |
| R² | 0.5622 | 0.4985 |

- The reduced representation uses approximately 58.33% fewer features
  and records a lower training time in this experiment, with some
  reduction in predictive performance.

- This is an edge-oriented software experiment, not evidence of
  deployment or benchmarking on a physical edge device. The recorded
  inference-time difference is small and should be interpreted within the
  experimental setup.

## Deterministic Safety Decision Engine

The model's RUL estimate is passed to a rule-based decision engine. The
language model is not allowed to modify or override this decision.

 
| Predicted RUL | Risk Level | Recommended Action |
|---|---|---|
| Above 50 cycles | NORMAL | Continue operation |
| 21–50 cycles | WARNING | Maintenance alert |
| 20 cycles or less | CRITICAL | Critical monitoring |

## Critical Persistence Logic
- The system tracks consecutive critical observations. After three
  consecutive critical observations, it produces an EMERGENCY_SHUTDOWN
  recommendation.

- This is a software recommendation only. The prototype does not
  control a physical actuator, shut down a real machine, or replace a
  certified safety system.

## Maintenance Knowledge & Local AI

- Knowledge source: Local maintenance knowledge files
- Retrieval: Keyword-based retrieval
- LLM runtime: Ollama
- Model: Llama 3.2 3B
- Purpose: Explanations, maintenance-oriented information, and  decision support
 
• The LLM receives relevant retrieved passages as context. It is used for
  natural-language explanations and assistance---not RUL calculation, risk
  classification, or safety control.
 
## Application Layer

1. FastAPI Backend
The backend connects the prediction, safety, knowledge-retrieval, and
application modules through APIs.

2. Streamlit Dashboard
The dashboard provides an interface for:
- Machine identification and operating cycle
- Predicted RUL
- Risk category and status
- Sensor/operational information and visualizations
- Maintenance recommendations
- Alert information/history
- Maintenance-oriented chatbot interaction

3. Email Notifications
The project includes an email notification workflow for important
machine conditions, implemented using Gmail SMTP. Notification delivery
was tested during development.

4. Screenshots
Add project screenshots to docs/images/ and update the filenames
below. Use screenshots from the actual application---avoid fabricated or
mock screenshots.

### 1) Dashboard overview

![Dashboard](screenshots/Dashboard.png)


### 2) Normal state

![Normal Condition](screenshots/Normal%20Condition.png)

### 3) Warning state

![Warning Condition](screenshots/Warning%20Condition.png)


### 4) Critical state

![Critical Condition](screenshots/Critical%20Condition.png)


### 5) Notification history

![Notification History](screenshots/Notification%20History.png)


### 6) Decision Engine

![Decision Engine](screenshots/Decision%20Engine.png)


### 7) Email alert

![Email Notification](screenshots/Email%20Notification.png)



## Technology Stack


| Technology | Role |
|---|---|
| Python | Core implementation |
| Pandas / NumPy | Data processing and numerical operations |
| Scikit-learn | Machine-learning model development |
| Random Forest | RUL regression |
| Gradient Boosting | Comparative RUL regression |
| FastAPI | Backend API |
| Streamlit | Dashboard and user interface |
| Ollama | Local LLM runtime |
| Llama 3.2 3B | Local explanation model |
| Keyword Retrieval | Maintenance knowledge lookup |
| Gmail SMTP | Email notifications |


## Repository Structure


```text
Edge_AI/
├── agent/
│   ├── agentic_ai.py
│   ├── decision.py
│   ├── tools.py
│   └── prompts/
├── backend/
│   ├── main.py
│   ├── api/
│   │   └── routes.py
│   └── database/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   ├── cleaned/
│   ├── processed/
│   └── sample/
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── methodology.md
│   └── results.md
├── edge/
│   ├── ingestion.py
│   ├── input_validator.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   └── data_reduction.py
├── experiments/
│   ├── edge_vs_cloud.py
│   ├── final_model_comparison.py
│   ├── fresh_data_test.py
│   ├── official_test_evaluation.py
│   ├── rul_analysis.py
│   ├── sensor_analysis.py
│   └── results/
├── ml/
│   ├── train.py
│   ├── predict.py
│   └── models/
├── notification/
│   ├── notification_engine.py
│   ├── email_sender.py
│   └── alert_history.py
├── rag/
│   ├── ingest.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   ├── documents/
│   └── knowledge_base/
├── safety/
│   └── safety_engine.py
├── screenshots/
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```


## Setup

1. Clone the repository
git clone <REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
2. Create and activate a Python environment
python -m venv .venv
Windows (PowerShell):
.venv\Scripts\Activate.ps1
Linux/macOS:
source .venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
4. Prepare the dataset
Download NASA C-MAPSS FD001 from the official dataset source and place
it in the location expected by the project. Do not commit datasets or
secrets unless the repository's license and policy explicitly allow it.
5. Configure local AI
Install Ollama, pull the model used by the project, and ensure the local
runtime is available before starting the application.
ollama pull llama3.2:3b
6. Configure environment variables
Create a local .env file if the application uses environment-based
configuration. Never commit credentials.

- Example placeholders (replace with the actual variable names required by
  the code):

  - EMAIL_HOST=`<smtp-host>`
  - EMAIL_PORT=`<smtp-port>`
  - EMAIL_USER=`<your-email>`
  - EMAIL_PASSWORD=`<app-password>`

7. Run the application
Use the actual entry-point commands from the repository. Typical
development commands for FastAPI and Streamlit may look like:
8. API (example; adjust module path)
uvicorn <api_module>:app --reload

9. Dashboard (example; adjust script path)
streamlit run <dashboard_script>.py

## Testing

- Dataset loading and schema validation
- Preprocessing and feature engineering
- Model prediction
- Deterministic risk thresholds
- Critical-streak behavior
- Knowledge retrieval and local LLM interaction
- Backend API behavior
- Dashboard actions
- Email notification workflow

These tests demonstrate behavior on the tested inputs; they are not
validation on physical industrial equipment.


## Limitations & Safety Disclaimer
- The dataset is simulated NASA C-MAPSS turbofan data, not live
  industrial sensor data.
- Model performance is specific to the dataset, feature set, model
  settings, and evaluation protocol.
- The reduced-feature experiment trades predictive performance for a
  smaller representation.
- The retrieval mechanism is keyword-based.
- The LLM provides explanations; it is not the prediction or safety
  authority.
- The emergency-shutdown output is a software recommendation, not a
  physical control action.
- No physical edge-device deployment or certified safety-system
  integration has been completed.
- Real-world use requires machine-specific data, validation, testing,
  hardware evaluation, and appropriate safety engineering.


## Future Work
Potential next steps include:
- Validate against real industrial sensor datasets
- Evaluate on an actual edge device
- Measure latency, memory, CPU, energy, and communication overhead
- Improve retrieval beyond keyword matching
- Investigate model optimization and deployment formats suitable for
  edge hardware
- Add monitoring for data drift and model degradation
- Retrain and validate for additional machine types
- Integrate with certified industrial safety systems only through
  appropriate engineering and validation


## Acknowledgements
We acknowledge NASA for providing the C-MAPSS turbofan-engine simulation
dataset and the open-source libraries and tools used in this prototype.


## References
- T. Hafeez, L. Xu, and G. McArdle, “Edge Intelligence for Data Handling and 
  Predictive Maintenance in IIoT,” IEEE Access, vol. 9, pp. 49355–49375, 2021. 
  DOI: 10.1109/ACCESS.2021.3069137

- A. Saxena and K. Goebel, “Turbofan Engine Degradation Simulation Data Set,” 
  NASA Ames Prognostics Data Repository, NASA Ames Research Center, 
  2008. NASA Dataset Repository.

- “Remaining Useful Life (RUL) Prediction Methods for Machine Health 
   Estimation and Fault Diagnosis: A Comprehensive Review of Latest 
   Techniques and Future Prospects,” Engineering Reports, 2026. DOI: 
   10.1002/eng2.70699.


## Project Team
Bachelor of Technology --- Electronics Engineering
G H Raisoni College of Engineering, Nagpur

Project guide: Dr. Dinesh Padole

Team members: Saie Gulkari, Apurva Patle, Kashish Bhanarkar, Tanushri Naukarkar.

