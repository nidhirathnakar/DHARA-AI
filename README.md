# 🌍 DHARA AI
### Understanding Earth. Predicting Tomorrow.

**DHARA AI** is an AI-powered Climate Intelligence and Environmental Analytics Platform that combines **Data Science, Machine Learning, Geospatial Analytics, and Retrieval-Augmented Generation (RAG)** to understand climate patterns, estimate rainfall, identify potential drought conditions, and make environmental research more accessible.

The platform aims to transform complex climate datasets and scientific research into meaningful insights through predictive models, interactive visualizations, and an AI-powered climate research assistant.

---

## 🎯 Problem Statement

Climate change and environmental risks are becoming increasingly important global challenges. However, climate datasets are often large, complex, and difficult to interpret.

Understanding historical rainfall patterns, identifying unusual climate conditions, estimating future precipitation, and accessing reliable scientific research can require significant technical expertise.

**DHARA AI aims to bridge this gap** by providing a unified platform for climate data analysis, predictive intelligence, geospatial visualization, and research-based question answering.

## 🚀 Key Features

### 1. Climate Data Analytics
- Analyze historical rainfall patterns and trends.
- Explore monthly and location-based precipitation.
- Identify rainfall anomalies and unusually wet or dry periods.
- Generate statistical insights from historical climate data.

### 2. Machine Learning-Based Rainfall Prediction
- Develop machine learning models to estimate monthly rainfall.
- Apply feature engineering to historical climate observations.
- Experiment with Random Forest and XGBoost algorithms.
- Evaluate predictive performance using appropriate regression metrics.

### 3. Drought Intelligence
- Calculate rainfall anomalies.
- Explore Standardized Precipitation Index (SPI)-based drought indicators.
- Identify locations experiencing unusually dry conditions.
- Visualize potential drought conditions through geospatial analytics.

### 4. AI-Powered Climate Research Assistant
- Implement a Retrieval-Augmented Generation (RAG) pipeline.
- Integrate trusted climate research documents.
- Retrieve relevant information using vector search.
- Generate context-aware answers with supporting source citations.

### 5. Interactive Climate Dashboard
- Explore climate information through interactive maps.
- Visualize historical rainfall trends and predictions.
- Compare precipitation patterns across locations.
- Access climate insights through a unified dashboard.
- Interact with the AI climate research assistant.

---

## 🧠 Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React.js, Tailwind CSS |
| Backend | Python, FastAPI |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Geospatial Analytics | Google Earth Engine, Leaflet |
| Data Visualization | Matplotlib, Seaborn |
| RAG Framework | LangChain |
| Vector Database | Qdrant |
| Deployment | Docker |

---

## 📊 Dataset and Data Sources

### Primary Dataset: CHIRPS v3 Daily Satellite

DHARA AI uses the Climate Hazards Center InfraRed Precipitation with Station Data (CHIRPS) dataset for its initial rainfall analytics and prediction pipeline.

**Dataset details:**

| Parameter | Description |
|---|---|
| Dataset | CHIRPS v3 Daily Satellite |
| Provider | Climate Hazards Center, UCSB |
| Access Platform | Google Earth Engine |
| Variable | Precipitation |
| Spatial Coverage | Quasi-global, 60°S to 60°N |
| Spatial Resolution | Approximately 0.05° |
| Analysis Period | 2010–2025 |
| Initial Sampling | 500 geographically distributed land locations |
| Temporal Aggregation | Monthly rainfall |

The initial dataset is designed around 500 sampled geographical locations, providing a manageable foundation for climate analysis and machine learning experimentation.

**Dataset Documentation:**
- [CHIRPS v3 Official Website](https://chc.ucsb.edu/data/chirps3)
- [Google Earth Engine Dataset Documentation](https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_SAT)

### Potential Additional Research Sources
- [NASA Earth Science](https://science.nasa.gov/earth-science/)
- [IPCC Assessment Reports](https://www.ipcc.ch/reports/)
- [World Meteorological Organization](https://wmo.int/)
- [UNDRR](https://www.undrr.org/)

---

## 🏗️ System Architecture

DHARA AI follows a modular architecture consisting of the following stages:

1. **Data Acquisition:** Collect precipitation data using Google Earth Engine.
2. **Data Engineering:** Clean, preprocess, aggregate, and validate climate datasets.
3. **Exploratory Data Analysis:** Investigate rainfall distributions, seasonal patterns, trends, and anomalies.
4. **Machine Learning:** Develop and evaluate rainfall prediction models.
5. **Drought Analytics:** Calculate rainfall anomalies and SPI-based indicators.
6. **RAG Pipeline:** Retrieve relevant information from trusted climate research documents.
7. **Backend API:** Expose climate analytics and AI capabilities through FastAPI.
8. **Frontend Dashboard:** Present climate insights through an interactive React application.
9. **Deployment:** Containerize and deploy the integrated platform.

---

## 📁 Project Structure

```text
DHARA-AI/
│
├── backend/
│   ├── data_engineering/
│   │   ├── acquisition/
│   │   ├── preprocessing/
│   │   └── validation/
│   │
│   ├── models/
│   ├── rag/
│   ├── api/
│   └── main.py
│
├── frontend/
│   └── src/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_climate_eda.ipynb
│
├── research_documents/
│
├── README.md
├── requirements.txt
└── Dockerfile
```

---

## 🔬 Machine Learning Approach

The initial machine learning task focuses on monthly rainfall estimation across sampled geographical locations.

Potential model features include:

- Historical monthly rainfall.
- Previous month rainfall (lag features).
- Three-month and six-month rainfall patterns.
- Month and seasonal information.
- Geographic coordinates (latitude and longitude).

The project will experiment with baseline regression models and tree-based algorithms such as Random Forest and XGBoost.

Model evaluation will use chronological train-test splits and appropriate metrics, including:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The objective is to assess model performance and generalization rather than simply produce predictions.

---

## 🎨 Brand Identity

| Element | Description |
|---|---|
| Brand Name | DHARA AI |
| Tagline | Understanding Earth. Predicting Tomorrow. |
| Domain | Climate Intelligence and Environmental AI |
| Design Theme | Modern Scientific |
| Primary Palette | Midnight Forest and Deep Emerald |
| Accent Colours | Signal Green and Mint |
| Typography | Space Grotesk and Inter |
| Brand Personality | Scientific, intelligent, trustworthy, innovative |

The visual identity combines environmental inspiration with a modern scientific interface, emphasizing clean data visualizations, geographical insights, and intuitive interactions.

---

## ⚠️ Scope and Limitations

- The initial dataset consists of 500 sampled locations, not complete global spatial coverage.
- Rainfall predictions are model estimates and should not be interpreted as official weather forecasts.
- Drought indicators are analytical estimates and are not official disaster warnings.
- Model performance and geographic generalization will be evaluated before presenting predictions.
- AI-generated research answers will be grounded in retrieved documents and supporting citations.

---

## 🌱 Project Vision

The vision of **DHARA AI** is to make climate information more understandable, accessible, and useful by combining environmental datasets with artificial intelligence.

By integrating predictive analytics, geospatial intelligence, and scientific research, DHARA AI aims to provide a unified environment for exploring climate patterns and understanding potential environmental risks.

### DHARA AI
**Understanding Earth. Predicting Tomorrow.** 🌍

---

*Developed as an AI, Machine Learning, and Data Science project focused on climate intelligence and environmental analytics.*
