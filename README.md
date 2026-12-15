# Data science portfolio

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-2E7D32)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![PuLP](https://img.shields.io/badge/PuLP-Linear%20Programming-6A1B9A)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

These are applied data science projects in predictive modeling, experimentation, optimization and LLM applications. Each one starts from a business question, works through the data and the method, and ends with a result and what it means for the decision. Every project folder has a write-up covering the question, the data, the method, the results, the limitations and how to reproduce it.

## Projects

| Project | Business question | Methods | Result |
|---|---|---|---|
| [Credit risk modeling](Credit%20Risk%20Analysis/) | Which loan applicants are likely to default? | Logistic regression, XGBoost, LightGBM, SHAP, Streamlit app | Test AUC rises from 0.849 with the logistic baseline to 0.954 with cross-validated XGBoost and LightGBM, on 32,581 loans |
| [Marketing A/B test](AB_testing/) | Did the ad campaign cause more conversions than a PSA control? | Chi-square test, Bayesian Beta-Binomial model, confidence intervals | Conversion rate up 0.77 points (95% CI 0.60 to 0.94); about 4,300 extra conversions across 588,101 users |
| [Operations optimization](Optimization/) | What production mix, shipping plan and screening schedule maximize profit or minimize cost? | Linear and mixed-integer programming (PuLP, CBC) | $2,230 minimum-cost supply network; $2,700 production plan; $20,993 cinema schedule |
| [RAG chatbot over CSV data](AI%20Chatbot/) | Can a non-technical user ask questions of a dataset in plain English? | Sentence embeddings, ChromaDB vector search, Qwen 2.5 LLMs, Streamlit | Streaming answers grounded in retrieved rows, with upload and indexing from the UI |

### Smaller studies

| Project | Summary |
|---|---|
| [Tree-ensemble feature transformations](Gradient%20Boost/) | Compares random forest and gradient boosting with "leaf embedding + logistic regression" pipelines, the approach used in click-through-rate models |
| [Regression techniques](Regression%20Model%20Examples/) | Reference notebooks for OLS, ridge, lasso, elastic net, quantile and robust regression, with guidance on when to use each |
| [Yu-Gi-Oh! card prices](Yugioh%20Forecast/) | Exploratory analysis of price by rarity, and a cross-validated test showing that market price alone does not predict set price |
| [Titanic survival (Kaggle)](Kaggle%20Competition/Titanic_Disaster_Learning/) | An early random forest project, kept with a written review of what I would now do differently |
| [Python and OOP fundamentals](Python/Object-Oriented-Functions/) | Programming exercises that move from procedural code to class-based designs |

## Skills and where to find them

| Area | Techniques | Projects |
|---|---|---|
| Supervised learning | Classification, regression, gradient boosting, random forests, regularization | Credit risk, Titanic, Regression techniques, Tree ensembles |
| Model evaluation | ROC/AUC, precision and recall, confusion matrices, k-fold and out-of-bag validation, hyperparameter search | Credit risk, Titanic, Yu-Gi-Oh! |
| Interpretability | SHAP values, feature importance, coefficient paths | Credit risk, Regression techniques |
| Statistics and experimentation | Hypothesis testing, frequentist and Bayesian A/B analysis, confidence intervals, effect-size estimation | Marketing A/B test |
| Optimization | LP and MILP formulation, network flow, capacity planning, reading binding constraints | Operations optimization |
| NLP and LLMs | Text embeddings, vector search, retrieval-augmented generation, prompt design | RAG chatbot |
| Communication and delivery | Interactive Streamlit apps, written case studies, reproducible environments | Credit risk, RAG chatbot |

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, LightGBM, SHAP, PuLP, Matplotlib, Seaborn, Plotly, Streamlit, ChromaDB, sentence-transformers, Hugging Face Hub, Jupyter.

## Getting started

```bash
git clone https://github.com/mfearing1234/Data_science_model_builds.git
cd Data_science_model_builds
pip install -r requirements.txt
```

Run the credit risk app:

```bash
streamlit run "Credit Risk Analysis/app.py"
```

Run the RAG chatbot (it needs a free Hugging Face token; see its [README](AI%20Chatbot/)):

```bash
cd "AI Chatbot"
cp .env.example .env
streamlit run app.py
```

The repository also includes a [Dev Container](.devcontainer/devcontainer.json). Opening it in GitHub Codespaces installs the dependencies and starts the credit risk app.

Most datasets are downloaded from Kaggle at runtime with [`kagglehub`](https://github.com/Kaggle/kagglehub). The smaller ones are stored in their project folders.

## Repository structure

```text
.
├── Credit Risk Analysis/        # default prediction notebook and Streamlit app
├── AB_testing/                  # marketing experiment: frequentist and Bayesian
├── Optimization/                # LP and MILP models with PuLP
├── AI Chatbot/                  # RAG chatbot over CSV data
├── Gradient Boost/              # tree-ensemble feature transformations
├── Regression Model Examples/   # regression technique reference notebooks
├── Yugioh Forecast/             # card price EDA and regression
├── Kaggle Competition/          # Titanic survival classifier
├── Python/                      # OOP fundamentals
├── requirements.txt
└── .devcontainer/               # Codespaces configuration
```
