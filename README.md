# Agentic AI Framework for Vital Sign Monitoring

A confidence-driven agentic AI framework for intelligent vital sign assessment, personalised patient monitoring and automated report generation. The system combines deterministic rule-based reasoning, Retrieval-Augmented Generation (RAG), multidimensional confidence scoring and constrained LLM-based explanations.

**Project Status:** Under active development — functional research prototype.

## Overview

Conventional threshold-based vital sign monitoring systems may overlook individual patient history, measurement reliability and contextual information.

This project explores a hybrid AI framework that incorporates these factors into the assessment process while maintaining deterministic control over severity classification. The system identifies insufficient evidence, performs targeted retrieval, generates adaptive follow-up questions and reassesses confidence before producing a structured report.

## Key Features

- **Agentic reasoning:** Dynamic routing based on severity and confidence dimensions.
- **Retrieval-Augmented Generation:** Retrieves relevant medical knowledge and longitudinal patient history.
- **Multidimensional confidence scoring:** Evaluates six independent dimensions of assessment reliability.
- **Personalised baselines:** Maintains rolling patient-specific baselines using historical readings.
- **Adaptive follow-up questioning:** Generates targeted questions based on weaknesses in available evidence.
- **Constrained LLM generation:** Validates generated explanations against structured assessment results.
- **Role-based dashboards:** Separate interfaces for doctors and patients.
- **Automated reporting:** Generates PDF and HTML assessment reports.
- **Alert escalation:** Supports doctor notifications, measurement verification and configurable emergency escalation.

## System Architecture

```mermaid
flowchart TD
    A[Patient Vitals and History] --> B[Data Validation]
    B --> C[Medical Knowledge Retrieval]
    C --> D[Rule-Based Severity Assessment]
    D --> E[Multidimensional Confidence Scoring]
    E --> F{Sufficient Confidence?}
    F -->|No| G[Targeted Retrieval and Verification]
    G --> H[Adaptive Follow-up if Applicable]
    H --> I[Confidence Reassessment]
    F -->|Yes| J[Structured Final Assessment]
    I --> J
    J --> K[Constrained LLM Explanation]
    K --> L[Explanation Validation]
    L --> M[Patient Report]
    J --> N[Alert Management]
```

Severe readings bypass exploratory follow-up questions and are prioritised by the alert system.

## Confidence Assessment

Unlike a single confidence score, the framework evaluates six dimensions of evidence reliability.

| Dimension | Description |
|---|---|
| C_B | Basic individual evidence |
| C_T | Temporal and historical evidence |
| C_X | Cross-vital interactions |
| C_H | Habit and contextual support |
| C_S | Severity and progression |
| C_M | Measurement reliability |

Each dimension is scored between 0 and 1. Dimensions scoring below 0.6 trigger appropriate retrieval or verification actions.

Confidence scores measure the reliability of available evidence without overriding the deterministic severity classification.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Database | SQLite |
| LLM Integration | Ollama |
| Knowledge Retrieval | Keyword-based RAG |
| Assessment Engine | Deterministic clinical rules |
| Notifications | Twilio |
| Reporting | PDF and HTML |

## Repository Structure

```
agentic-vital-sign-monitoring/
├── app.py
├── pipeline.py
├── agents.py
├── confidence.py
├── rules.py
├── rulebook.json
├── history.py
├── database.py
├── llm.py
├── report.py
├── alerts.py
├── notify.py
├── escalation_worker.py
├── demo.py
├── medical_knowledge.txt
├── patients.json
├── requirements.txt
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/himanig12/agentic-vital-sign-monitoring.git
cd agentic-vital-sign-monitoring
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

Run the standalone demonstration:

```bash
python demo.py
```

Run with Ollama-based explanation generation:

```bash
python demo.py --ollama
```

The application automatically initialises its SQLite database using the provided synthetic patient dataset. Phone notifications are simulated unless explicitly configured.

## Current Limitations and Future Work

- Systematic evaluation of confidence scoring and assessment reliability.
- Evaluation against clinically validated datasets.
- Improved medical knowledge retrieval.
- Integration with real-time vital sign monitoring devices.
- Performance and scalability improvements.
- Further validation of generated explanations and alert mechanisms.

## Disclaimer

This project is an ongoing research prototype developed using synthetic patient data. It is not clinically validated and is not intended for medical diagnosis, treatment or real-world clinical decision-making.
