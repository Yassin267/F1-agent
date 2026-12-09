# Formula 1 Graph-RAG — Milestone 3

A Streamlit application for historical Formula 1 question answering and pre-race podium prediction. Both paths use the existing Milestone 2 Neo4j knowledge graph. Historical answers are grounded in parameterized Cypher results; predictions use the saved Milestone 1 Random Forest pipeline and local SHAP explanations.

## Repository contents

| File | Purpose |
|---|---|
| `backend.py` | Intent classification, entity extraction, Cypher templates, graph retrieval, clarification and session cache |
| `llm.py` | Groq integration, grounded prompts, zero/few-shot modes and response logging |
| `prediction.py` | Feature validation, saved pipeline inference and SHAP |
| `app.py` | Streamlit chat, retrieval trace and prediction interface |
| `models/podium.joblib` | Saved preprocessing pipeline and trained model |
| `export_cell.py` | Model export helper (retain the original preprocessing notebook alongside it) |
| `evaluate.py` | 60-item labelled intent test and confusion matrices |
| `evaluate_llm.py` | 45 QA items and five prediction cases, three models and two prompting styles |
| `rerun_controlled.py` | Controlled prompt improvement experiment using frozen payloads |
| `print_qualitative_final.py` | Prints 40 questions and 120 model answers for manual rating |
| `intent_results.json`, `llm_evaluation.json`, `llm_controlled_results.json` | Saved experimental evidence |
| `Milestone_3_Report_Submission.pdf` | Technical report, results and limitations |
| `requirements.txt`, `config.example.txt` | Dependencies and configuration template |

Include the original Milestone 1 preprocessing notebook and Milestone 2 graph import scripts/data in the repository (or documented reproducible access to them). Their exact filenames and fresh-install import commands have not been verified here.

## Setup and execution

Requirements: Python 3.11, Conda, Docker Desktop, the populated Neo4j database, and a Groq API key. Keep scikit-learn at 1.6.1 for compatibility with the saved model.

From the repository root, for a new environment:

```bash
conda create -n milestone3 python=3.11 -y
conda activate milestone3
python -m pip install -r requirements.txt
python -m pip install scikit-learn==1.6.1
```

For an existing environment, activate it rather than recreating it. Start the existing populated database:

```bash
docker start f1-neo4j
cp config.example.txt config.txt  # only if config.txt does not already exist
```

Edit `config.txt` with the actual connection settings, for example:

```ini
URI=bolt://localhost:7687
USERNAME=neo4j
PASSWORD=YOUR_LOCAL_PASSWORD
DATABASE=neo4j
```

The example assumes the existing container exposes port 7687. Starting an empty Neo4j instance is not sufficient: the Milestone 2 graph must already be imported.

Launch:

```bash
conda run --no-capture-output -n milestone3 python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). Enter the Groq key in the API configuration sidebar or supply `GROQ_API_KEY` through the environment. Do not commit credentials, local configuration or unreviewed interaction logs.

## System architecture

```mermaid
flowchart TD
 A[Original F1 CSV preprocessing and graph import] --> G[(Existing Neo4j graph)]
 U[Streamlit question] --> I[Intent and entity extraction / session cache]
 I --> R[Parameterized Cypher retrieval]
 G --> R
 R --> L[Grounded LLM answer]
 L --> V[Streamlit answer and retrieval trace]
 U --> P[Prediction input validation]
 G --> P
 P --> M[Saved preprocessing and Random Forest]
 M --> S[Local SHAP contributions]
 S --> E[Grounded LLM explanation]
 E --> V
```

The deployed classifier is rule-based; MiniLM is evaluated separately. Missing or ambiguous entities trigger clarification. Follow-ups reuse relevant cached parameters, while independent questions should not inherit unrelated filters.

## Graph schema and supported questions

The Milestone 2 graph schema is unchanged: no new node labels, relationship types or graph properties are required by Milestone 3. Existing labels include Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying and PitStop. Both retrieval and prediction use this graph.

Supported historical intents: driver points, driver podiums, circuit wins, constructor reliability, teammate head-to-head, race podium, circuit location, pole positions, fastest recorded pit stop and season points leader. Grand Prix points exclude sprint points. Reliability uses classified recorded entries; pit-stop duration is recorded pit-lane timing, not necessarily stationary tyre-change time. Historical coverage is limited to available graph records.

The application refuses unsupported requests such as driver salaries, future weather, future championship winners and questions outside the supported graph intents. It requests clarification for ambiguous or missing entities, reports empty retrievals without inventing numbers, and handles API failures with a grounded fallback. Podium prediction is supported only when valid pre-race features are supplied; it is not a guarantee of the race outcome.

## Pre-race feature computation

The existing saved pipeline is reused without retraining. For historical evaluation, match the selected driver and race to Qualifying and Result records and extract the following fields:

| Feature | Source / computation |
|---|---|
| `quali_pos` | Qualifying.position for the selected driver and race |
| `grid` | Result.grid, the recorded starting-grid position (not finishing position) |
| `driverId` | Driver.driverId, a categorical identifier |
| `constructorId` | Qualifying.constructorId for the selected entry, a categorical identifier |
| `year` | Race.year |

For a known historical driver and race, the interface automatically populates the five pre-race features from the existing knowledge graph. Validate these values against the expected integer ranges and use the same saved preprocessing pipeline. For custom inputs, verify all five values before prediction. Qualifying and grid must be known before the race. Do not use final position, points, laps or other post-race outcomes as features. Historical `Result.positionOrder` is displayed separately as the actual finish for comparison; a finish in positions 1–3 is a podium. The actual finish must never be included in the prediction feature vector or LLM explanation context. If no historical result exists, no actual finish should be inferred. Prior circuit history, when retrieved for explanation, is restricted to races before the selected race date and is not an extra model feature.

The classifier returns podium probability; probability >= 0.50 is classified as Podium. Local SHAP values explain the probability relative to the model baseline, not causal effects. A contribution of +0.05 means +5 percentage points, not log-odds.

## API failure handling and final smoke tests

If the Groq request fails, the interface displays a generic `API connection error` and a deterministic reading of the retrieved facts. For predictions, the probability, class, SHAP visualization and readable contribution summary remain available without the LLM. The fallback does not require another API call and does not expose raw JSON or detailed provider errors to the user.

Run these checks in the Chat tab, opening the Prediction tab when prompted. Start a fresh chat for each case.

| Test | Expected result |
|---|---|
| Invalid API key: How many points did Max Verstappen score in 2023? | Generic error and readable facts: 530 Grand Prix points, 19 wins, 22 entries |
| Invalid API key: Predict whether Max Verstappen will finish on the podium at the 2023 Bahrain Grand Prix and explain why. | Prediction and SHAP remain available; readable fallback; actual P1 |
| Valid API key: same Verstappen prediction, without editing features | Automatically populated features, 94.9% podium probability, actual P1 |
| Valid API key: Predict whether Charles Leclerc will finish on the podium at the 2022 Monaco Grand Prix and explain why. | 96.5% podium probability, actual P4; prediction remains unchanged |
| Valid API key: repeat Verstappen points question | Normal grounded LLM answer, 530 Grand Prix points |

These targeted tests passed according to the supplied outputs and user confirmation. The latest code has not been independently audited for outcome leakage; verify that actual finish is excluded from both inference inputs and explanation payloads. The original evaluation results remain unchanged.

## Run the evaluations

Use a separate compatible environment for MiniLM if the application environment has incompatible Torch/NumPy versions:

```bash
conda create -n milestone3-eval python=3.11 -y
conda activate milestone3-eval
python -m pip install numpy==1.26.4 torch==2.2.2 transformers==4.44.2 sentence-transformers==3.1.1 scikit-learn==1.6.1
python evaluate.py
```

The first MiniLM run may require access to download its model. For LLM evaluation, return to the application environment and ensure Neo4j is running:

```bash
conda activate milestone3
python evaluate_llm.py
python rerun_controlled.py --dry-run --predictions-only
python rerun_controlled.py --predictions-only
python print_qualitative_final.py > qualitative_final_items.txt
```

The evaluation scripts require a Groq key at runtime. The controlled script checks the generation settings and frozen payloads; it expects the original 300-record `llm_evaluation.json`. It resumes from its checkpoint. Preserve the original JSON files before rerunning; do not silently replace baseline failures with post-fix results. The original run has 300 records, including system-level clarification/refusal records rather than API calls. The controlled prediction experiment has 45 API responses. The optional full controlled run is larger and is not necessary to reproduce the reported prediction-only experiment.

The three compared models are `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`. Availability and quotas depend on the provider. The report documents the original generation-setting difference and the controlled rerun. Two independent human raters should fill the qualitative items manually using the printed 1–5 rubric and causal-language flag; incomplete ratings must not be treated as completed human evaluation.

## Report and submission

Open `Milestone_3_Report_Submission.pdf` in any PDF viewer. It contains architecture, intent examples, confusion matrices, model comparisons, test cases, error analysis, improvement experiments and limitations. The saved JSON evidence and qualitative sheets support the reported results. The PDF is a static report, not an executable program.

Keep the repository private, use the branch `Milestone3`, and follow the course instructions for temporary visibility during evaluation. Before submission, verify that the original preprocessing/import materials, saved model, test scripts, evidence and report are present. Exclude secrets (`config.txt`, `.env`, API keys) and review logs before committing.
