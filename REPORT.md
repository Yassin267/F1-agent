# Milestone 3 report draft
Architecture: question → intent → entity cache → deterministic Cypher → Neo4j → grounded model answers. Prediction: pre-race row → saved pipeline → live TreeExplainer → explanation.

Intent definitions and templates: backend.py. Labelled test set: evaluate.py. Three-model zero/few-shot experiment: evaluate_llm.py. Report measured accuracy, confusion matrices, correctness, faithfulness, refusal, fidelity, latency and token counts after execution. Record two human fluency ratings and causal-language flags. Group errors by intent, entity, retrieval and generation; rerun the weakest metric after improvement. No experimental results are claimed here.
