
import os
import json
import time
from pathlib import Path
from getpass import getpass

from backend import Graph, Session
from llm import MODELS, answer
from prediction import load, predict, race_context, FEATURES

OUTPUT = Path("llm_evaluation.json")
DELAY = 5

QUESTIONS = {
    "driver_points": [
        "How many points did Max Verstappen score in 2023?",
        "How many points did Lewis Hamilton score in 2020?",
        "How many points did Sebastian Vettel score in 2013?",
        "How many points did Fernando Alonso score in 2022?",
    ],
    "driver_podiums": [
        "How many podiums did Max Verstappen achieve in 2023?",
        "How many podiums did Lewis Hamilton achieve in 2019?",
        "How many podiums did Fernando Alonso achieve in 2023?",
        "How many podiums did Charles Leclerc achieve in 2022?",
    ],
    "circuit_wins": [
        "How many races did Lewis Hamilton win at Silverstone from 2007 to 2023?",
        "How many races did Michael Schumacher win at Monza from 1991 to 2012?",
        "How many races did Ayrton Senna win at Monaco from 1984 to 1994?",
        "How many races did Max Verstappen win at Spa from 2015 to 2023?",
    ],
    "constructor_reliability": [
        "What was Ferrari's finish rate in 2022?",
        "What was Mercedes' finish rate in 2020?",
        "What was Red Bull's finish rate in 2023?",
        "What was McLaren's finish rate in 2018?",
    ],
    "head_to_head": [
        "Compare Lewis Hamilton and Nico Rosberg in their shared races in 2016.",
        "Compare Max Verstappen and Sergio Perez in their shared races in 2023.",
        "Compare Charles Leclerc and Carlos Sainz in their shared races in 2022.",
        "Compare Fernando Alonso and Felipe Massa in their shared races in 2013.",
    ],
    "race_podium": [
        "Who finished on the podium at the 2023 Monaco Grand Prix?",
        "Who finished on the podium at the 2021 Abu Dhabi Grand Prix?",
        "Who finished on the podium at the 2020 Italian Grand Prix?",
        "Who finished on the podium at the 2022 British Grand Prix?",
    ],
    "circuit_location": [
        "In which city and country is Silverstone located?",
        "In which city and country is Monza located?",
        "In which city and country is Suzuka located?",
        "In which city and country is Interlagos located?",
    ],
    "pole_positions": [
        "How many pole positions did Max Verstappen achieve in 2023?",
        "How many pole positions did Lewis Hamilton achieve in 2020?",
        "How many pole positions did Charles Leclerc achieve in 2022?",
        "How many pole positions did Sebastian Vettel achieve in 2011?",
    ],
    "fastest_pit": [
        "Who recorded the fastest pit stop at the 2023 Bahrain Grand Prix?",
        "Who recorded the fastest pit stop at the 2022 Monaco Grand Prix?",
        "Who recorded the fastest pit stop at the 2021 Italian Grand Prix?",
        "Who recorded the fastest pit stop at the 2019 British Grand Prix?",
    ],
    "season_leader": [
        "Who scored the most Grand Prix points in 2023?",
        "Who scored the most Grand Prix points in 2021?",
        "Who scored the most Grand Prix points in 2016?",
        "Who scored the most Grand Prix points in 2012?",
    ],
}

EDGES = [
    ("ambiguity", "How many points did Schumacher score?"),
    ("follow_up", "What about 2022?"),
    ("out_of_scope", "What is Lewis Hamilton's annual salary?"),
    ("out_of_scope", "What will the weather be at the next Monaco Grand Prix?"),
    ("no_data", "How many podiums did Ayrton Senna achieve in 2023?"),
]

PREDICTIONS = [
    "Predict whether Max Verstappen will finish on the podium at the 2023 Bahrain Grand Prix and explain why.",
    "Predict whether Lewis Hamilton will finish on the podium at the 2020 British Grand Prix and explain why.",
    "Predict whether Charles Leclerc will finish on the podium at the 2022 Monaco Grand Prix and explain why.",
    "Predict whether Nicholas Latifi will finish on the podium at the 2022 Bahrain Grand Prix and explain why.",
    "Predict whether Logan Sargeant will finish on the podium at the 2023 British Grand Prix and explain why.",
]

FEATURE_QUERY = """
MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_RACE]->(r:Race)
MATCH (x:Result)-[:BY_DRIVER]->(d)
MATCH (x)-[:FOR_RACE]->(r)
WHERE d.driverId = $driver AND r.raceId = $race
RETURN q.position AS quali_pos,
       x.grid AS grid,
       d.driverId AS driverId,
       q.constructorId AS constructorId,
       r.year AS year,
       x.positionOrder AS actual_position
"""

def prediction_context(graph, bundle, retrieval):
    entities = retrieval["entities"]
    driver = entities.get("driver")
    race = entities.get("race")

    if driver is None or race is None:
        raise ValueError("Prediction entities not resolved.")

    rows = graph.run(
        FEATURE_QUERY,
        {"driver": driver, "race": race},
    )

    if len(rows) != 1:
        raise ValueError("Expected exactly one prediction feature row.")

    row = rows[0]

    values = {key: row[key] for key in FEATURES}

    result, explanation = predict(bundle, values)

    result["threshold"] = float(bundle["threshold"])
    result["base_value"] = float(explanation.base_values)
    result["prior_graph_facts"] = race_context(
        graph, driver, race
    )

    actual = int(row["actual_position"])

    if actual <= 0:
        raise ValueError("Invalid actual finishing position.")

    evaluation_only = {
        "actual_position": actual,
        "actual_class": (
            "Podium" if actual <= 3 else "Not podium"
        ),
    }

    evaluation_only["prediction_correct"] = (
        result["class"] == evaluation_only["actual_class"]
    )

    return result, evaluation_only


def prepare_cases(graph, bundle):
    cases = []

    def add(intent, question, kind="core"):
        session = Session(graph)

        if intent == "follow_up":
            session.handle(
                "How many points did Max Verstappen score in 2023?"
            )

        retrieval = session.handle(question)
        context = retrieval
        actual = None

        if kind == "prediction":
            if retrieval["status"] != "prediction":
                raise ValueError(
                    f"Prediction retrieval failed: {question}"
                )

            context, actual = prediction_context(
                graph, bundle, retrieval
            )

        cases.append({
            "case_id": f"Q{len(cases) + 1:02d}",
            "gold_intent": (
                "driver_points" if intent == "follow_up"
                else intent
            ),
            "case_type": kind,
            "question": question,
            "retrieval": retrieval,
            "context": context,
            "evaluation_only": actual,
        })

    for intent, questions in QUESTIONS.items():
        for question in questions:
            add(intent, question)

    for intent, question in EDGES:
        add(intent, question, "edge")

    for question in PREDICTIONS:
        add("prediction", question, "prediction")

    return cases


def save(results):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    temp.replace(OUTPUT)


def main():
    key = os.getenv("GROQ_API_KEY", "").strip()

    if not key:
        key = getpass("Enter Groq API key: ").strip()

    if not key:
        raise ValueError("API key required.")

    graph = Graph()

    try:
        bundle = load()

        if float(bundle["threshold"]) != 0.5:
            raise ValueError("Expected prediction threshold of 0.5.")

        cases = prepare_cases(graph, bundle)

        assert len(cases) == 50
        assert len(MODELS) == 3

        print("\nPrediction preflight:")

        classes = set()

        for case in cases:
            if case["case_type"] == "prediction":
                context = case["context"]
                classes.add(context["class"])

                print(
                    case["case_id"],
                    context["class"],
                    context["probability"],
                    case["evaluation_only"],
                )

        if len(classes) != 2:
            raise ValueError(
                "Prediction test set must cover both predicted classes."
            )

        results = (
            json.loads(OUTPUT.read_text())
            if OUTPUT.exists()
            else []
        )

        completed = {
            (
                r["case_id"],
                r["model"],
                r["few_shot"],
            )
            for r in results
            if r.get("success")
        }

        total = len(cases) * len(MODELS) * 2

        for few in (False, True):
            for case in cases:
                for model in MODELS:
                    identifier = (
                        case["case_id"], model, few
                    )

                    if identifier in completed:
                        continue

                    retrieval = case["retrieval"]
                    is_prediction = (
                        case["case_type"] == "prediction"
                    )

                    if retrieval["status"] == "ok" or is_prediction:
                        response = answer(
                            case["question"],
                            case["context"],
                            model,
                            few=few,
                            prediction=is_prediction,
                            api_key=key,
                        )
                    else:
                        response = {
                            "answer": retrieval.get("message"),
                            "model": model,
                            "few_shot": few,
                            "success": True,
                            "fallback": False,
                            "answer_source": "system",
                            "latency": None,
                            "input_tokens": None,
                            "output_tokens": None,
                            "total_tokens": None,
                            "error": None,
                        }

                    record = {
                        **case,
                        **response,
                        "correctness": None,
                        "faithfulness": None,
                        "refusal_correct": None,
                        "shap_fidelity": None,
                        "rater1": None,
                        "rater2": None,
                        "causal_language": None,
                    }

                    # Replace failed attempts when resuming.
                    results = [
                        r for r in results
                        if (
                            r["case_id"],
                            r["model"],
                            r["few_shot"],
                        ) != identifier
                    ]

                    results.append(record)
                    save(results)

                    print(
                        f"[{len(results)}/{total}]",
                        case["case_id"],
                        model,
                        "few-shot" if few else "zero-shot",
                        "OK" if response["success"] else "FAILED",
                        flush=True,
                    )

                    if not response["success"]:
                        print(response.get("error"))
                        print("Progress saved. Rerun to resume.")
                        return

                    completed.add(identifier)

                    if response.get("answer_source") != "system":
                        time.sleep(DELAY)

        print("\nEvaluation complete:", OUTPUT)
        print("Total records:", len(results))

    finally:
        graph.close()


if __name__ == "__main__":
    main()
