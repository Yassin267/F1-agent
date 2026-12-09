import joblib
import pandas as pd
import numpy as np
import shap

FEATURES = ['quali_pos', 'grid', 'driverId', 'constructorId', 'year']


def load():
    return joblib.load('models/podium.joblib')


def predict(bundle, values):
    for key in FEATURES:
        v = values.get(key)

        if v is None or not np.isfinite(v) or int(v) != v:
            raise ValueError(f'Invalid {key}')

        lo, hi = bundle['ranges'][key]

        if not lo <= v <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi}')

    row = pd.DataFrame([values], columns=FEATURES)
    model = bundle['model']
    p = float(model.predict_proba(row)[0, 1])

    prep = model.named_steps['preprocessor']
    x = prep.transform(row)

    if hasattr(x, 'toarray'):
        x = x.toarray()

    explanation = shap.TreeExplainer(
        model.named_steps['classifier']
    )(x)

    e = explanation[0, :, 1] if explanation.values.ndim == 3 else explanation[0]

    e.feature_names = list(prep.get_feature_names_out())

    contributions = sorted(
        zip(e.feature_names, map(float, e.values)),
        key=lambda z: abs(z[1]),
        reverse=True
    )

    result = {
        'probability': p,
        'class': 'Podium' if p >= bundle['threshold'] else 'Not podium',
        'contributions': contributions[:10],
        'global_importance': bundle['global_importance'],
        'features': values,
        'threshold': float(bundle['threshold']),
        'base_value': float(e.base_values)
    }

    return result, e


def race_context(graph, driver, race):
    q = """
    MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
    WHERE r.raceId=$race
    MATCH (x:Result)-[:BY_DRIVER]->(d:Driver),
          (x)-[:FOR_RACE]->(old:Race)-[:AT_CIRCUIT]->(c)
    WHERE d.driverId=$driver AND old.date<r.date
    RETURN count(x) AS PriorEntries,
           count(CASE WHEN x.position IN [1,2,3]
                      THEN 1 END) AS PriorPodiums
    """
    return graph.run(q, {'driver': driver, 'race': race})


def race_features(graph, driver, race):
    q = """
    MATCH (q:Qualifying)-[:BY_DRIVER]->(d:Driver)
    MATCH (q)-[:FOR_RACE]->(r:Race)
    MATCH (x:Result)-[:BY_DRIVER]->(d)
    MATCH (x)-[:FOR_RACE]->(r)
    WHERE d.driverId=$driver AND r.raceId=$race
    RETURN q.position AS quali_pos,
           x.grid AS grid,
           d.driverId AS driverId,
           q.constructorId AS constructorId,
           r.year AS year
    LIMIT 2
    """
    rows = graph.run(q, {'driver': driver, 'race': race})
    if len(rows) != 1:
        raise ValueError('Could not find one qualifying and result feature row for this driver and race.')

    row = rows[0]
    missing = [key for key in FEATURES if row.get(key) is None]
    if missing:
        raise ValueError(f'Missing pre-race graph feature(s): {", ".join(missing)}.')
    return {key: row[key] for key in FEATURES}


def actual_finish(graph, driver, race):
    q = """
    MATCH (x:Result)-[:BY_DRIVER]->(d:Driver),
          (x)-[:FOR_RACE]->(r:Race)
    WHERE d.driverId=$driver AND r.raceId=$race
    OPTIONAL MATCH (x)-[:HAS_STATUS]->(s:Status)
    RETURN x.position AS Position,
           x.positionOrder AS PositionOrder,
           s.status AS Status
    LIMIT 1
    """
    rows = graph.run(q, {'driver': driver, 'race': race})
    if not rows:
        return None

    row = rows[0]
    position = row.get('Position')
    if position is not None and str(position).isdigit() and int(position) > 0:
        return f'P{position}'

    status = row.get('Status')
    if status and status != 'Finished' and not status.startswith('+'):
        return status

    position_order = row.get('PositionOrder')
    if position_order is not None and str(position_order).isdigit() and int(position_order) > 0:
        return f'P{position_order}'

    return status or 'Not recorded'
