import os
import streamlit as st
from backend import Graph, Session, Neural, redact_secrets
from llm import MODELS, answer
from prediction import load, predict, race_context, race_features, actual_finish, FEATURES
import shap
import matplotlib.pyplot as plt

st.title('Formula 1 Graph-RAG')
st.sidebar.header('API Configuration')
api_key = st.sidebar.text_input(
    'Groq API Key', type='password', key='groq_api_key', help='Enter your Groq API key',
).strip()
api_key = api_key or os.getenv('GROQ_API_KEY', '').strip()
if api_key:
    st.sidebar.success('API key provided')
else:
    st.sidebar.warning('No API key configured')

if 'session' not in st.session_state:
    try:
        st.session_state.session = Session(Graph())
        st.session_state.history = []
    except Exception:
        st.error('Neo4j connection failed. Check config.txt and graph import.')
        st.stop()
s = st.session_state.session
for key in ('groq_model_a', 'groq_model_b'):
    if key in st.session_state and st.session_state[key] not in MODELS:
        del st.session_state[key]
models = [
    st.sidebar.selectbox('Model A', MODELS, key='groq_model_a'),
    st.sidebar.selectbox('Model B', MODELS, index=1, key='groq_model_b'),
]
if 'view' not in st.session_state:
    st.session_state.view = 'Chat'
view = st.sidebar.radio('View', ['Chat', 'Prediction'], key='view')
st.sidebar.json(s.cache)

if view == 'Chat':
    for q, r, answers in st.session_state.history:
        st.chat_message('user').write(q)
        with st.chat_message('assistant'):
            if answers:
                for col, a in zip(st.columns(2), answers):
                    col.caption(a['model'])
                    col.write(a['answer'])
                    if a['error']:
                        col.warning(a['error'])
                with st.expander('Retrieval trace'):
                    st.json(r)
            else:
                st.write(r.get('message', 'Open prediction view.'))
    q = st.chat_input('Ask about Formula 1')
    if q:
        r = s.handle(q)
        q = redact_secrets(q)
        answers = []
        if r['status'] == 'ok':
            answers = [answer(q, r, m, api_key=api_key) for m in models]
        st.session_state.history.append((q, r, answers))
        if r['status'] == 'prediction':
            st.session_state.prefill = r['entities']
        st.rerun()
else:
    try:
        bundle = load()
    except FileNotFoundError:
        st.error('Export models/podium.joblib from Milestone 1 first.')
        st.stop()
    pre = st.session_state.get('prefill', {})
    defaults = dict(bundle['defaults'])
    if pre.get('driver'):
        defaults['driverId'] = pre['driver']
    if pre.get('driver') and pre.get('race'):
        try:
            defaults.update(race_features(s.graph, pre['driver'], pre['race']))
        except ValueError as ex:
            st.error(str(ex))
            st.stop()
    elif pre.get('race'):
        rows = s.graph.run('MATCH (r:Race) WHERE r.raceId=$race RETURN r.year AS year', {'race': pre['race']})
        if rows:
            defaults['year'] = rows[0]['year']
    with st.form('prediction'):
        values = {
            k: st.number_input(
                k,
                value=int(defaults[k]),
                step=1,
                key=f"prediction_{k}_{pre.get('driver')}_{pre.get('race')}",
                help='Default or extracted value; edit before prediction',
            )
            for k in FEATURES
        }
        go = st.form_submit_button('Predict')
    if go:
        try:
            result, e = predict(bundle, values)
            if pre.get('race'):
                actual = actual_finish(s.graph, values['driverId'], pre['race'])
                st.write(f"Actual finish: {actual or 'Unavailable in the knowledge graph.'}")
                result['prior_graph_facts'] = race_context(s.graph, values['driverId'], pre['race'])
            st.metric('Podium probability', f"{result['probability']:.1%}")
            st.write(result['class'])
            shap.plots.waterfall(e, show=False)
            st.pyplot(plt.gcf())
            plt.close()
            a = answer('Explain prediction', result, models[0], prediction=True, api_key=api_key)
            st.write(a['answer'])
            if a['error']:
                st.warning(a['error'])
        except ValueError as ex:
            st.error(str(ex))
