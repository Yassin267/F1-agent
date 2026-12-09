# Paste into the final cell of the original Milestone 1 notebook, after running it.
from pathlib import Path
import joblib
import numpy as np
import sklearn
Path('models').mkdir(exist_ok=True)
joblib.dump({'model':xai_model,'threshold':0.50,'defaults':{**inference_numeric_medians.to_dict(),**inference_categorical_modes.to_dict()},'ranges':{k:(int(X[k].min()),int(X[k].max())) for k in feature_cols},'global_importance':sorted(zip(map(str,xai_feature_names),map(float,np.abs(xai_podium_shap.values).mean(axis=0))),key=lambda x:x[1],reverse=True)[:15],'sklearn_version':sklearn.__version__},'models/podium.joblib')
print(sklearn.__version__)
