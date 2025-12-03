# inspect_model.py
import joblib, sys
from sklearn.utils.validation import check_is_fitted
from sklearn.base import BaseEstimator

path = sys.argv[1] if len(sys.argv)>1 else "model.joblib"
print("Loading:", path)
obj = joblib.load(path)
print("Loaded object type:", type(obj))

# If it's a dict or has attributes, print keys/attrs
if isinstance(obj, dict):
    print("Object is a dict with keys:", list(obj.keys()))
else:
    # Print some common attributes if present
    for attr in ["classes_", "n_estimators", "feature_importances_", "estimators_"]:
        if hasattr(obj, attr):
            print(f"Has attribute {attr}: {getattr(obj, attr)}")
    try:
        check_is_fitted(obj)
        print("check_is_fitted: OK — estimator is fitted.")
    except Exception as e:
        print("check_is_fitted: FAILED —", type(e).__name__, str(e))

# Print repr limited length
s = repr(obj)
print("repr (first 1000 chars):\n", s[:1000])
