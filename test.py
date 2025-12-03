# test.py
import sys
from model_utils import predict_from_file

if len(sys.argv) < 2:
    print("Usage: python test.py <audio_file>")
    sys.exit(1)

file = sys.argv[1]
label, conf = predict_from_file(file)
print(f"Predicted: {label}  (confidence {conf*100:.1f}%)")
