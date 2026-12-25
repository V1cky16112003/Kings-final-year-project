import sys
import logging
logging.basicConfig(level=logging.DEBUG)
sys.path.append('.')
from src.data.seed_vii_loader import SEEDVIILoader
loader = SEEDVIILoader(data_dir="/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII")

import os
# Check files clearly
for i in range(15, 21):
    path = f"/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII/EEG_features/{i}.mat"
    print(f"Subject {i} exists: {os.path.exists(path)}")

print("Loading Subject 1...")
res = loader.load_subject(1)
if res:
    print("Subject 1 LOADED SUCCESS")
else:
    print("Subject 1 LOADED NONE")
