
import pandas as pd

from datetime import datetime
from config import HF_PROCESSED_DIR


LOG_DIR = HF_PROCESSED_DIR / "logs"
LOG_FILE = LOG_DIR / "hf_pipeline_log.csv"


def log_pipeline(milestone, log_type, description):

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    entry = pd.DataFrame([{
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Milestone": milestone,
        "Type": log_type,
        "Description": description
    }])

    if LOG_FILE.exists():
        entry.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        entry.to_csv(LOG_FILE, index=False)

    print(f"Pipeline log updated: {milestone} - {log_type}")


