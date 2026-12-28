import os
import json
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
from app.config import Settings
from app.domain import Log
    
class LogStore:
    def __init__(self, config: Settings):
        self.config = config
        
    def save_log(self, log: Log) -> None:
        day = datetime.today().strftime("%Y-%m-%d")
        folder_path = Path(f"{self.config.log_dir}/{day}")
        name = f"{log.session_id}-{log.user_name}"
        os.makedirs(self.config.log_dir, exist_ok=True)
        os.makedirs(folder_path, exist_ok=True)
        
        file_path = Path(f"{folder_path}/{name}.jsonl")
        
        with open(file_path, "a", encoding="utf-8") as f:
           json.dump(asdict(log), f, ensure_ascii=False)
           f.write("\n")
