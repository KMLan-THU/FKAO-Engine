# src/utils/recorder.py
import pandas as pd
from datetime import datetime
from pathlib import Path

class ResultRecorder:
    def __init__(self, experiment_name: str):
        """
        Initializes the data recorder for experimental outputs.
        :param experiment_name: Identifier for the experiment (e.g., 'exp1_convergence').
        """
        self.results_dir = Path(__file__).parent.parent.parent / 'results'
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Utilize timestamps to distinguish between independent simulation runs
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        self.file_path = self.results_dir / f"{experiment_name}_{timestamp}.csv"
        self.data_buffer = []

    def add_row(self, row_dict: dict):
        """
        Appends a single observational record to the buffer.
        """
        self.data_buffer.append(row_dict)

    def save(self):
        """
        Flushes the buffer and writes the compiled data to a CSV file.
        """
        if not self.data_buffer:
            print("[WARNING] No data available to save.")
            return
            
        df = pd.DataFrame(self.data_buffer)
        # utf-8-sig encoding ensures compatibility across various spreadsheet software
        df.to_csv(self.file_path, index=False, encoding='utf-8-sig') 
        print(f"[SUCCESS] Experimental data successfully saved to: {self.file_path}")

    def append_to_history(self, epoch_data: dict):
        """
        Appends real-time epoch data to the CSV file continuously 
        (useful for long-running convergence experiments).
        """
        df = pd.DataFrame([epoch_data])
        file_exists = self.file_path.exists()
        df.to_csv(self.file_path, mode='a', index=False, header=not file_exists, encoding='utf-8-sig')