import sys
import os
import io
from datetime import datetime

class ConsoleFileLogger(io.StringIO):
    def __init__(self, service_name: str, folder_name: str = "console_logs"):
        super().__init__()
        self._stdout = sys.stdout

        # Ensure the logs folder exists where the script is run
        self.folder_path = os.path.join(os.getcwd(), folder_name)
        os.makedirs(self.folder_path, exist_ok=True)

        # Create log file path with timestamp and service name
        timestamp = datetime.now().strftime("%Y-%m-%d_%I-%M-%S_%p")
        safe_service_name = service_name.replace(" ", "_")
        self.filename = os.path.join(self.folder_path, f"{safe_service_name}_{timestamp}.txt")

        # Open the file for logging
        self.file = open(self.filename, "w", encoding="utf-8")

        # Redirect stdout so all prints go to both console & file
        sys.stdout = self

    def write(self, s):
        self._stdout.write(s)  # Live console output
        self.file.write(s)     # Save to file
        super().write(s)       # Store in memory buffer

    def flush(self):
        self._stdout.flush()
        self.file.flush()

    def close(self):
        # Restore original stdout
        sys.stdout = self._stdout
        self.file.close()
        super().close()
        print(f"\n[Log saved to {self.filename}]")
