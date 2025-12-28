import subprocess
import psutil

class SystemUtilities:
    def monitor_network(self):
        # Implement network monitoring
        pass

    def run_diagnostic(self, tool: str):
        subprocess.run(tool, shell=True)

    def open_terminal(self):
        # Implement terminal emulator
        pass

    def get_system_health(self):
        return {
            'cpu': psutil.cpu_percent(),
            'memory': psutil.virtual_memory().percent,
            'disk': psutil.disk_usage('D:\\').percent
        }

    def run_ping(self, host: str):
        result = subprocess.run(['ping', '-n', '4', host], capture_output=True, text=True)
        return result.stdout