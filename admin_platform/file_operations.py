import os
import shutil
from datetime import datetime

class FileManager:
    def copy(self, source: str, dest: str):
        shutil.copy(source, dest)

    def move(self, source: str, dest: str):
        shutil.move(source, dest)

    def delete(self, path: str):
        os.remove(path)

    def list_files(self, path: str):
        return os.listdir(path)

    def batch_copy(self, sources: List[str], dest: str):
        for src in sources:
            self.copy(src, dest)

    def atomic_move(self, source: str, dest: str):
        temp_dest = dest + '.tmp'
        self.copy(source, temp_dest)
        os.remove(source)
        os.rename(temp_dest, dest)

    def version_file(self, path: str):
        # Simple versioning
        version_path = f"{path}.{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self.copy(path, version_path)