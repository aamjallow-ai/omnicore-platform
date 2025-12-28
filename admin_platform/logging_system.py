import logging

class UnifiedLogger:
    def __init__(self, log_file="D:\\OmniCore\\admin_platform\\logs\\admin.log"):
        logging.basicConfig(filename=log_file, level=logging.INFO)

    def log(self, message: str):
        logging.info(message)