# Create a Formatter for formatting the log messages
import logging

logger_formatter = logging.Formatter('%(levelname)s:<%(module)s - %(funcName)s> %(message)s')

# Add the Formatter to the Handler

logger_handler = logging.StreamHandler()
logger_handler.setLevel(logging.INFO)
logger_handler.setFormatter(logger_formatter)

# Add the Handler to the Logger
loggers = logging.getLogger("scenario_generation.scenario_sampling")
loggers.addHandler(logger_handler)


def set_file_handler(logfile: str):
    if loggers.hasHandlers():
        for h in loggers.handlers:
            loggers.removeHandler(h)
    fh = logging.FileHandler(logfile, 'a')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logger_formatter)
    loggers.addHandler(fh)
    print(f"Create logfile {logfile}")