"""Where the provided repositories live, and loading a dataset's own verify.py."""

import glob
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ASSIGNMENT = os.environ.get("A2_REPO", os.path.join(HERE, "..", "Assignment2_COMP_580"))
SPARTACUS = os.environ.get("SPARTACUS_HOME", os.path.join(HERE, "..", "Spartacus"))
DATASETS = os.path.join(ASSIGNMENT, "assignment2", "datasets")

RECORD = ["tickets", "bugs", "docs", "citations"]
CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]
ALL = RECORD + CORPUS


def env_dir(dataset):
    return os.path.join(DATASETS, dataset, "env")


def verify_script(dataset):
    return os.path.join(DATASETS, dataset, "verify.py")


def incoming(dataset):
    """Incoming tasks in stream order (``seq``)."""
    tasks = []
    for path in glob.glob(os.path.join(env_dir(dataset), "incoming", "*.json")):
        with open(path, encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return sorted(tasks, key=lambda t: t["seq"])


def load_verifier(dataset):
    """The dataset's unmodified verify.py as a module (offline analysis only uses ``grade``)."""
    spec = importlib.util.spec_from_file_location("verify_%s" % dataset, verify_script(dataset))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
