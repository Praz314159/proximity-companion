"""Dataset loaders over the canonical store (../data)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# data lives at the repo root until the canon rebuild moves it to
# empirics/data (proximity-companion issue #1)
DATA = os.path.join(HERE, "..", "..", "data")


def datasets():
    """Names of all registered datasets."""
    return sorted(d for d in os.listdir(DATA)
                  if os.path.isdir(os.path.join(DATA, d)))


def card(name):
    return json.load(open(os.path.join(DATA, name, "card.json")))


def path(name, filename):
    return os.path.join(DATA, name, filename)


def load_json(name, filename):
    return json.load(open(path(name, filename)))


def load_jsonl(name, filename):
    with open(path(name, filename)) as f:
        return [json.loads(x) for x in f]
