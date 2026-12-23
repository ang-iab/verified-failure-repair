"""Text-only comparison. Fit one classifier per failure type on TRAIN."""

import re
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .io import ROOT, records

SEED = 20261103
NUMBER_WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        range(21),
    )
)


def canonical(value):
    if not isinstance(value, str) or value.lower() not in ("yes", "no"):
        raise ValueError(f"Nonbinary or missing label: {value!r}")
    return value.capitalize()


def legacy(question):
    match = re.fullmatch(r"(Is|Are) there exactly ([A-Za-z]+|[0-9]+) .+ in the image\?", question)
    if not match:
        raise ValueError(f"Unsupported counting question frame: {question}")
    numeral = match[2].lower()
    if numeral.isdigit():
        number = int(numeral)
    elif numeral in NUMBER_WORDS:
        number = NUMBER_WORDS[numeral]
    else:
        raise ValueError(f"Unsupported written count: {numeral}")
    return {"asked_number": str(number), "grammar": "singular" if match[1] == "Is" else "plural"}


def questions_and_labels(pairs):
    questions = [p["questions"][c] for p in pairs for c in ("q1", "q2")]
    labels = np.array([canonical(p["answers"][c]) for p in pairs for c in ("q1", "q2")])
    return questions, labels


def fit_questions(questions, labels, counting=False):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True, sublinear_tf=False)
    features = vectorizer.fit_transform(questions)
    encoder = None
    if counting:
        encoder = DictVectorizer()
        features = hstack(
            [features, encoder.fit_transform([counting_features(q) for q in questions])], format="csr"
        )
    classifier = LogisticRegression(C=1.0, solver="liblinear", penalty="l2", max_iter=2000, random_state=SEED)
    classifier.fit(features, labels)
    if np.any(classifier.n_iter_ >= classifier.max_iter):
        raise ValueError("Logistic fit reached its iteration cap")
    return {"vectorizer": vectorizer, "encoder": encoder, "classifier": classifier}


def transform(bundle, questions):
    features = bundle["vectorizer"].transform(questions)
    if bundle["encoder"] is not None:
        features = hstack(
            [features, bundle["encoder"].transform([counting_features(q) for q in questions])], format="csr"
        )
    return features


def counting_features(question):
    # The grammatical subject is "the number", not the plural object noun.
    match = re.fullmatch(r"Is the number of .+ in the image exactly ([0-9]+)\?", question)
    if match:
        return {"asked_number": str(int(match[1])), "grammar": "singular"}
    return legacy(question)


def predict(dataset):
    train = list(records(ROOT / "data/train/vfr.jsonl.gz"))
    models = {}
    for typ in sorted({r["failure_type"] for r in train}):
        qs, ys = questions_and_labels([r for r in train if r["failure_type"] == typ])
        models[typ] = fit_questions(qs, ys, counting=typ == "counting_comparison")
    for typ, bundle in models.items():
        rows = [
            r
            for r in records(ROOT / "tables/data/items.csv.gz")
            if r["dataset"] == dataset and r["type"] == typ
        ]
        if not rows:
            continue
        x = transform(bundle, [r["question"] for r in rows])
        for row, output in zip(rows, bundle["classifier"].predict(x)):
            yield dict(
                pair=row["pair"], cell=row["cell"], answer=str(output), correct=int(output == row["label"])
            )
