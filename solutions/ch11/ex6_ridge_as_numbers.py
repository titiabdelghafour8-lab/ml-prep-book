"""Four lines of arithmetic. The file can be read in ten years, by any program, and it cannot run code. JSON writes floats so that they
come back exactly, so the only difference is the order of the additions."""
import json

import numpy as np
from sklearn.pipeline import Pipeline


def to_json(model: Pipeline) -> str:
    parts, ridge = model["columns"], model["ridge"]
    fill, scale = (step for _, step in parts.named_transformers_["numbers"].steps)
    names = next(columns for name, _, columns in parts.transformers_ if name == "numbers")
    kept = fill.get_feature_names_out(names).tolist()  # a column without any value in training was dropped
    means = dict(zip(names, fill.statistics_.tolist()))
    weights = ridge.coef_.tolist()
    return json.dumps({
        "numbers": [{"name": n, "fill": f, "center": c, "scale": s, "weight": w} for n, f, c, s, w in zip(
            kept, [means[n] for n in kept], scale.mean_.tolist(), scale.scale_.tolist(), weights)],
        "kinds": dict(zip(parts.named_transformers_["kind"].categories_[0].tolist(), weights[len(kept):])),
        "intercept": float(ridge.intercept_)}, indent=1, allow_nan=False)


def forecast(text: str, rows: list[dict[str, float | str | None]]) -> np.ndarray:
    model, out = json.loads(text), []
    for row in rows:
        total = model["intercept"] + model["kinds"].get(row["kind"], 0.0)
        for column in model["numbers"]:
            value = row[column["name"]]
            value = column["fill"] if value is None or value != value else value
            total += column["weight"] * (value - column["center"]) / column["scale"]
        out.append(total)
    return np.array(out)
