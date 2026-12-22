"""Check the browser artifacts against the deployed scikit-learn pipelines."""

import json
import shutil
import subprocess

import pytest

from app.predict import Predictor
from ml.data import ROOT


@pytest.mark.parametrize("mode", ["binary", "three"])
def test_browser_inference(mode):
    node = shutil.which("node")
    if not node or not (ROOT / "models/expanded" / f"{mode}.joblib").exists():
        pytest.skip("Requires Node and expanded classifiers")
    samples = [
        "The sound is great but setup is terrible.",
        "I can't get this to work.",
        "won’t connect via Bluetooth",
        "great, great, GREAT!",
        "not bad",
        "It's an average speaker for the price",
        "I love my Echo!",
        "a b c",
        "I have two of these at home.",
        "The sound is très good.",
        "声" * 10,
        "bad " * 500,
    ]
    code = """
    import {readFileSync} from "node:fs";
    import {gunzipSync} from "node:zlib";
    import {classify} from "./frontend/linear.js";
    const {mode,texts} = JSON.parse(readFileSync(0,"utf8"));
    const model=JSON.parse(gunzipSync(readFileSync("frontend/"+mode+".json.gz")));
    const answers=texts.map(text=>{
      const [i,p]=classify(model,text);
      return [model.labels[i]||"Unknown",p];
    });
    console.log(JSON.stringify([model.version,answers]));
    """
    output = subprocess.run(
        [node, "--input-type=module", "-e", code],
        cwd=ROOT,
        input=json.dumps({"mode": mode, "texts": samples}),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    version, answers = json.loads(output.stdout)
    model = Predictor(mode)
    assert version == model.info["version"]
    for actual, expected in zip(answers, model.batch(samples), strict=True):
        assert actual[0] == expected["sentiment"]
        assert actual[1] == pytest.approx(expected["confidence"] or 0, abs=1e-5)
