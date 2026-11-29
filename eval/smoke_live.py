"""Check a running app behaves as documented. Sends made-up text only.

    python eval/smoke_live.py http://127.0.0.1:7860      # local or CI
    python eval/smoke_live.py parthjain/ResumeAnalyser   # the deployed Space
"""
import sys

from gradio_client import Client

JOB = ("Requirements:\n- Kubernetes cluster administration\n- Rust systems programming\n"
       "- TensorFlow model training")
UNRELATED = "Pastry chef. Baked bread and cakes for a hotel for five years. Managed a kitchen team."
RELEVANT = ("Skills: Kubernetes, Rust, TensorFlow\n- Administered Kubernetes clusters for 40 services\n"
            "- Wrote systems programming components in Rust\n- Trained TensorFlow models for image tasks")


def main(target):
    client = Client(target, verbose=False)
    assert "/analyze" in client.view_api(return_format="dict", print_info=False)["named_endpoints"], \
        "the documented /analyze endpoint is missing"
    _, chef = client.predict(UNRELATED, JOB, api_name="/analyze")
    _, engineer = client.predict(RELEVANT, JOB, api_name="/analyze")
    for name, result in (("unrelated", chef), ("relevant", engineer)):
        print(name, result["scores"])
        for item in result["requirements"]:
            print("   ", item["status"], item["score"], item["requirement"], "<-", item["evidence"])
        print("    keywords found:", result["other_keywords"]["matched"])

    assert not [m for m in chef["requirements"] if m["status"] == "met"], "unrelated resume met a requirement"
    assert not chef["confirmed_skills"]["matched"]
    assert engineer["scores"]["overall"] - chef["scores"]["overall"] >= 30, "scores barely separate"
    assert chef["scores"]["overall"] < 40, "unrelated resume scores too high"
    try:
        client.predict("x" * 20001, JOB, api_name="/analyze")
    except Exception as error:
        print("oversized input rejected:", str(error)[:80])
    else:
        raise AssertionError("input over the documented limit was accepted")
    print("OK")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
