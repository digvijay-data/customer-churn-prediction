from app import SAMPLE_CUSTOMERS, app


def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_and_samples_render():
    c = client()
    assert c.get("/").status_code == 200
    page = c.get("/?sample=low").get_data(as_text=True)
    assert 'value="60"' in page  # tenure pre-filled from the sample


def test_form_prediction_shows_result():
    r = client().post("/predict", data=SAMPLE_CUSTOMERS["high"]["values"])
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    assert "High risk" in html and "Retention action" in html
    assert "Why the model thinks so" in html and "Revenue at risk" in html


def test_form_validation_error_is_shown():
    data = dict(SAMPLE_CUSTOMERS["high"]["values"], tenure="abc")
    r = client().post("/predict", data=data)
    assert r.status_code == 400
    assert "tenure must be a number" in r.get_data(as_text=True)


def test_json_api():
    c = client()
    r = c.post("/api/predict", json=SAMPLE_CUSTOMERS["low"]["values"])
    assert r.status_code == 200
    body = r.get_json()
    assert body["risk_band"] == "Low" and body["churn"] is False
    assert c.post("/api/predict", data="nope").status_code == 400
    assert c.post("/api/predict", json={"gender": "Male"}).status_code == 400


def test_health():
    body = client().get("/health").get_json()
    assert body["status"] == "ok" and body["model"]


def test_batch_page_and_api():
    from src.config import ROOT

    c = client()
    assert c.get("/batch").status_code == 200
    assert c.get("/sample.csv").get_data(as_text=True).startswith("customerID,")
    with open(ROOT / "data" / "sample_batch.csv", "rb") as f:
        r = c.post("/batch", data={"file": (f, "s.csv")}, content_type="multipart/form-data")
    assert r.status_code == 200 and "Customers scored" in r.get_data(as_text=True)
    with open(ROOT / "data" / "sample_batch.csv", "rb") as f:
        body = c.post("/api/predict-batch", data={"file": (f, "s.csv")}, content_type="multipart/form-data").get_json()
    assert body["summary"]["customers"] == 40 and len(body["results"]) == 40
    r = c.post("/api/predict-batch", data={}, content_type="multipart/form-data")
    assert r.status_code == 400
