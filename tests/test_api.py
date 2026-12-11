def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model"] == "tfidf-logreg"


def test_predict_returns_one_prediction_per_text(client):
    texts = ["ร้านนี้อร่อยมาก บริการดีสุดๆ", "แย่มาก ไม่มาอีกแล้ว", "เปิดกี่โมงคะ"]
    r = client.post("/predict", json={"texts": texts})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["text"] for p in preds] == texts
    for p in preds:
        assert p["label"] in {"pos", "neu", "neg", "q"}
        assert abs(sum(p["scores"].values()) - 1) < 1e-3
        assert p["confidence"] == max(p["scores"].values())


def test_baseline_gets_obvious_cases_right(client):
    r = client.post("/predict", json={"texts": ["อร่อยมาก ประทับใจสุดๆ ชอบมาก", "แย่มาก ห่วยแตก ไม่ประทับใจเลย"]})
    assert [p["label"] for p in r.json()["predictions"]] == ["pos", "neg"]


def test_rejects_empty_and_oversized_batches(client):
    assert client.post("/predict", json={"texts": []}).status_code == 422
    assert client.post("/predict", json={"texts": ["ก"] * 65}).status_code == 422
