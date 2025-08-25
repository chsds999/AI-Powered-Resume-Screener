from backend.app.model import ScreenerModel

def test_similarity_increases_with_shared_terms():
    m = ScreenerModel()
    r = "Experienced software engineer with Kubernetes, Kafka, and microservices."
    j = "We need experience with Kubernetes and microservices, plus Kafka streaming."
    res = m.screen(r, j)
    assert res.match_score > 50

def test_missing_keywords_detection():
    m = ScreenerModel()
    r = "Python, Flask, Postgres, Docker"
    j = "Python, Flask, Kubernetes, Kafka, Redis"
    res = m.screen(r, j)
    assert "kubernetes" in res.missing_keywords or "kafka" in res.missing_keywords