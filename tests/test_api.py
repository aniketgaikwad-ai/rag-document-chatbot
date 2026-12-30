SAMPLE = (
    b"Leave Policy. Full-time employees receive 18 days of paid annual "
    b"leave per year. Sick leave is 10 days per year. Remote work is "
    b"allowed up to three days per week."
)


def _upload(client, session_id="s1"):
    return client.post(
        "/documents/upload",
        files={"file": ("sample.txt", SAMPLE, "text/plain")},
        data={"session_id": session_id},
    )


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["vector_store"] == "memory"
    assert body["llm_configured"] is False


def test_upload_and_list_documents(client):
    response = _upload(client)
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "sample.txt"
    assert body["chunks"] >= 1

    listed = client.get("/documents", params={"session_id": "s1"})
    assert listed.status_code == 200
    assert [d["filename"] for d in listed.json()] == ["sample.txt"]


def test_upload_unsupported_type(client):
    response = client.post(
        "/documents/upload",
        files={"file": ("photo.png", b"123", "image/png")},
        data={"session_id": "s1"},
    )
    assert response.status_code == 415


def test_ask_returns_answer_with_sources(client, fake_llm):
    _upload(client)
    response = client.post(
        "/ask",
        json={"question": "How many days of annual leave do employees get?",
              "session_id": "s1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "18 days" in body["answer"]
    assert body["sources"]
    assert body["sources"][0]["source"] == "sample.txt"
    # The LLM saw the retrieved context, not just the question.
    assert fake_llm.calls
    assert "18 days" in fake_llm.calls[0][1]


def test_ask_irrelevant_question_says_dont_know(client, fake_llm):
    _upload(client)
    response = client.post(
        "/ask",
        json={"question": "What is the capital of Mars colony zebra quantum?",
              "session_id": "s1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert "don't know" in body["answer"].lower()
    assert body["sources"] == []
    # No LLM call is wasted on an unanswerable question.
    assert fake_llm.calls == []


def test_ask_without_llm_returns_503_with_sources(client_no_llm):
    _upload(client_no_llm)
    response = client_no_llm.post(
        "/ask",
        json={"question": "How many days of annual leave do employees get?",
              "session_id": "s1"},
    )
    assert response.status_code == 503
    body = response.json()
    assert "No LLM is configured" in body["detail"]
    assert body["sources"]  # retrieval still ran and is reported honestly


def test_history_and_delete_session(client):
    _upload(client)
    client.post(
        "/ask",
        json={"question": "How many days of sick leave?", "session_id": "s1"},
    )
    history = client.get("/sessions/s1/history")
    assert history.status_code == 200
    roles = [m["role"] for m in history.json()["messages"]]
    assert roles == ["user", "assistant"]

    deleted = client.delete("/sessions/s1")
    assert deleted.status_code == 200
    assert client.get("/sessions/s1/history").json()["messages"] == []
    assert client.get("/documents", params={"session_id": "s1"}).json() == []


def test_sessions_are_isolated(client):
    _upload(client, session_id="alice")
    response = client.post(
        "/ask",
        json={"question": "How many days of annual leave?", "session_id": "bob"},
    )
    assert response.status_code == 200
    assert response.json()["grounded"] is False
