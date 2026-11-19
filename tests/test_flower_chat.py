import json

import httpx
import pytest

from test_advisor import BOUQUET, HEADERS, client


def reply(intent, matches):
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "intent": intent,
                                        "message": "FloraBot gợi ý chọn hoa.",
                                        "suggestions": matches,
                                    }
                                )
                            }
                        ]
                    },
                }
            ]
        },
    )


@pytest.mark.parametrize("mode", ["WALK_IN", "PREORDER"])
def test_flower_chat_uses_calendar_and_catalog_data(mode):
    def provider(request):
        body = json.loads(request.content)
        prompt = body["systemInstruction"]["parts"][0]["text"]
        assert "FloraBot" in prompt and "hoa giả" in prompt
        assert "Việt Nam" in prompt
        data = json.loads(body["contents"][0]["parts"][0]["text"])
        assert data["question"] == "Tìm hoa dưới 300.000 đ"
        assert data["candidates"][0]["description"] == "Hoa lụa"
        assert data["candidates"][0]["tags"] == ["flower:rose", "color:pink"]
        assert data["candidates"][0]["price"] == 250000
        assert data["candidates"][0]["mode"] == mode
        return reply("FLOWERS", [{"id": BOUQUET, "reason": "Bó hồng phù hợp."}])

    with client(provider) as api:
        answer = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tìm hoa dưới 300.000 đ",
                "audience": "customer",
                "candidates": [
                    {
                        "id": BOUQUET,
                        "name": "Hoa hồng",
                        "description": "Hoa lụa",
                        "tags": ["flower:rose", "color:pink"],
                        "price": 250000,
                        "mode": mode,
                    }
                ],
            },
        )
    assert answer.status_code == 200
    assert answer.json()["suggestions"][0]["id"] == BOUQUET


def test_seller_off_topic_redirect_and_service_auth():
    with client(lambda _: reply("OFF_TOPIC", [])) as api:
        data = {
            "question": "Ai vô địch bóng đá?",
            "audience": "seller",
            "candidates": [],
        }
        assert api.post("/flower-chat", json=data).status_code == 401
        result = api.post("/flower-chat", headers=HEADERS, json=data)
    assert result.status_code == 200
    assert result.json()["intent"] == "OFF_TOPIC"
    assert "Bạn muốn tìm hoa" in result.json()["message"]
    assert not result.json()["suggestions"]


def test_fabricated_candidate_is_rejected():
    with client(
        lambda _: reply("FLOWERS", [{"id": BOUQUET, "reason": "Hoa hồng."}])
    ) as api:
        result = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tìm mẫu hoa hồng",
                "audience": "customer",
                "candidates": [],
            },
        )
    assert result.status_code == 503


def test_kiosk_question_has_context_when_no_product_matches():
    def provider(request):
        body = json.loads(request.content)
        prompt = body["systemInstruction"]["parts"][0]["text"]
        assert "địa chỉ nhận hoa" in prompt
        assert "Câu ngắn, viết tắt" in prompt
        data = json.loads(body["contents"][0]["parts"][0]["text"])
        assert data["question"] == "Tủ K-HCM-12 nhận hoa ở đâu vậy?"
        assert not data["candidates"]
        assert data["kiosks"][0]["address"] == "12 Nguyễn Du"
        assert data["kiosks"][0]["preorderAvailable"] is True
        assert data["kiosks"][0]["distanceKm"] == 1.2
        return reply("FLOWERS", [])

    with client(provider) as api:
        result = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tủ K-HCM-12 nhận hoa ở đâu vậy?",
                "audience": "customer",
                "candidates": [],
                "kiosks": [
                    {
                        "code": "K-HCM-12",
                        "name": "Tủ HCM 12",
                        "shopName": "Shop hoa",
                        "address": "12 Nguyễn Du",
                        "status": "OFFLINE",
                        "preorderAvailable": True,
                        "distanceKm": 1.2,
                    }
                ],
            },
        )
    assert result.status_code == 200
    assert result.json()["intent"] == "FLOWERS"
    assert result.json()["suggestions"] == []


@pytest.mark.parametrize("status", [408, 502, 503, 504])
def test_chat_retries_one_transient_provider_failure(status):
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(status) if len(calls) == 1 else reply("FLOWERS", [])

    with client(provider) as api:
        result = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tư vấn hoa sinh nhật",
                "audience": "customer",
                "candidates": [],
            },
        )
    assert result.status_code == 200
    assert len(calls) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 429])
def test_chat_does_not_retry_auth_quota_or_bad_requests(status):
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(status)

    with client(provider) as api:
        result = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tư vấn hoa sinh nhật",
                "audience": "customer",
                "candidates": [],
            },
        )
    assert result.status_code == 503
    assert len(calls) == 1


def test_chat_retry_is_bounded_and_respects_provider_backoff():
    for headers, expected_calls in [({}, 2), ({"Retry-After": "60"}, 1)]:
        calls = []

        def provider(request):
            calls.append(request)
            return httpx.Response(503, headers=headers)

        with client(provider) as api:
            result = api.post(
                "/flower-chat",
                headers=HEADERS,
                json={
                    "question": "Tư vấn hoa sinh nhật",
                    "audience": "customer",
                    "candidates": [],
                },
            )
        assert result.status_code == 503
        assert len(calls) == expected_calls


def test_chat_transport_failure_retries_once():
    calls = []

    def provider(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("test timeout", request=request)
        return reply("FLOWERS", [])

    with client(provider) as api:
        result = api.post(
            "/flower-chat",
            headers=HEADERS,
            json={
                "question": "Tư vấn hoa sinh nhật",
                "audience": "customer",
                "candidates": [],
            },
        )
    assert result.status_code == 200
    assert len(calls) == 2


def test_chat_total_deadline_and_cancellation_do_not_start_more_attempts():
    import asyncio
    from app import FlowerChatRequest, Settings, flower_chat_answer
    from fastapi import HTTPException

    async def run():
        calls = []

        async def slow(request):
            calls.append(request)
            await asyncio.sleep(1)
            return reply("FLOWERS", [])

        payload = FlowerChatRequest(
            question="Tư vấn hoa sinh nhật", audience="customer", candidates=[]
        )
        settings = Settings(
            "test-service-token-with-at-least-32-bytes",
            "fake-key",
            "gemini-2.5-flash-lite",
            chat_deadline_seconds=0.02,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as upstream:
            with pytest.raises(HTTPException) as error:
                await flower_chat_answer(payload, settings, upstream)
            assert error.value.status_code == 503
            assert len(calls) == 1
            task = asyncio.create_task(flower_chat_answer(payload, settings, upstream))
            await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(calls) == 2

    asyncio.run(run())
