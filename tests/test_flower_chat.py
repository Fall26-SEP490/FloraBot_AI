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
