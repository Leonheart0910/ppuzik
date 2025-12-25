from __future__ import annotations

BRISTOL_TYPE_DESCRIPTIONS_KO: dict[int, str] = {
    1: "딱딱한 토끼똥처럼 알갱이로 나뉜 변(심한 변비 가능).",
    2: "울퉁불퉁한 소시지 모양의 변(변비 경향).",
    3: "표면에 금이 간 소시지 모양의 변(대체로 정상 범위).",
    4: "매끈하고 부드러운 소시지/뱀 모양의 변(이상적인 정상).",
    5: "부드러운 덩어리들이 가장자리가 뚜렷한 변(섬유 부족/가벼운 설사 경향).",
    6: "걸쭉한 죽처럼 퍼지고 가장자리가 흐릿한 변(설사 경향).",
    7: "물처럼 완전히 액체인 변(급성 설사 가능).",
}


def bristol_description_ko(type_id: int) -> str:
    return BRISTOL_TYPE_DESCRIPTIONS_KO.get(int(type_id), "")

