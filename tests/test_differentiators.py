"""Differentiators: triple-riding + voice alert only."""
from differentiators import (alert_kind_for, group_by_motorcycle,
                             scene_alerts, voice_alert)

MOTO = [200, 300, 220, 130]
MOTO2 = [210, 305, 215, 128]  # same bike, ensemble jitter


def rider(index, moto=MOTO, height=220, state="Helmet"):
    return {"index": index, "on_motorcycle": True,
            "motorcycle_box": list(moto),
            "person_box": [240 + index * 40, 140, 80, height],
            "state": state}


def test_triple_riding_flagged_on_one_motorcycle():
    alerts = scene_alerts([rider(1), rider(2, MOTO2), rider(3)])
    assert [a["kind"] for a in alerts] == ["triple_riding"]
    assert alerts[0]["rider_indexes"] == [1, 2, 3]


def test_two_riders_no_triple_flag():
    assert scene_alerts([rider(1), rider(2)]) == []


def test_pedestrians_never_triple_flag():
    people = [dict(rider(i), on_motorcycle=False) for i in (1, 2, 3)]
    assert scene_alerts(people) == []
    assert group_by_motorcycle(people) == []




def test_voice_alerts_hindi_telugu_english():
    for lang, code in [("Hindi", "hi-IN"), ("Telugu", "te-IN"),
                       ("English", "en-IN")]:
        text, got = voice_alert(lang, "no_helmet")
        assert text and got == code
    assert alert_kind_for([rider(1, state="No Helmet")], []) == \
        "no_helmet"
    assert alert_kind_for([rider(1)], []) == "safe"


