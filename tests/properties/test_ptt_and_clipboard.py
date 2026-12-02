from hypothesis import given
from hypothesis import strategies as st

from ghostwriter.app.paste_win import insert_text
from ghostwriter.app.ptt import Mode, PushToTalk

events_strategy = st.lists(st.tuples(
    st.sampled_from(["down_s", "up_s", "down_v", "up_v", "esc", "other", "limit"]),
    st.floats(0, 2), st.booleans()), max_size=40)


# ghostwriter Property 1: Push-to-talk pairing
@given(events=events_strategy)
def test_push_to_talk_pairing(events):
    """Validates Requirements 1.1, 1.2, 1.4, 1.5, 1.6 and 1.7."""
    now, ok, session = [0.0], [True], {"mode": None, "start": 0.0, "by_limit": False}

    def on_start(mode):
        if ok[0]:
            assert session["mode"] is None, "a second start before the first was closed"
            session.update(mode=mode, start=now[0])
        return ok[0]

    def close(mode, stopped):
        assert session["mode"] is mode, "stop or cancel without a matching start"
        if stopped and not session["by_limit"]:
            assert now[0] - session["start"] >= 0.5, "stopped a hold shorter than min_hold"
        session.update(mode=None)

    ptt = PushToTalk(on_start, lambda m: close(m, True), lambda m, r: close(m, False),
                     min_hold=0.5, clock=lambda: now[0])
    actions = {"down_s": lambda: ptt.key_down(Mode.SILENT), "up_s": lambda: ptt.key_up(Mode.SILENT),
               "down_v": lambda: ptt.key_down(Mode.VOICE), "up_v": lambda: ptt.key_up(Mode.VOICE),
               "esc": lambda: ptt.other_key(True), "other": lambda: ptt.other_key(False)}
    for name, dt, start_ok in events:
        now[0] += dt
        ok[0] = start_ok
        if name == "limit":
            session["by_limit"] = True
            ptt.limit_reached()
            session["by_limit"] = False
        else:
            actions[name]()
        assert ptt.active is session["mode"]


# ghostwriter Property 6: Clipboard restore
@given(previous=st.text(min_size=1, max_size=20), other=st.one_of(st.none(), st.text(max_size=20)))
def test_clipboard_restore(previous, other):
    """Validates Requirement 6.2."""
    state = {"text": previous, "seq": 0}

    class CB:
        def get_text(self):
            return state["text"]

        def set_text(self, t):
            state["text"], state["seq"] = t, state["seq"] + 1

        def sequence(self):
            return state["seq"]

    cb, later = CB(), []
    insert_text("dictated", 1, cb, lambda: 1, lambda: None, wait=later.append)
    if other is not None:
        cb.set_text(other)
    later[0]()
    assert state["text"] == (previous if other is None else other)
