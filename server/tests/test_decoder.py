import numpy as np

from server.decoder import NOT_RECOGNIZED, SubtitleDecoder

FPS = 30


def feed(dec, seq, t0=0.0):
    """seq: list of (letter or None, conf, n_frames). Returns all events."""
    out, t = [], t0
    for letter, conf, n in seq:
        for _ in range(n):
            g = None if letter is None else (letter, conf)
            out += dec.step(t, g, np.zeros(63, np.float32) if letter else None)
            t += 1 / FPS
    return out, t


def kinds(evs):
    return [(e.type, e.text) for e in evs]


def test_held_letters_join_into_a_word_and_pause_ends_it():
    d = SubtitleDecoder()
    evs, _ = feed(d, [("A", .9, 12), ("N", .9, 12), ("A", .9, 12), (None, 0, 30)])
    assert kinds(evs) == [("letter", "A"), ("letter", "N"), ("letter", "A"), ("word", "ANA")]
    assert d.line == "ANA"
    for e in evs:
        assert set(e.to_json()) >= {"text", "confidence", "letter_or_sign", "timestamp"}


def test_holding_a_letter_counts_once():
    d = SubtitleDecoder()
    evs, _ = feed(d, [("B", .9, 20)])
    assert kinds(evs) == [("letter", "B")]


def test_double_letter_needs_a_release():
    d = SubtitleDecoder()
    evs, _ = feed(d, [("L", .9, 10), ("L", .2, 3), ("L", .9, 10), (None, 0, 30)])
    assert [e.text for e in evs if e.type == "word"] == ["LL"]


def test_brief_flicker_is_ignored():
    d = SubtitleDecoder()
    evs, _ = feed(d, [("C", .9, 3), ("O", .9, 12)])
    assert kinds(evs) == [("letter", "O")]


def test_low_confidence_says_not_recognized_once():
    d = SubtitleDecoder(confidence_threshold=0.6)
    evs, _ = feed(d, [("X", .3, 30)])
    assert kinds(evs) == [("not_recognized", NOT_RECOGNIZED)]
    assert evs[0].letter_or_sign == "none"


def test_words_build_a_line_and_trim():
    d = SubtitleDecoder(max_line_words=2)
    seq = []
    for w in ("HI", "MY", "JO"):
        seq += [(c, .9, 10) for c in w] + [(None, 0, 30)]
    evs, _ = feed(d, seq)
    assert d.line == "MY JO"


def test_sign_is_emitted_as_a_whole_word():
    d = SubtitleDecoder()
    feed(d, [("H", .9, 10), ("I", .9, 10)])
    evs = d.step(5.0, None, None, sign=("sign_hello", 0.9))
    assert kinds(evs) == [("word", "HI"), ("sign", "sign_hello")]


def test_ctc_respell_replaces_provisional_word():
    d = SubtitleDecoder(respell=lambda f: ("jo", 0.8))
    evs, _ = feed(d, [("I", .9, 10), ("O", .9, 10), (None, 0, 30)])
    w = [e for e in evs if e.type == "word"][0]
    assert w.text == "JO" and w.source == "ctc"
