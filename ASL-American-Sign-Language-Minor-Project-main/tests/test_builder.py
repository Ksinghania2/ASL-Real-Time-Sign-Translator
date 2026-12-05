from asl_translator.text import SentenceBuilder


def test_builder_letters():
    b = SentenceBuilder()
    b.add_letter("H")
    b.add_letter("I")
    assert b.current_word() == "HI"


def test_builder_space_and_del():
    b = SentenceBuilder()
    b.add_letter("A")
    b.add_letter("space")
    b.add_letter("B")
    assert b.sentence() == "A B"
    b.add_letter("del")
    assert b.current_word() == ""


def test_builder_reset():
    b = SentenceBuilder()
    b.add_letter("X")
    b.reset()
    assert b.sentence() == ""