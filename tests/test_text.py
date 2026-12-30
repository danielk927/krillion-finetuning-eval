import pytest

from krillion.text import clean_output, normalize, variants


def test_normalize_examples():
    assert normalize("The Beatles") == "beatles"
    assert normalize("São Tomé and Príncipe") == "sao tome and principe"
    assert normalize("‘Ōma‘o") == normalize("Omao")
    assert normalize("¡Ajúa!") == "ajua"
    assert normalize("'t Hoefijzer") == normalize("t Hoefijzer")
    assert normalize("Rock & Roll") == "rock and roll"
    assert normalize("  7  Up ") == "7 up"


def test_normalize_keeps_lone_article():
    assert normalize("The") == "the"


def test_variants():
    assert variants("geysers")[0] == "geysers"
    assert "geyser" in variants("geysers")
    assert "box" in variants("boxes")
    assert "cats" in variants("cat")
    assert "berry" in variants("berries")
    assert "cities" in variants("city")
    assert len(set(variants("cat"))) == len(variants("cat"))


@pytest.mark.parametrize(
    ("plural", "singular"),
    [
        ("cyclones", "cyclone"),
        ("miles", "mile"),
        ("boxes", "box"),
        ("buses", "bus"),
        ("quartzes", "quartz"),
        ("churches", "church"),
        ("dishes", "dish"),
        ("potatoes", "potato"),
    ],
)
def test_plural_gives_singular(plural, singular):
    assert singular in variants(plural)


def test_es_is_not_dropped_from_a_stem_that_takes_s():
    assert "cyclon" not in variants("cyclones")
    assert "mil" not in variants("miles")


def test_clean_output():
    assert clean_output("<think>hmm</think>\n\nSelters") == "Selters"
    assert clean_output("Answer: **Selters**.") == "Selters"
    assert clean_output('"Selters"\nIt is German.') == "Selters"
    assert clean_output("") == ""
    assert len(clean_output("x" * 400)) == 256


def test_clean_output_unclosed_think():
    assert clean_output("<think>still thinking") == ""
    assert clean_output("Selters\n<think>still thinking") == "Selters"


def test_clean_output_stable_stripping():
    assert clean_output("**Answer: Selters**.") == "Selters"
    assert clean_output("Final answer: `Selters`!") == "Selters"


def test_normalize_folds_undecomposable_letters():
    pairs = [
        ("Łódź", "Lodz"),
        ("Søren", "Soren"),
        ("Straße", "Strasse"),
        ("Æther", "Aether"),
        ("Đà Nẵng", "Da Nang"),
        ("Œuvre", "Oeuvre"),
        ("Þór", "Thor"),
    ]
    for accented, plain in pairs:
        assert normalize(accented) == normalize(plain), accented
