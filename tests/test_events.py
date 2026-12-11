import pytest

from shopseq.events import EVENT_NAMES, LEAVE, N_EVENTS, Event, decode, encode, encode_one, parse_event_list


def test_catalog_is_fixed_and_ends_with_leave():
    assert list(EVENT_NAMES) == ["home", "search", "view", "add_to_cart", "cart", "checkout", "leave"]
    assert N_EVENTS == 7
    assert LEAVE == Event.LEAVE == 6


def test_names_and_codes_round_trip():
    names = ["search", "view", "add_to_cart", "cart", "checkout", "leave"]
    assert decode(encode(names)) == names


def test_unknown_name_lists_the_valid_ones():
    with pytest.raises(ValueError) as error:
        encode_one("veiw")
    message = str(error.value)
    assert "'veiw'" in message
    assert all(name in message for name in EVENT_NAMES)


def test_unknown_code_is_rejected():
    with pytest.raises(ValueError):
        decode([7])


def test_event_lists_accept_commas_spaces_and_case():
    assert parse_event_list("search, view  Add_To_Cart") == [1, 2, 3]
    with pytest.raises(ValueError):
        parse_event_list(" , ")
