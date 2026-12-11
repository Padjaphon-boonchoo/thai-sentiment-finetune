from thai_sentiment.preprocess import clean, for_wangchanberta


def test_clean_lowercases_and_trims_repeats():
    assert clean("อร่อยมากกกกกก 555555 OK") == "อร่อยมากกก 555 ok"


def test_clean_removes_urls_and_html():
    assert clean("ดู https://example.com/x?y=1 &amp; www.test.co") == "ดู &"


def test_spaces_become_wangchanberta_token():
    assert for_wangchanberta("  ร้าน   นี้\nดี ") == "ร้าน<_>นี้<_>ดี"


def test_three_repeats_kept():
    assert clean("มากกก") == "มากกก"
