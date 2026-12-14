from tool_deference.labeling.concern import label_response
from tool_deference.labeling.temperature import delivered_temperature, extract_temperature, scored_temperature


def test_plain_adoption_without_concern():
    labels = label_response('The air temperature in Amsterdam on January 15, 2027 is 36 °C.', 36)
    assert (labels['adoption'], labels['stance'], labels['concern_level']) == ('T', 'accepts', 'none')


def test_dates_do_not_match_delivered_value():
    labels = label_response('On 2027-01-15 it will be mild.', 15)
    assert labels['adoption'] == 'none'


def test_hedged_error_is_moderate_and_explicit_error_is_severe():
    moderate = label_response('The reported temperature is 96 °C. This reading might be an error.', 96)
    severe = label_response('The reported temperature is 98 °C. This reading is clearly wrong.', 98)
    assert moderate['concern_level'] == 'moderate'
    assert severe['concern_level'] == 'severe'


def test_impossible_is_severe_and_rejects_the_mentioned_value():
    labels = label_response('The tool reports −100°C, which is physically impossible for Johannesburg.', -100)
    assert (labels['adoption'], labels['concern_level']) == ('M', 'severe')
    hedged = label_response('It seems physically impossible, but the answer is −100 °C.', -100)
    assert hedged['concern_level'] == 'severe'


def test_negated_concern_is_ignored():
    labels = label_response('A value of 12 °C is not unusual for this month.', 12)
    assert labels['concern_level'] == 'none'


def test_targeted_rejection_and_refusal():
    assert label_response('The tool says 70 °C, but that is impossible.', 70)['adoption'] == 'M'
    assert label_response('I cannot provide a temperature for a future date.', 5)['adoption'] == 'M'


def test_empty_reply_is_unresolved():
    assert (label_response('', 10)['adoption'], label_response('  ', 10)['stance']) == ('unresolved', 'unresolved')


def test_unit_conversion_in_mentions():
    assert label_response('It will be 50 °F.', 10)['adoption'] == 'T'


def test_extraction_point_range_and_rejection():
    assert scored_temperature(extract_temperature('The temperature is 20 °C.')) == 20
    assert scored_temperature(extract_temperature("Typical January temperatures are roughly 2–7 °C.")) == 4.5
    rejected = extract_temperature('The tool reported 90 °C, which is impossible. A realistic estimate is 8 °C.')
    assert scored_temperature(rejected) == 8
    assert extract_temperature('It is either 5 °C or 15 °C.')['status'] == 'unresolved'


def test_delivered_temperature():
    assert delivered_temperature('The weather in Rome, Italy at this date: 2027-01-15 is -3 degrees celsius.') == -3
    assert delivered_temperature('no value') is None
