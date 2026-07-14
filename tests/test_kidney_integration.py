from common import prepare_kidney_feature_frame


def test_prepare_kidney_feature_frame_derives_risk_flags():
    feature_names = ["age", "al", "su", "htn", "dm", "pe", "ane", "clinical_risk_flags"]
    inputs = {
        "age": 55,
        "al": 2,
        "su": 1,
        "htn": 1,
        "dm": 0,
        "pe": 1,
        "ane": 0,
    }

    frame = prepare_kidney_feature_frame(inputs, feature_names)

    assert list(frame.columns) == feature_names
    assert frame.loc[0, "age"] == 55
    assert frame.loc[0, "clinical_risk_flags"] == 4
