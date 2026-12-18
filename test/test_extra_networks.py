from modules.extra_networks import ExtraNetworkParams


def test_named_param_value_containing_equals():
    params = ExtraNetworkParams(items=["lora", "1.1", "note=a=b"])
    assert params.positional == ["lora", "1.1"]
    assert params.named == {"note": "a=b"}


def test_named_param_value_containing_multiple_equals():
    params = ExtraNetworkParams(items=["a=b=c=d"])
    assert params.positional == []
    assert params.named == {"a": "b=c=d"}


def test_plain_and_simple_named_params_unchanged():
    params = ExtraNetworkParams(items=["plain", "dyn=0.5", "k="])
    assert params.positional == ["plain"]
    assert params.named == {"dyn": "0.5", "k": ""}
