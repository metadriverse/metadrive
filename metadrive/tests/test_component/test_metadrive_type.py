from metadrive.type import MetaDriveType


def test_has_type_checks_type_strings():
    """
    has_type() accepts the type strings (the values of the constants) and nothing else.
    """
    # The value of every constant is a type.
    for name, value in MetaDriveType.__dict__.items():
        if name.isupper():
            assert isinstance(value, str)
            assert MetaDriveType.has_type(value), value

    # A constant whose name differs from its value.
    assert MetaDriveType.LINE_BROKEN_SINGLE_WHITE == "ROAD_LINE_BROKEN_SINGLE_WHITE"
    assert MetaDriveType.has_type("ROAD_LINE_BROKEN_SINGLE_WHITE")
    assert not MetaDriveType.has_type("LINE_BROKEN_SINGLE_WHITE")

    # Names of methods and of Python's own class attributes are not types.
    assert not MetaDriveType.has_type("is_lane")
    assert not MetaDriveType.has_type("__doc__")
    assert not MetaDriveType.has_type("NOT_A_TYPE")


if __name__ == '__main__':
    test_has_type_checks_type_strings()
