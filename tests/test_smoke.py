from forecast import config


def test_horizon_is_twelve_two_hour_steps():
    assert config.HORIZON_STEPS == 12


def test_all_four_stations_configured():
    assert len(config.STATIONS) == 4
