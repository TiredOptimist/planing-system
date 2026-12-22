import pytest

from app.app import create_app
from forecast import config, predict


@pytest.fixture
def client():
    predict.cached_model.cache_clear()
    app = create_app()
    app.config.update(TESTING=False)
    yield app.test_client()
    predict.cached_model.cache_clear()


def test_index_lists_all_stations_and_form_controls(client):
    html = client.get("/").get_data(as_text=True)

    assert all(f'<option value="{name}"' in html for name in config.STATIONS)
    assert "Сформировать прогноз" in html
    assert 'type="datetime-local"' in html


@pytest.mark.parametrize("station", config.STATIONS)
def test_forecast_page_has_table_with_24_rows_and_plot(client, station):
    response = client.get("/", query_string={"station": station})
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert html.count("<tr") == 1 + config.HORIZON_HOURS
    assert "/plot.png?station=" in html


def test_forecast_for_test_period_date_shows_actuals_and_mape(client):
    html = client.get("/", query_string={"station": "КС-19", "origin": "2023-09-12T22:00"}).get_data(as_text=True)

    assert "Факт P_in" in html
    assert "MAPE" in html


def test_interpolated_rows_are_marked(client):
    html = client.get("/", query_string={"station": "КС-15"}).get_data(as_text=True)

    assert html.count('class="interpolated"') == 12


@pytest.mark.parametrize("station", config.STATIONS)
def test_plot_endpoint_returns_png(client, station):
    response = client.get("/plot.png", query_string={"station": station, "origin": "2023-09-12T22:00"})

    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(b"\x89PNG")


def test_missing_data_shows_message_instead_of_forecast(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DATA_DIR", tmp_path)

    html = client.get("/", query_string={"station": "КС-15"}).get_data(as_text=True)

    assert 'role="alert"' in html
    assert "Не найден файл с историческими данными станции КС-15" in html
    assert "<table" not in html


def test_unknown_station_shows_message(client):
    html = client.get("/", query_string={"station": "КС-99"}).get_data(as_text=True)

    assert "Неизвестная станция" in html


def test_invalid_date_shows_message(client):
    html = client.get("/", query_string={"station": "КС-15", "origin": "не дата"}).get_data(as_text=True)

    assert "Некорректная дата" in html


def test_plot_endpoint_reports_data_error_as_400(client):
    response = client.get("/plot.png", query_string={"station": "КС-99"})

    assert response.status_code == 400


def test_unexpected_exception_shows_generic_page_without_traceback(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(predict, "forecast", broken)

    response = client.get("/", query_string={"station": "КС-15"})
    html = response.get_data(as_text=True)

    assert response.status_code == 500
    assert "Внутренняя ошибка" in html
    assert "secret internals" not in html
