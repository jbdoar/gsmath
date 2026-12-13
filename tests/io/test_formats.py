import json

import numpy as np
import pytest

from gsmath import Spectrum, units


@pytest.fixture
def spectrum():
    return Spectrum(
        wavelength=np.array([400, 500, 600], dtype=np.int32),
        values=np.array([1.25, np.nan, np.inf], dtype=np.float64),
        label="Measured spectrum",
        wavelength_unit="nm",
        value_unit="uW / cm^2 / sr / nm",
        metadata={"instrument": "example", "averages": np.int64(3)},
    )


def test_native_round_trip_preserves_spectrum(spectrum, tmp_path):
    path = tmp_path / "nested" / "measurement.gsmath"

    result_path = spectrum.write(path)
    result = Spectrum.read(path)

    assert result_path == path
    np.testing.assert_array_equal(result.wavelength, spectrum.wavelength)
    np.testing.assert_array_equal(result.values, spectrum.values)
    assert result.wavelength.dtype == spectrum.wavelength.dtype
    assert result.values.dtype == spectrum.values.dtype
    assert result.label == spectrum.label
    assert result.wavelength_unit == spectrum.wavelength_unit
    assert result.value_unit == spectrum.value_unit
    assert result.metadata == {"instrument": "example", "averages": 3}


def test_native_format_can_override_extension(spectrum, tmp_path):
    path = tmp_path / "measurement.data"
    spectrum.write(path, format="native")
    result = Spectrum.read(path, format="gsmath")
    assert result.label == spectrum.label


def test_csv_round_trip(spectrum, tmp_path):
    path = tmp_path / "measurement.csv"
    spectrum.write(path)

    result = Spectrum.read(
        path,
        wavelength_unit=spectrum.wavelength_unit,
        value_unit=spectrum.value_unit,
    )

    np.testing.assert_allclose(result.wavelength, spectrum.wavelength)
    np.testing.assert_allclose(result.values, spectrum.values)
    assert result.label == "measurement"


def test_csv_optional_header(spectrum, tmp_path):
    path = tmp_path / "measurement.csv"
    spectrum.write(path, header=True)
    result = Spectrum.read(path, skip_header=1)
    np.testing.assert_allclose(result.values, spectrum.values)


def test_unknown_or_ambiguous_format_is_rejected(spectrum, tmp_path):
    path = tmp_path / "measurement.dat"
    with pytest.raises(ValueError, match="Cannot infer"):
        spectrum.write(path)
    with pytest.raises(ValueError, match="Unknown spectrum format"):
        spectrum.write(path, format="vendor-x")


def test_lighttouch_calibration_round_trip(tmp_path):
    spectrum = Spectrum(
        [400.0, 500.0, 600.0], [1.25, 2.5, 5.0],
        label="Amplitude response",
        value_unit="uW / cm^2 / sr / nm / count",
    )
    path = spectrum.write(tmp_path / "amplitude.cal", integration_time_ms=125.5)

    restored = Spectrum.read(path)

    assert path.read_text(encoding="cp1252").splitlines()[:8] == [
        "2.0 [Gamma Scientific Spectral File]",
        "LightTouch Amplitude Cal (1500 nm,0 ms,0 ms)",
        "Radiance (µW/cm²/sr)  ",
        "1",
        "125.5 [Integration Time ms]",
        "400.00000000",
        "3",
        "600.00000000",
    ]
    np.testing.assert_allclose(restored.wavelength, spectrum.wavelength, atol=5e-7)
    np.testing.assert_allclose(restored.values, spectrum.values, rtol=1e-8)
    assert restored.value_unit == spectrum.value_unit


def test_lighttouch_calibration_matches_instrument_bytes(tmp_path):
    # LightTouch writes .cal files as Windows-1252 with CRLF line endings;
    # a file gsmath writes should be byte-compatible with that.
    spectrum = Spectrum([345.92330933, 346.49307251], [0.0, 5.50925943e-05])
    path = spectrum.write(tmp_path / "amplitude.cal", integration_time_ms=2134)

    assert path.read_bytes() == (
        b"2.0 [Gamma Scientific Spectral File]\r\n"
        b"LightTouch Amplitude Cal (1500 nm,0 ms,0 ms)\r\n"
        b"Radiance (\xb5W/cm\xb2/sr)  \r\n"
        b"1\r\n"
        b"2134 [Integration Time ms]\r\n"
        b"345.92330933\r\n"
        b"2\r\n"
        b"346.49307251\r\n"
        b"345.923309, 0.00000000e+00\r\n"
        b"346.493073, 5.50925943e-05\r\n"
    )


def test_lighttouch_calibration_read_write_round_trip_is_byte_identical(tmp_path):
    # LightTouch's header bounds carry more digits than its data column;
    # rewriting a file read from LightTouch must keep them.
    original = (
        b"2.0 [Gamma Scientific Spectral File]\r\n"
        b"LightTouch Amplitude Cal (1500 nm,0 ms,0 ms)\r\n"
        b"Radiance (\xb5W/cm\xb2/sr)  \r\n"
        b"1\r\n"
        b"2134 [Integration Time ms]\r\n"
        b"345.92330933\r\n"
        b"2\r\n"
        b"346.49307251\r\n"
        b"345.923309, 0.00000000e+00\r\n"
        b"346.493073, 5.50925943e-05\r\n"
    )
    source = tmp_path / "source.cal"
    source.write_bytes(original)

    copy = Spectrum.read(source).write(tmp_path / "copy.cal", integration_time_ms=2134)

    assert copy.read_bytes() == original


def test_rs7_cal_integration_time_reads_in_ms(tmp_path):
    # RS-7-CAL (Gamma's AvaSpec and SpectralLED calibrations) labels the
    # integration time without its unit.
    path = tmp_path / "avaspec.cal"
    path.write_bytes(
        b"2.0 [Gamma Scientific Spectral File]\r\n"
        b"RS-7-CAL v2.04 Calibration File\r\n"
        b"Radiance\r\n"
        b"1\r\n"
        b"91.650 [Integration Time]\r\n"
        b"902.991\r\n"
        b"2\r\n"
        b"904.605\r\n"
        b"902.991, 0.05926310\r\n"
        b"904.605, 0.05263870\r\n"
    )

    restored = Spectrum.read(path)

    assert restored.metadata["integration_time"] == 91.65
    assert restored.value_unit == units.parse("uW / cm^2 / sr / nm / count")


@pytest.mark.parametrize(("quantity", "expected_unit"), [
    ("Radiance", "uW / cm^2 / sr / nm"),
    ("Irradiance", "uW / cm^2 / nm"),
    ("Counts", "count"),
    ("Custom quantity", None),
])
def test_lighttouch_reader_assigns_header_quantity_unit(
    quantity, expected_unit, tmp_path,
):
    path = tmp_path / "measurement.std"
    path.write_text(
        "2.0 [Gamma Scientific Spectral File]\n"
        "Sample\n"
        f"{quantity}\n"
        "1\n"
        "25 [Integration Time ms]\n"
        "400\n"
        "2\n"
        "500\n"
        "400,1\n"
        "500,2\n",
        encoding="utf-8",
    )

    restored = Spectrum.read(path)

    assert restored.value_unit == (
        units.parse(expected_unit) if expected_unit else None
    )


def test_lighttouch_reader_tolerates_spreadsheet_trailing_commas(tmp_path):
    path = tmp_path / "standard.csv"
    path.write_bytes(
        (
            "2.0 [Gamma Scientific Spectral File],\r\n"
            "Spectral Scan,\r\n"
            "Radiance (µW/cm²/sr)  ,\r\n"
            "2,\r\n"
            ",\r\n"
            "25 [Integration Time ms],\r\n"
            "400.0,\r\n"
            "2,\r\n"
            "500.0,\r\n"
            "400.0,1.5e+01\r\n"
            "500.0,2.5e+01\r\n"
        ).encode("cp1252")
    )

    restored = Spectrum.read(path, format="lighttouch")

    np.testing.assert_array_equal(restored.wavelength, [400.0, 500.0])
    np.testing.assert_array_equal(restored.values, [15.0, 25.0])
    assert restored.value_unit == units.parse("uW / cm^2 / sr / nm")
    assert restored.metadata["integration_time"] == 25.0
    assert restored.metadata["header"][:4] == [
        "2.0 [Gamma Scientific Spectral File]",
        "Spectral Scan",
        "Radiance (µW/cm²/sr)",
        "2",
    ]


def test_lighttouch_spectral_file_saved_from_a_spreadsheet(tmp_path):
    # Header lines end with a comma, the header block is padded with empty
    # fields, and the text is cp1252.
    from gsmath.amplitude import lighttouch_unit

    lines = ["2.0 [Gamma Scientific Spectral File],", "Spectral Scan,", "Radiance (µW/cm²/sr)  ,",
             "3,", ",", ",", ",", "300.0,", "3,", "310.0,",
             "300.0,1.5e-02", "305.0,2.5e-02", "310.0,3.5e-02"]
    path = tmp_path / "standard.csv"
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("cp1252"))

    spectrum = Spectrum.from_lighttouch(path)

    np.testing.assert_allclose(spectrum.wavelength, [300.0, 305.0, 310.0])
    np.testing.assert_allclose(spectrum.values, [1.5e-2, 2.5e-2, 3.5e-2])
    assert spectrum.metadata["header"][2] == "Radiance (µW/cm²/sr)"
    assert lighttouch_unit(spectrum) is not None


def test_native_rejects_unknown_version(spectrum, tmp_path):
    path = tmp_path / "measurement.gsmath"
    spectrum.write(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported native spectrum version"):
        Spectrum.read(path)


def test_native_rejects_non_json_metadata(tmp_path):
    spectrum = Spectrum([400], [1], metadata={"object": object()})
    with pytest.raises(TypeError, match="metadata must be JSON-compatible"):
        spectrum.write(tmp_path / "measurement.gsmath")
