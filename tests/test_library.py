"""A library mints nothing: no Tool is defined anywhere in it."""
import pathlib


def test_the_library_defines_no_tool():
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "tcat_kinetics"
    offenders = [p.name for p in root.rglob("*.py") if "Tool(" in p.read_text(encoding="utf-8")]
    assert offenders == [], offenders
