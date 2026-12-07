def pytest_report_teststatus(report, config):
    """Suppress passing/skipping ticker letters while preserving pytest phase accounting."""
    if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
        return "passed", "", ""
    if (
        report.when in ("setup", "call")
        and report.skipped
        and not hasattr(report, "wasxfail")
    ):
        return "skipped", "", ""
    return None
