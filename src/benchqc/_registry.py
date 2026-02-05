"""Registry module for benchqc tasks.

This module imports all task functions to register them with Inspect AI's
task registry. When the benchqc entry point is loaded, all @task decorated
functions become available via the inspect eval benchqc/<task_name> syntax.
"""

from benchqc.qc import qc_check, qc_judge, rs_fix

__all__ = ["qc_judge", "qc_check", "rs_fix"]
