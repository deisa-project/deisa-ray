"""Exception types and the default error reporter used across deisa-ray.

:class:`ContractError` is raised when the simulation sends data in a way the
analytics side cannot accept, for example a chunk for an array that was never
declared. :class:`ConfigError` reports unsupported configuration values.
"""

import sys
import traceback


class ContractError(Exception):
    """Exception raised when a contract or invariant is violated.

    The bridge layer re-raises this exception to the simulation so that a
    misconfigured array or chunk is reported instead of being silently dropped.
    """

    def __init__(self, message="Contract not satisfied."):
        """
        Initialize the contract error.

        Parameters
        ----------
        message : str, optional
            Human-readable explanation of the violated contract.
        """
        super().__init__(message)
        self.message = message


class ConfigError(RuntimeError):
    """Raised when a configuration value is missing, malformed, or unsupported."""


def _default_exception_handler(e: BaseException):
    """
    Print an exception traceback to stderr.

    Parameters
    ----------
    e : BaseException
        Exception to report.

    Returns
    -------
    None
        The exception is reported for debugging and not re-raised.
    """
    traceback.print_exc(file=sys.stderr)
    print(e, file=sys.stderr)
