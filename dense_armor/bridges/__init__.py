"""Optional bridges to other libraries.

Each submodule raises a clear error if its extra is not installed, except ``boost_math``, which falls back
to NumPy when the compiled Boost.Math module is missing.
"""
