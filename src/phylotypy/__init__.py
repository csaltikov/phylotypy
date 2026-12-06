import warnings

# Numba's own internal notice about its hashing implementation, unrelated to
# anything in this package's logic. Fires once per process on first JIT
# compilation; safe to silence rather than surface to end users.
warnings.filterwarnings(
    "ignore",
    message="FNV hashing is not implemented in Numba",
    category=UserWarning,
)

from .cond_prob_c import cond_prob_cython
from .utilities import fasta_tools, qza_tools, helpers
from .utilities.fasta_tools import read_taxa_fasta, df_to_fasta

_DEPRECATED_MODULES = {"read_fasta", "write_fasta"}


def __getattr__(name):
    # `from phylotypy import read_fasta` / `write_fasta` still work, with a
    # DeprecationWarning pointing at the caller's line. Remove in phylotypy 2.0.
    if name in _DEPRECATED_MODULES:
        import importlib
        warnings.warn(
            f"phylotypy's '{name}' module is deprecated and will be removed in phylotypy 2.0. "
            "Use 'from phylotypy import fasta_tools' instead (same functions).",
            DeprecationWarning,
            stacklevel=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # the module's own warning
            module = importlib.import_module(f".utilities.{name}", __name__)
        globals()[name] = module  # cache it: `from phylotypy import x` looks the name up twice
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
