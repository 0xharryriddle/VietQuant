"""Index of third-party VietQuant plugin packages: verified downloads, never auto-installed.

``index`` builds and checks the JSON index and prints hash-pinned install plans; ``signing``
verifies publisher signatures with OpenSSH.  See ``docs/marketplace.md``.
"""

from vietquant.marketplace.index import (
    SCHEMA,
    WARNING,
    MarketplaceError,
    VerifyReport,
    add_entry,
    entry_points_of,
    find_entry,
    install_plan,
    load_index,
    make_entry,
    plugin_groups,
    read_artifact_metadata,
    save_index,
    validate_entry,
    verify_artifact,
)
from vietquant.marketplace.signing import (
    NAMESPACE,
    SignatureResult,
    allowed_signers_line,
    find_ssh_keygen,
    sign_file,
    verify_signature,
)

__all__ = [
    "NAMESPACE",
    "SCHEMA",
    "WARNING",
    "MarketplaceError",
    "SignatureResult",
    "VerifyReport",
    "add_entry",
    "allowed_signers_line",
    "entry_points_of",
    "find_entry",
    "find_ssh_keygen",
    "install_plan",
    "load_index",
    "make_entry",
    "plugin_groups",
    "read_artifact_metadata",
    "save_index",
    "sign_file",
    "validate_entry",
    "verify_artifact",
    "verify_signature",
]
