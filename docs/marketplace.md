# Plugin marketplace

The marketplace is a **JSON index** of third-party VietQuant plugin packages (see [Plugins](plugins.md)) plus the checks you run before installing one. It never downloads or installs anything: you fetch the index and the artifact yourself, `verify` checks what you fetched, and `install-plan` prints the exact hash-pinned command for you to run.

!!! warning
    A plugin is ordinary Python code. It runs **inside the VietQuant process with all your permissions**: files, network, environment variables, credentials. There is **no sandbox**. A matching hash and a valid signature show that you have the bytes the publisher published. They do not show that the code is safe. Read the source and install only plugins you trust.

## The index

One entry is one immutable release (a name and a version are never changed; publish a new version instead):

```json
{
  "schema": "vietquant.marketplace/1",
  "plugins": [
    {
      "name": "vietquant-example-plugins",
      "version": "0.0.0.dev0",
      "summary": "Example VietQuant plugin package: one of every extension point",
      "author": "VietQuant examples",
      "license": "MIT",
      "source": "https://github.com/example/vietquant-plugins",
      "artifact": {
        "kind": "wheel",
        "filename": "vietquant_example_plugins-0.0.0.dev0-py3-none-any.whl",
        "url": "https://example.org/releases/vietquant_example_plugins-0.0.0.dev0-py3-none-any.whl",
        "sha256": "3b4690be216fa23ebdf63928f4ad3c48c81e0d21218a30371cf95a0d9f76d6d2",
        "size": 5550
      },
      "entry_points": {
        "vietquant.strategies": {"donchian_breakout": "vietquant_example_plugins.strategies:DonchianBreakout"},
        "vietquant.data_sources": {"random_walk": "vietquant_example_plugins.data:random_walk"}
      },
      "requires_python": ">=3.11",
      "requires_dist": ["vietquant"],
      "signature": {
        "principal": "alice@example.org",
        "namespace": "vietquant-plugin",
        "ssh_signature": "-----BEGIN SSH SIGNATURE-----\n…\n-----END SSH SIGNATURE-----\n"
      }
    }
  ]
}
```

This entry describes the repo's own [`examples/plugin_package`](../examples/plugin_package), shortened here to two entry points (the real entry lists five). The tests build that package into a wheel locally, index it, sign it with a key generated in a temporary directory and verify it. The `sha256`, `size` and signature above are an illustration: your build has its own.

Rules the loader enforces: the artifact is a `.whl` or `.tar.gz` whose file name ends the https `url`; `sha256` is 64 hex digits; `source` is an https URL; each entry-point group is the group of a slot (`vietquant.` followed by a slot id of [the layer stack](layers.md), for example `vietquant.strategies` or `vietquant.covariance_estimators`) and each name is made of letters, digits and `_ . / : -` (the slot applies its own stricter rule when the plugin loads), and each target is one `module:attribute` line (optional `[extras]`); `author`, `license`, `summary`, `requires_python` and `requires_dist` may not hold line breaks or other control characters, so an entry cannot add lines to the printed install plan; unknown fields are refused. Entries are sorted and the file is byte-stable.

## Publish: `index`

```bash
uv build examples/plugin_package          # or python -m build; any wheel or sdist
ssh-keygen -Y sign -f ~/.ssh/id_ed25519 -n vietquant-plugin dist/NAME-VERSION-py3-none-any.whl
vietquant marketplace index dist/NAME-VERSION-py3-none-any.whl --index marketplace.json \
  --url https://example.org/releases/NAME-VERSION-py3-none-any.whl \
  --source https://github.com/example/vietquant-plugins \
  --signature dist/NAME-VERSION-py3-none-any.whl.sig --principal alice@example.org
```

`index` reads name, version, author, licence, dependencies and entry points **from the artifact itself** (a wheel's `METADATA` and `entry_points.txt`, or an sdist's `PKG-INFO` and `pyproject.toml`; nothing is extracted or imported), computes the SHA-256 and size, and refuses an artifact that provides no VietQuant entry point. A wheel's `entry_points.txt` is read by `importlib.metadata`, the parser that registers the plugin once it is installed, so the entry shows every entry point Python will register (an indented line is an entry of its own there, not the continuation of the previous one). A file with a line that is not `name = target`, or with one name declared twice with different targets in a group, is refused. `--author` and `--license` override the artifact's metadata. The signature is optional.

## Consume: `list`, `show`, `verify`, `install-plan`

```bash
vietquant marketplace list --index marketplace.json
vietquant marketplace show vietquant-example-plugins --index marketplace.json
curl -fLO https://example.org/releases/vietquant_example_plugins-0.0.0.dev0-py3-none-any.whl
vietquant marketplace verify vietquant-example-plugins --index marketplace.json \
  --artifact vietquant_example_plugins-0.0.0.dev0-py3-none-any.whl \
  --allowed-signers allowed_signers --require-signature
vietquant marketplace install-plan vietquant-example-plugins --index marketplace.json
```

`verify` exits 0 when everything it checked holds, 1 on a problem and 2 on invalid input. It checks:

- the **SHA-256** and size of the file against the entry, and that the file name matches;
- that the **name, version and entry points inside the file** are those of the entry, so an entry cannot describe a different package than the one it points to;
- the **publisher signature**, below.

`install-plan` prints the warning, the licence, source and entry points the release will register, then the commands:

```text
curl -fLO <url>
vietquant marketplace verify … --require-signature
cat > plugin-requirements.txt <<'EOF'
NAME==VERSION --hash=sha256:<sha256>
EOF
uv pip install --require-hashes --no-deps --no-index --find-links . -r plugin-requirements.txt
python -m pip install --require-hashes --no-deps --no-index --find-links . -r plugin-requirements.txt
```

The installer refuses a file whose hash differs from the pinned one. `--no-deps` is there because hash mode needs every dependency pinned; the plan lists the declared dependencies for you to install first, ideally pinned the same way. `--installer uv|pip|both` picks which commands to print.

## Signatures

Signatures use OpenSSH with the namespace `vietquant-plugin`, so a key used to sign git commits cannot be replayed here. The publisher signs the artifact with `ssh-keygen -Y sign`; the reader keeps an `allowed_signers` file with one line per publisher they trust:

```text
alice@example.org namespaces="vietquant-plugin" ssh-ed25519 AAAAC3…
```

(`vietquant.marketplace.allowed_signers_line(principal, public_key)` writes such a line.) `verify` runs `ssh-keygen -Y verify -f allowed_signers -I PRINCIPAL -n vietquant-plugin -s SIGNATURE < ARTIFACT` without a shell, and `ssh-keygen` alone decides. The call is made by `vietquant.sshsig`, the one OpenSSH signature implementation that the [signal feed](signal-feed.md#detached-signature-optional) shares with the marketplace; each caller supplies its own namespace, so a feed signature is not a plugin signature. **Trust lives in your `allowed_signers` file, never in the index**: an index that carried its own keys would let whoever edits it approve itself. The result is one of:

| Status | Meaning |
|---|---|
| `valid` | a key trusted for this principal and namespace signed these exact bytes |
| `invalid` | the signature does not verify, the signer is not trusted, the namespace is wrong or the `allowed_signers` file is missing; always a problem |
| `unsigned` | nothing was verified. The detail says why: the entry has no signature, `ssh-keygen` is not installed, or no `--allowed-signers` file was given. A problem only with `--require-signature` |

## Python

```python
from vietquant.marketplace import (
    add_entry, find_entry, install_plan, load_index, make_entry, verify_artifact,
)

add_entry("marketplace.json", make_entry("dist/x.whl", url=URL, source=REPO))
entry = find_entry(load_index("marketplace.json"), "vietquant-example-plugins")
report = verify_artifact(entry, "x.whl", allowed_signers="allowed_signers")
print(report.ok, report.signature.status, report.problems)
print(install_plan(entry))
```

## Honest limits

- Hash pinning and signatures establish *which bytes* you got and *who published them*. They do not review the code.
- The index is a file you obtained somehow. If you fetch it over a channel you do not trust, an attacker can point `url` anywhere; that is why the hash is checked against the file and the signature against your own key list.
- Signature checks need `ssh-keygen` (OpenSSH 8.0 or later). Without it, releases are reported `unsigned` and only the hash is checked.
- "Latest version" uses a simple numeric-part comparison, not full PEP 440; pass `--version` when it matters.
