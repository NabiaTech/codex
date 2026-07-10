# Local Codex Binary Lanes

This checkout carries a local Nabi runtime workflow for installing and switching Codex CLI binaries without losing rollback ability.

## Runtime Surface

Binaries and lane symlinks live under the Nabi XDG data bin directory:

```text
~/.local/share/nabi/bin/
```

The important lanes are:

| Lane | Meaning |
| --- | --- |
| `codex` | Active operator Codex binary used from PATH. |
| `cx` | Linux/WSL short active lane. On macOS it remains the protected Codex Suite wrapper. |
| `codex-stock` | Latest promoted upstream stock Codex release. |
| `codex-stable` | Safe older baseline, historically the last pre-hooks stock release. |
| `codex-previous` | Automatic rollback target recorded before `codex` is changed. |
| `codex-v<version>` | Immutable downloaded or built versioned binary target. |
| `codex-custom` | Default target name for a locally built custom binary. |
| `codex-code-mode-host` | Active companion host sidecar required by v0.144.0+ for code-mode tool execution. |
| `codex-code-mode-host-v<version>` | Immutable versioned companion host sidecar. |
| `codex-code-mode-host-previous` | Automatic rollback target for the companion host sidecar. |

`~/.local/bin/codex`, `~/.local/bin/cx`, and `~/.local/bin/codex-code-mode-host` are shell shims that resolve through the governed Nabi bin lanes.

## Taskfile Commands

Use the root `Taskfile.yml` from this repo.

```bash
task status
```

Shows active lanes, resolved targets, and versions.

```bash
task stock-pull VERSION=0.144.0 PROMOTE=1
```

Downloads the upstream release artifact `rust-v0.144.0`, installs it as `~/.local/share/nabi/bin/codex-v0.144.0`, updates `codex-stock`, and with `PROMOTE=1` flips both `codex` and `cx` to that target while recording the prior `codex` as `codex-previous`.

```bash
task stock-pull VERSION=0.144.0
```

Downloads and promotes only `codex-stock`; does not change the active `codex` or `cx` lanes.

```bash
task lane-set LANE=codex TARGET=codex-stock
```

Moves the active `codex` and `cx` lanes together. `TARGET` may be a filename in the Nabi bin dir or an absolute path. The prior active target is recorded as `codex-previous`. Helper and host names are rejected by this generic lane command.

```bash
task stock-rollback
```

Restores `codex` and `cx` to `codex-previous` and refreshes local shell shims.

```bash
task deploy DEPLOY_NAME=codex-custom-v0.144.0
```

Builds `codex-cli` and `codex-code-mode-host` from local source, installs both as immutable custom targets, records distinct prior targets, activates the custom bundle, and runs `task verify`.

## Stock vs Custom

Use `stock-pull` when you want the official upstream release binary.

Use `deploy` when this checkout contains custom source changes that must be compiled into the binary, such as local hook support or experimental runtime integration.

The source checkout and active stock runtime are separate postures. `task stock-pull` does not move the Git branch, and `task deploy` builds exactly the source version currently checked out. Check the branch and `codex-rs/Cargo.toml` before creating a custom bundle. This workflow was aligned to the upstream `rust-v0.144.1` source tag before being transferred cross-node.

## Rollback Discipline

Do not edit `~/.local/share/nabi/bin/codex` by hand when the Taskfile can express the lane change. Use `lane-set`, `stock-pull PROMOTE=1`, or `stock-rollback` so `codex-previous` stays meaningful.

Before changing active lanes:

```bash
task status
```

After changing active lanes:

```bash
task status
codex --version
cx --version
```

## Current Policy Notes

`codex` and `cx` are node-policy sensitive. Platform helper wrappers `cxh`, `cxe`, and `cxs` are owned by `~/nabia/platform/integrations/codex/bin/`; `hxc` and `hx-*` are owned by `~/nabia/platform/integrations/helix/scripts/`. `task verify` treats ownership drift as a failure.

The Taskfile resolves the upstream release target from `uname`:

| Node | Release target | `cx` policy |
| --- | --- | --- |
| WSL/Linux x86_64 | `x86_64-unknown-linux-musl` | Managed with the active `codex` lane. |
| Apple Silicon macOS | `aarch64-apple-darwin` | Preserved as the Codex Suite wrapper. |

Promotion never rewrites `cx`, `cxh`, `cxe`, or `cxs` on macOS. It updates `codex`, the stock/previous lanes, and `codex-code-mode-host` while preserving those installed wrappers.

The initial cross-node proof promoted v0.144.1 on both WSL and the Tailscale `mbp` node. WSL recorded v0.144.0 as the previous CLI and sidecar. The M1 Mac also recorded v0.144.0 as the previous CLI and sidecar while hash comparison proved that `cx`, `cxh`, `cxe`, `cxs`, and `hxc` were unchanged by promotion.

## Release Bundle Boundary

Codex is no longer always a single-file runtime. Upstream first published the Linux `codex-code-mode-host` companion asset with `rust-v0.143.0`; `rust-v0.144.0` moved Code Mode to hosted mode by default. The promotion unit is therefore the available release bundle, not only the `codex` executable.

For a release that publishes the host asset, `stock-pull-archive` installs both immutable targets before any active lane changes:

```text
codex-v<version>
codex-code-mode-host-v<version>
```

`PROMOTE=1` records distinct prior targets, then activates the CLI and host lanes. A staging-only pull updates `codex-stock` and `codex-code-mode-host-stock` without changing the active runtime.

For older releases without a host asset, promotion retains an already-working host for harness continuity. Rollback similarly restores a distinct prior host when one exists; otherwise it retains the current working host rather than deleting the control-plane executable.

## Deterministic Update Procedure

Use this sequence instead of reconstructing commands from an earlier session:

```bash
cd ~/_reference/codex
task explain
task status
task latest
task stock-pull VERSION=<version> PROMOTE=1
task verify
```

Or resolve and activate the latest stable release in one command:

```bash
task promote-latest-stock
```

The promotion is complete only when `task verify` reports all of the following:

- `codex` and `cx` resolve to the same executable.
- The CLI reports a version.
- `codex-code-mode-host` resolves to an executable.
- The shell shims resolve through the governed Nabi lanes.
- `codex-previous` remains executable.
- `cxh`, `cxe`, `cxs`, `hxc`, and `hx-*` remain owned by platform integrations.

## Recovery Procedure

If a new CLI starts but Code Mode cannot spawn because the companion host is missing, use an older working harness only as a bootstrap surface. Install the matching official host as an immutable versioned target, restore the active host symlink, and then return here to run:

```bash
task stock-pull VERSION=<active-version>
task verify
```

The recovery that exposed this boundary was recorded as Synapse event `75818e63-f6d7-4077-a11e-360e3aa61430` (`runtime.sidecar.installed`).

## Validation Without Promotion

A staging-only pull is safe for checking release packaging:

```bash
task stock-pull VERSION=<version>
task status
```

It may update the stock lanes, but it must not change `codex`, `cx`, or the active host. `lane-set` accepts only the explicit CLI lane allowlist and rejects helper or host names.
