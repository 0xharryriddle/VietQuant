# Agent skills

VietQuant ships playbooks for AI coding assistants in the open [Agent Skills](https://agentskills.io/specification) format. A skill is a folder with a `SKILL.md` (YAML front matter with `name` and `description`, then instructions) and optional reference files. The assistant reads the short descriptions up front and loads a skill's full text only when a task matches, so a skill costs almost nothing until it is needed.

The skills carry the parts of VietQuant that an assistant would otherwise get wrong: count every trial, never trust the best run, open the lockbox once, read the evidence on a Research Card, use the exchange's rules, and decline to give buy or sell advice.

## The skills

| Skill | Use it for |
|---|---|
| `vietquant-research` | the ask, card, verify loop; budgets; lockbox discipline; reading deflated Sharpe, PBO and diagnostics; MCP tools; refusing advice |
| `vietquant-data` | the data catalog, data packs, point-in-time dating, licences, Vietnamese reference tables |
| `vietquant-video` | the `vietquant video` workflow from brief to bundle |
| `vietquant-training-data` | the `vietquant training` workflow: recipes, builds, grading, decontamination, publishing |
| `vietquant-cards` | reading, verifying, reproducing and publishing Research Cards |
| `vietquant-vn-market` | HOSE, HNX, UPCoM and VN30F rules: bands, ticks, lots, T+2, sessions, costs |

```bash
vietquant agent skills
vietquant agent skills --json
vietquant agent show vietquant-research
vietquant agent show vietquant-research --file references/reading-evidence.md
```

`show` prints a skill as it would be installed.

## Install

```bash
vietquant agent install --target claude --dir .
vietquant agent install --target codex --dir . --skills vietquant-research,vietquant-vn-market
vietquant agent install --target cursor --dir .
vietquant agent install --target generic --dir .
```

| Target | Files written under `--dir` | Where the tool reads them |
|---|---|---|
| `claude` | `.claude/skills/<name>/SKILL.md` (+ `references/`) | Claude Code project skills |
| `codex` | `.agents/skills/<name>/SKILL.md` (+ `references/`) | Codex repository skills: Codex scans `.agents/skills` from the working directory up to the repository root |
| `cursor` | `.cursor/rules/<name>.mdc` | Cursor project rules. Each rule has a `description` and `alwaysApply: false`, so the agent pulls it in when the description matches; reference files are appended to the rule |
| `generic` | a marked section of `AGENTS.md` | any tool that reads `AGENTS.md` |

`--dir` defaults to the current directory and must exist. `--skills` takes a comma-separated list of names; the default is all six.

The `generic` section is short on purpose: five rules that apply to every research task and the list of playbooks with a pointer to `vietquant agent show NAME`. Codex reads at most 32 KiB of `AGENTS.md` by default, and all six skills do not fit. Add `--full` to inline the full playbooks anyway.

Nothing outside the project directory is written. In particular the MCP server configuration is printed, never saved:

```bash
vietquant agent mcp-config --target codex --study my-idea --max-trials 200 --seal 2024-01-01
```

`install` prints the same snippet after it writes the files. It is the configuration of [`vietquant mcp`](mcp.md): `claude mcp add` or `.mcp.json` for Claude Code, a `[mcp_servers.vietquant]` table for Codex, `.cursor/mcp.json` for Cursor, and an `mcpServers` block for any other client.

## Edits are protected

Every installed file carries a marker, `<!-- vietquant-agent sha256=… -->`, holding the hash of the file without that line. The `generic` section keeps the hash of its body in its begin marker.

- Reinstalling is idempotent: identical files are reported as `unchanged` and not rewritten.
- A file that still matches its hash is replaced when the skill text changed (you upgraded VietQuant).
- A file with no marker, or whose content no longer matches its hash, is refused with its path. Nothing is written when any file is refused. `--force` replaces them.
- For `AGENTS.md`, only the text between `<!-- vietquant-agent:begin … -->` and `<!-- vietquant-agent:end -->` is ever replaced; the rest of the file is yours. A hand-edited section is refused without `--force`, and with it only the section is replaced.

Files of a skill that a newer version no longer ships are left in place.

## The Vietnamese rule table is generated

The numbers in `vietquant-vn-market` (bands, ticks, lots, settlement, order types, costs, margin, sessions) are not typed into the file. The packaged `SKILL.md` holds a marker, and `show` and `install` replace it with a table generated from `vietquant.markets`. A test compares the rendered table with the registry and fails if the packaged file ever carries a hard-coded copy. The rules are those of the installed version; the skill tells the assistant to read dated rules with `vietquant markets ID --on DATE`.

## Format and checks

Each skill follows the specification exactly:

- `name`: 1 to 64 lowercase letters, digits and single hyphens, equal to its folder name;
- `description`: 1 to 1,024 characters saying what the skill does and when to use it;
- optional `license` and `compatibility` (at most 500 characters);
- the body under 500 lines, with longer material in `references/`.

The front matter is read by a strict reader of the flat subset the format needs, so any YAML parser reads it the same way. The tests validate every packaged skill, check that every `vietquant …` command in a skill or in this page parses with the real command-line parser, that every MCP tool a skill names exists in the server, and that installation is idempotent and never overwrites an edit.

## Limits

- The installer writes project files only. Claude Code, Codex and Cursor also read user-level locations (`~/.claude/skills`, `~/.agents/skills`, Cursor user rules); copy there yourself if you want that.
- Where each tool looks was read from the tools' public documentation on the date of writing and changes between versions. Codex versions that predate `.agents/skills` read `~/.codex/skills` instead.
- Commands of tools that do not exist in your installed VietQuant version fail with the CLI's own message; run `vietquant agent skills` after upgrading and reinstall.
- A skill guides an assistant; it does not enforce anything. The enforcement is in the tools: the MCP server counts trials and seals the lockbox whatever the assistant intends.
