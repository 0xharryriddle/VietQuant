from __future__ import annotations

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class AgentsSources(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        mono = (root / ".." / ".." / "src" / "vietquant").resolve()
        base = mono if mono.is_dir() else root / "src" / "vietquant"
        wheel = self.target_name == "wheel"
        dest = Path("vietquant") if wheel else Path("src") / "vietquant"
        for name in self.config["packages"]:
            source = base / name if (base / name).is_dir() else base / f"{name}.py"
            target = dest / name if source.is_dir() else dest / f"{name}.py"
            build_data["force_include"][str(source)] = str(target)
        for name in self.config["cli-modules"]:
            build_data["force_include"][str(base / "cli" / f"{name}.py")] = str(
                dest / "cli" / f"{name}.py"
            )
