"""Step 3: Inspect KITTI-360 folder structure, file counts, formats, and disk usage.
Saves: evidence/01_structure_report.txt
"""
from pathlib import Path

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
OUT = Path("/home/phong/Data2/VAM/evidence/01_structure_report.txt")
OUT.parent.mkdir(parents=True, exist_ok=True)


def human_size(nbytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if nbytes < 1024.0:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f} TB"


def summarize_dir(path: Path, max_depth: int = 4, depth: int = 0, lines: list[str] | None = None):
    if lines is None:
        lines = []
    if depth > max_depth or not path.exists():
        return lines
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name))
    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file()]
    indent = "  " * depth
    if depth == 0:
        lines.append(f"{path.name}/")
    if files:
        exts: dict[str, list[int]] = {}
        for f in files:
            exts.setdefault(f.suffix or "<noext>", []).append(f.stat().st_size)
        if len(files) <= 12:
            for f in files:
                lines.append(f"{indent}  {f.name} ({human_size(f.stat().st_size)})")
        else:
            for ext, sizes in sorted(exts.items()):
                lines.append(
                    f"{indent}  [{len(sizes)} files *{ext}, total {human_size(sum(sizes))}, "
                    f"sample: {files[0].name} .. {files[-1].name}]"
                )
    for d in dirs:
        sub_files = sum(1 for p in d.rglob("*") if p.is_file())
        sub_bytes = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        lines.append(f"{indent}  {d.name}/  ({sub_files} files, {human_size(sub_bytes)})")
        if depth + 1 <= max_depth:
            # Avoid expanding every sequence inside data_poses if huge
            if d.parent.name in ("data_poses", "data_2d_raw", "data_3d_raw") and d.name != "2013_05_28_drive_0003_sync":
                continue
            summarize_dir(d, max_depth, depth + 1, lines)
    return lines


def main() -> None:
    lines = summarize_dir(ROOT, max_depth=4)
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
