"""Free disk space used by the video editor.

    python -m scripts.cleanup                  # report usage only
    python -m scripts.cleanup --renders        # delete renders / generated audio in every project (re-created on demand)
    python -m scripts.cleanup --empty          # delete projects that have no uploads
    python -m scripts.cleanup --delete ID ...  # delete whole projects
    python -m scripts.cleanup --models         # delete downloaded faster-whisper / Piper models (re-downloaded on use)
"""
import argparse
import shutil

from app.config import DATA_DIR, MODELS_DIR
from app.core.project import Project, dir_size, human_size, remove_empty_projects

PROJECTS = DATA_DIR / "projects"


def report() -> None:
    projects = sorted((d for d in PROJECTS.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime) if PROJECTS.exists() else []
    print(f"{'project':<12} {'total':>10} {'renders/audio':>14} {'uploads':>8} plans")
    for d in projects:
        p = Project(d.name, root=PROJECTS)
        print(f"{d.name:<12} {human_size(p.size()):>10} {human_size(p.regenerable_size()):>14} "
              f"{len(p.list_assets()):>8} {len(p.list_plan_versions())}")
    print(f"\nprojects: {human_size(dir_size(PROJECTS))} · models: {human_size(dir_size(MODELS_DIR))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renders", action="store_true")
    ap.add_argument("--empty", action="store_true")
    ap.add_argument("--delete", nargs="+", metavar="ID", default=[])
    ap.add_argument("--models", action="store_true")
    args = ap.parse_args()

    freed = 0
    for pid in args.delete:
        p = Project(pid, root=PROJECTS)
        if not p.root.exists():
            print(f"no such project: {pid}")
            continue
        freed += p.size()
        p.delete()
        print(f"deleted project {pid}")
    if args.empty:
        print(f"removed {remove_empty_projects(PROJECTS)} empty project(s)")
    if args.renders and PROJECTS.exists():
        for d in PROJECTS.iterdir():
            if d.is_dir():
                freed += Project(d.name, root=PROJECTS).clear_regenerable()
    if args.models and MODELS_DIR.exists():
        freed += dir_size(MODELS_DIR)
        shutil.rmtree(MODELS_DIR, ignore_errors=True)
    if freed:
        print(f"freed {human_size(freed)}\n")
    report()


if __name__ == "__main__":
    main()
