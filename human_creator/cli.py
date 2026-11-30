from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyze_project
from .backends import discover_backends
from .export_validation import validate_glb
from .projects import ProjectStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="human-creator")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("name")
    add = sub.add_parser("add")
    add.add_argument("project")
    add.add_argument("photos", nargs="+")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("project")
    validate = sub.add_parser("validate-glb")
    validate.add_argument("path")
    sub.add_parser("backends")
    args = parser.parse_args()
    store = ProjectStore()
    if args.command == "create":
        result = store.create(args.name)
    elif args.command == "add":
        result = store.import_photos(args.project, [Path(item) for item in args.photos])
    elif args.command == "analyze":
        result = analyze_project(store, args.project)
    elif args.command == "validate-glb":
        result = validate_glb(Path(args.path))
    else:
        result = discover_backends()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
